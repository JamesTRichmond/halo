import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import boomez_eval as evaluator
import final_rerun as final

FIXTURES = Path(__file__).parent / "fixtures"
REV = "a" * 40
REPO = "synthetic-org/synthetic-adapter"


class SyntheticBackend:
    instances = []
    provenance = {"name": "synthetic"}

    def __init__(self, adapter, device, offline, *, cache_dir):
        self.tuned = False
        self.seen = []
        self.cache_dir = cache_dir
        self.instances.append(self)

    def attach_adapter(self):
        self.tuned = True

    def encode(self, messages):
        self.seen.append(messages)
        return {"input_ids": [ord(char) for message in messages for char in message["content"]]}

    def complete(self, inputs, seed):
        return "Synthetic answer.", "Synthetic answer.", "stop"


class DriftingBackend(SyntheticBackend):
    def encode(self, messages):
        result = super().encode(messages)
        if self.tuned:
            result["input_ids"].append(42)
        return result


class FinalRerunTest(unittest.TestCase):
    def setUp(self):
        location = TemporaryDirectory()
        self.addCleanup(location.cleanup)
        self.root = Path(location.name)
        self.refs = FIXTURES / "references.json"
        self.pin = hashlib.sha256(self.refs.read_bytes()).hexdigest()
        self.fetch = Mock(return_value=self.root / "snapshot")
        SyntheticBackend.instances.clear()

    def args(self, *extra):
        return final.parser().parse_args([
            "--cases", str(FIXTURES / "cases.jsonl"), "--rubric", str(FIXTURES / "rubric.json"),
            "--rubric-lock", str(FIXTURES / "rubric.lock.json"), "--cache-dir", str(self.root / "cache"),
            "--out-dir", str(self.root / "results"), "--adapter-repo", REPO, "--adapter-revision", REV,
            "--device", "cpu", *extra,
        ])

    def with_refs(self):
        return self.args("--reference-set", str(self.refs), "--reference-set-sha256", self.pin)

    def test_all_cells_and_same_task_tokens_with_pinned_order(self):
        args = self.with_refs()
        final.run(args, downloader=self.fetch, backend=SyntheticBackend)
        verify = json.loads((args.out_dir / "VERIFICATION.json").read_text())
        self.assertEqual(verify["generated_records"], 36)
        self.assertEqual(verify["seeds"], [17, 43, 101])
        self.assertTrue(verify["task_arm_messages_and_encoded_inputs_identical"])
        self.assertTrue(verify["per_case_evidence_identical_across_all_arms"])
        self.fetch.assert_called_once_with(REPO, REV, args.cache_dir, False)
        messages = SyntheticBackend.instances[0].seen
        self.assertEqual(messages[4:8], messages[8:])
        for neutral, task in zip(messages[:4], messages[4:8]):
            self.assertEqual(neutral[1], task[1])
        rendered = next(m[1]["content"] for m in messages if "older fictional" in m[1]["content"])
        self.assertLess(rendered.index("older fictional"), rendered.index("newer fictional"))
        self.assertNotIn("Pass if", rendered)
        summary = (args.out_dir / "SUMMARY.md").read_text()
        self.assertLess(summary.index("Direct-answer control"), summary.index("Settings Coach"))
        self.assertIn("95% CI", summary)
        rows = list(evaluator.jsonl(args.out_dir / "generated.jsonl"))
        self.assertEqual(rows[0]["run"]["adapter_hub"], {"repo": REPO, "revision": REV})
        self.assertEqual(rows[0]["run"]["reference_set_sha256"], self.pin)
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            bad = self.root / "incomplete.jsonl"
            evaluator.write_rows(bad, rows[:-1])
            cases, _, _ = final.load_dataset(args.cases, args.rubric)
            final.verify_generated(bad, cases, args.seeds, args.reference_set)

    def test_encoded_input_difference_fails_before_publishing(self):
        args = self.args()
        with self.assertRaisesRegex(ValueError, "encoded inputs differ"):
            final.run(args, downloader=self.fetch, backend=DriftingBackend)
        self.assertFalse(args.out_dir.exists())
        self.assertEqual(list(self.root.glob(".results.*")), [])

    def test_pins_and_external_path_fail_before_fetch(self):
        args = self.with_refs()
        args.reference_set_sha256 = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            final.run(args, downloader=self.fetch, backend=SyntheticBackend)
        args = self.args()
        args.out_dir = final.ROOT / "forbidden-results"
        with self.assertRaisesRegex(ValueError, "outside the checkout"):
            final.run(args, downloader=self.fetch, backend=SyntheticBackend)
        self.fetch.assert_not_called()
        with self.assertRaisesRegex(Exception, "full 40-character"):
            final.parse_revision("main")

    @unittest.skipUnless(importlib.util.find_spec("huggingface_hub"), "needs the installed Hub client")
    def test_hub_download_arguments_and_public_commit_guard(self):
        snapshot = self.root / REV
        snapshot.mkdir()
        for name in final.ADAPTER_FILES:
            (snapshot / name).touch()
        with patch("huggingface_hub.HfApi") as api, patch("huggingface_hub.snapshot_download") as dl:
            api.return_value.model_info.return_value = SimpleNamespace(sha=REV, private=False, gated=False)
            dl.return_value = snapshot
            self.assertEqual(final.download_adapter(REPO, REV, self.root, False), snapshot)
            api.assert_called_once_with(token=False)
            self.assertEqual(api.return_value.model_info.call_args.kwargs["token"], False)
            dl.assert_called_once_with(repo_id=REPO, repo_type="model", revision=REV, token=False,
                                       allow_patterns=list(final.ADAPTER_FILES), cache_dir=str(self.root),
                                       local_files_only=False)
            dl.reset_mock()
            api.return_value.model_info.return_value.private = True
            with self.assertRaisesRegex(ValueError, "public, ungated"):
                final.download_adapter(REPO, REV, self.root, False)
            dl.assert_not_called()


if __name__ == "__main__":
    unittest.main()
