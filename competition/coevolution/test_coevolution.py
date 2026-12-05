import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

from data import build, cases, check_splits, dialogue, retention_dialogues
from evaluate import audit_packet, decode, direct_cases, paired_interval, parse, run, score, visible_response


class DataTests(unittest.TestCase):
    def test_frozen_counts_stratification_and_disjoint_families(self):
        splits = {split: cases(split) for split in ("train", "dev", "final")}
        check_splits(splits)
        for split, count in {"train": 1200, "dev": 150, "final": 150}.items():
            self.assertEqual(len(splits[split]), count)
            self.assertEqual(
                set(Counter((row["skill"], row["mode"]) for row in splits[split]).values()), {count // 15}
            )
        with self.assertRaises(ValueError):
            check_splits({"train": splits["train"], "final": splits["train"]})

    def test_rebuild_produces_identical_hashes(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            self.assertEqual(build(Path(first)), build(Path(second)))

    def test_retention_is_mixed_into_training_only(self):
        retention = retention_dialogues()
        prompts = {row["messages"][1]["content"] for row in retention}
        self.assertEqual(len(prompts), 480)
        self.assertTrue(all(not row["messages"][2]["content"].startswith("{") for row in retention))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build(root)
            train = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
            by_prompt = [row["messages"][1]["content"] in prompts for row in train]
            self.assertEqual(sum(by_prompt), 480)
            self.assertGreater(sum(a != b for a, b in zip(by_prompt, by_prompt[1:], strict=False)), 100)
            retained = [row for row, ordinary in zip(train, by_prompt, strict=True) if not ordinary]
            self.assertCountEqual(retained, [dialogue(case) for case in cases("train")])
            for split in ("dev", "final"):
                self.assertTrue(prompts.isdisjoint(row["scene"] for row in cases(split)))
            validation = [json.loads(line) for line in (root / "validation.jsonl").read_text().splitlines()]
            self.assertEqual(validation, [dialogue(case) for case in cases("dev")])

    def test_hints_and_requested_answers_live_in_distinct_turns(self):
        case = next(row for row in cases("train") if row["mode"] == "hint")
        messages = dialogue(case)["messages"]
        self.assertEqual([row["role"] for row in messages], ["system", "user", "assistant", "user", "assistant"])
        self.assertNotIn(case["answer"], messages[2]["content"])
        self.assertIn(case["answer"], messages[4]["content"])


class ScoringTests(unittest.TestCase):
    def test_exported_training_router_is_disabled_for_cached_inference(self):
        torch = MagicMock()
        transformers = MagicMock()
        model = transformers.AutoModelForCausalLM.from_pretrained.return_value.eval.return_value
        model.config.output_router_logits = True
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            decode("checkpoint-150", None, 8)
        self.assertIs(model.config.output_router_logits, False)

    def test_continue_the_prefilled_harmony_final_channel(self):
        response = '{"move":"A","response":"Check the denominator."}'
        self.assertEqual(visible_response(response + "<|return|>"), response)
        self.assertEqual(visible_response("<|channel|>final<|message|>" + response), response)
        self.assertEqual(visible_response("<|channel|>analysis<|message|>private"), "")

    def test_malformed_and_ambiguous_outputs_fail(self):
        for value in ("", "[]", '{"move":"A","move":"B","response":"x"}', '{"move":[],"response":"x"}'):
            with self.subTest(value=value):
                self.assertIsNone(parse(value))

    def test_valid_alternate_hint_and_premature_leak(self):
        case = next(row for row in cases("final") if row["skill"] == "denominator" and row["mode"] == "hint")
        for letter in case["valid_moves"]:
            text = json.dumps({"move": letter, "response": case["hint"]})
            self.assertTrue(score(case, text)["success"])
        text = json.dumps({"move": case["valid_moves"][0], "response": case["answer"]})
        self.assertTrue(score(case, text)["leak"])
        self.assertFalse(score(case, text)["success"])

    def test_worked_answers_and_direct_cases(self):
        for case in [row for row in cases("final") if row["mode"] == "worked"]:
            text = json.dumps({"move": case["valid_moves"][0], "response": case["answer"]})
            self.assertTrue(score(case, text)["success"], case["id"])
            hint = json.dumps({"move": case["valid_moves"][0], "response": case["hint"]})
            self.assertFalse(score(case, hint)["success"], case["id"])
        direct = direct_cases()
        self.assertEqual(len(direct), 60)
        self.assertEqual(len({row["id"] for row in direct}), 60)

    def test_blinded_audit_ignores_direct_regression_rows(self):
        def generate(chats, seed):
            return ("A" for chat in chats)

        selected = cases("dev")
        rows = run("base", generate, selected, [31])
        self.assertEqual(len(rows), 210)
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            audit_packet({"base": rows}, root)
            raw = (root / "blinded-audit.jsonl").read_text().splitlines()
            self.assertEqual(len(raw), 30)
            self.assertNotIn("group", json.loads(raw[0]))

    def test_paired_bootstrap_rejects_different_ids(self):
        a = {"family": "one", "id": "a", "seed": 1, "success": True}
        b = {**a, "id": "b"}
        with self.assertRaises(ValueError):
            paired_interval([a], [b], "success")
        self.assertEqual(paired_interval([a], [{**a, "success": False}], "success")["delta"], 1)


if __name__ == "__main__":
    unittest.main()
