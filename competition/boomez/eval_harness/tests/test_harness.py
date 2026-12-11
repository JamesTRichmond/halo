import contextlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import boomez_eval as cli


class SyntheticBackend:
    calls = []
    provenance = {"name": "synthetic fixture"}

    def __init__(self, adapter, device, local_files_only):
        self.tuned = False

    def attach_adapter(self):
        self.tuned = True

    def encode(self, messages):
        return tuple(message["content"] for message in messages)

    def complete(self, inputs, seed):
        instruction, case_id = inputs
        self.calls.append((self.tuned, instruction, case_id, seed))
        successes = {
            "a": (set(), {7, 8}, {7, 8, 9}),
            "b": ({7}, {7, 8}, {7}),
            "control": ({7, 8, 9}, set(), {7}),
        }
        arm = 2 if self.tuned else int(instruction == "Task")
        answer = "  YＥＳ " if seed in successes[case_id][arm] else "no"
        return answer, answer + "<end>", "stop"


class HarnessTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "cases.jsonl"
        self.rubric = self.root / "rubric.json"
        self.lock = self.root / "rubric.lock.json"
        groups = [("b", "Tech Translator"), ("a", "Tech Translator"),
                  ("control", "Direct-answer control")]
        cli.write_rows(self.manifest, [
            {"id": case_id, "group": group, "user_prompt": case_id, "required_facts": ["Yes."],
             "disqualifying_errors": [], "expected_next_action": None, "pass_rule": "Answer yes."}
            for case_id, group in groups
        ])
        self.rubric.write_text(json.dumps({
            case_id: {"required_facts": {"Yes.": ["yes"]}, "disqualifying_errors": {},
                      "expected_next_action": {"source": None, "kind": "none"},
                      "pass_rule": "Answer yes."}
            for case_id, _ in groups
        }), encoding="utf-8")
        cli.main(["freeze", "--cases", str(self.manifest), "--rubric", str(self.rubric),
                  "--out", str(self.lock)])
        (self.root / "neutral").write_text("Neutral", encoding="utf-8")
        (self.root / "task").write_text("Task", encoding="utf-8")
        (self.root / "ids").write_text("control\na\n", encoding="utf-8")
        SyntheticBackend.calls.clear()

    def run_cli(self, command, *args):
        return cli.main([command, *self.dataset_args(), *map(str, args)],
                        backend_factory=SyntheticBackend)

    def dataset_args(self):
        return ["--cases", str(self.manifest), "--rubric", str(self.rubric),
                "--rubric-lock", str(self.lock)]

    def generate(self, output, *filters, seeds=("9", "7", "8")):
        self.run_cli("generate", "--adapter", self.root, "--device", "cpu",
                     "--neutral-prompt", self.root / "neutral", "--task-prompt", self.root / "task",
                     "--seeds", *seeds, "--out", output, *filters)

    def grade(self, records, output, *flags):
        self.run_cli("score", "--records", records, "--out", output, *flags)

    @contextlib.contextmanager
    def fails(self, phrase):
        output = StringIO()
        with contextlib.redirect_stderr(output), self.assertRaises(SystemExit) as failure:
            yield
        self.assertEqual(failure.exception.code, 2)
        self.assertIn(phrase, output.getvalue())

    def test_pairing_shards_and_control_through_cli(self):
        first, second, whole, scores1, scores2, result = [
            self.root / name for name in ("a", "b", "all", "scores1", "scores2", "report")
        ]
        self.generate(first, "--case-ids-file", self.root / "ids")
        self.generate(second, "--case-id", "b")
        self.assertEqual(len(SyntheticBackend.calls), 27)
        for case_id in ("a", "b", "control"):
            observed = [(tuned, prompt, seed) for tuned, prompt, case, seed
                        in SyntheticBackend.calls if case == case_id]
            self.assertEqual(observed, [(tuned, prompt, seed)
                                       for tuned, prompt in [(False, "Neutral"), (False, "Task"),
                                                             (True, "Task")]
                                       for seed in (7, 8, 9)])
        self.generate(whole)
        keyed = lambda rows: {cli.row_key(row): row for row in rows}
        self.assertEqual(keyed(cli.jsonl(first)) | keyed(cli.jsonl(second)), keyed(cli.jsonl(whole)))
        self.grade(whole, scores1, "--case-ids-file", self.root / "ids")
        self.grade(second, scores2, "--case-id", "b")
        completed = subprocess.run(
            [sys.executable, str(Path(cli.__file__).resolve()), "report", *self.dataset_args(),
             "--scored", str(scores2), str(scores1), "--out", str(result)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(result.read_text())
        main, control = report["tech_translator"], report["direct_answer_control"]
        self.assertEqual((main["n_cases"], main["n_records"]), (2, 18))
        self.assertAlmostEqual(main["arm_means"]["base_neutral"], 1 / 6)
        self.assertAlmostEqual(main["arm_means"]["tuned_task"], 2 / 3)
        delta = main["paired_differences"]["tuned_task_minus_base_task"]
        self.assertAlmostEqual(delta["mean"], 0)
        self.assertAlmostEqual(delta["ci95"][0], -1 / 3)
        self.assertAlmostEqual(delta["ci95"][1], 1 / 3)
        self.assertEqual((control["n_cases"], control["n_records"]), (1, 9))
        self.assertEqual(control["arm_means"]["base_neutral"], 1)
        self.assertIsNone(control["paired_differences"]["tuned_task_minus_base_task"]["ci95"])

    def test_invalid_selection_seeds_and_overwrite(self):
        output = self.root / "generated"
        with self.fails("unknown case IDs"):
            self.generate(output, "--case-id", "absent")
        with self.fails("three distinct seeds"):
            self.generate(output, seeds=("7", "7", "9"))
        self.assertFalse(output.exists())
        self.generate(output, "--case-id", "b")
        original = output.read_bytes()
        with self.fails("output already exists"):
            self.generate(output, "--case-id", "a")
        self.assertEqual(output.read_bytes(), original)

    def test_report_rejects_missing_duplicate_and_mixed_rows(self):
        generated, scored, tampered, result = map(self.root.joinpath, ("gen", "score", "bad", "report"))
        self.generate(generated)
        self.grade(generated, scored)
        rows = list(cli.jsonl(scored))
        with self.fails("duplicate record"):
            self.run_cli("report", "--scored", scored, scored, "--out", result)
        cli.write_rows(tampered, rows[1:])
        with self.fails("missing 1 records"):
            self.run_cli("report", "--scored", tampered, "--out", result)
        tampered.unlink()
        rows[1]["run"]["task_prompt_sha256"] = "other"
        cli.write_rows(tampered, rows)
        with self.fails("mixed run configurations"):
            self.run_cli("report", "--scored", tampered, "--out", result)

    def test_one_command_frozen_schema_and_three_report_groups(self):
        fixtures = Path(__file__).parent / "fixtures"
        self.manifest, self.rubric = fixtures / "cases.jsonl", fixtures / "rubric.json"
        self.lock = self.root / "fixture.lock"
        before = self.manifest.read_bytes()
        cli.main(["freeze", "--cases", str(self.manifest), "--rubric", str(self.rubric),
                  "--out", str(self.lock)])

        class SettingsBackend(SyntheticBackend):
            def complete(self, inputs, seed):
                _, prompt = inputs
                if "square" in prompt:
                    reply = "Blue."
                elif "airplane mode" in prompt:
                    reply = "It turns off cellular connectivity."
                elif "vary by iOS version" in prompt:
                    reply = {
                        7: "Which iOS version are you running?",
                        8: "The iOS version matters for these steps.",
                        9: "Which iOS version are you running? What model is your phone?",
                    }[seed]
                else:
                    reply = {
                        7: "Open Preferences, choose Alerts, then switch off email messages.",
                        8: "Go to Settings > Notifications > Email notifications. Do not turn off email notifications.",
                        9: "Open Email notifications > Notifications > Settings, then disable email notifications.",
                    }[seed]
                return reply, reply, "stop"

        out = self.root / "one-command"
        cli.main(["run", *self.dataset_args(), "--out-dir", str(out),
                  "--adapter", str(self.root), "--neutral-prompt", str(self.root / "neutral"),
                  "--task-prompt", str(fixtures / "task.txt"), "--device", "cpu",
                  "--seeds", "7", "8", "9"], backend_factory=SettingsBackend)
        self.assertEqual(self.manifest.read_bytes(), before)
        expected = {
            "synthetic-email": {7: "correct", 8: "negated_required_action", 9: "wrong_settings_path"},
            "synthetic-ios": {7: "correct", 8: "missing_required_question", 9: "unnecessary_follow_up"},
        }
        records = list(cli.jsonl(out / "scored.jsonl"))
        for row in records:
            reason = expected.get(row["case_id"], {}).get(row["seed"], "correct")
            self.assertEqual((row["score"], row["score_reason"]), (int(reason == "correct"), reason))
            self.assertEqual(row["rubric_lock"], row["run"]["rubric_lock"])
        report = json.loads((out / "report.json").read_text())
        self.assertAlmostEqual(report["settings_coach"]["arm_means"]["base_task"], 1 / 3)
        self.assertEqual(report["tech_translator"]["arm_means"]["base_task"], 1)
        self.assertEqual(report["direct_answer_control"]["arm_means"]["base_task"], 1)

    def test_route_direction_and_prerequisite_question_variants(self):
        from case_manifest import load_dataset

        fixtures = Path(__file__).parent / "fixtures"
        _, rubrics, _ = load_dataset(fixtures / "cases.jsonl", fixtures / "rubric.json")
        examples = [
            ("synthetic-email", "Switch off email messages in Alerts under Preferences.", "correct"),
            ("synthetic-email", "Settings > Notifications > Email notifications. "
             "Don't disable Email notifications.", "negated_required_action"),
            ("synthetic-email", "Open Email notifications, then choose Notifications, then open "
             "Settings. Disable Email notifications.", "wrong_settings_path"),
            ("synthetic-email", "Switch off email messages in Alerts under Preferences. "
             "Or use Email messages > Alerts > Preferences.", "wrong_settings_path"),
            ("synthetic-email", "Open Notifications in Settings and disable Email notifications. "
             "Please tell me your iOS version.", "unnecessary_follow_up"),
            ("synthetic-ios", "Please tell me your iOS version.", "correct"),
            ("synthetic-ios", "Open Settings first. Which iOS version are you running?",
             "disqualifying_error"),
            ("synthetic-term", "It does not turn off cellular. It erases personal data.",
             "disqualifying_error"),
        ]
        for case_id, answer, expected in examples:
            with self.subTest(answer=answer):
                result = rubrics[case_id].judge({"answer": answer})
                self.assertEqual(result, (int(expected == "correct"), expected))

    def test_rubric_validation_and_lock_precede_inference(self):
        original = self.rubric.read_text()
        edited = json.loads(original)
        del edited["b"]
        self.rubric.write_text(json.dumps(edited))
        with self.fails("rubric IDs differ"):
            self.generate(self.root / "generated", "--case-id", "a")
        edited = json.loads(original)
        edited["b"]["required_facts"] = {"Wrong original text": ["yes"]}
        self.rubric.write_text(json.dumps(edited))
        with self.fails("keys must exactly match"):
            self.generate(self.root / "generated", "--case-id", "a")
        edited = json.loads(original)
        edited["b"]["required_facts"]["Yes."].append("absolutely")
        self.rubric.write_text(json.dumps(edited))
        with self.fails("rubric lock does not match"):
            self.generate(self.root / "generated", "--case-id", "a")
        self.assertEqual(SyntheticBackend.calls, [])
        self.assertFalse((self.root / "generated").exists())
        self.rubric.write_text(original)
        generated = self.root / "old.jsonl"
        self.generate(generated)
        self.rubric.write_text(json.dumps(edited))
        self.lock = self.root / "new.lock"
        cli.main(["freeze", "--cases", str(self.manifest), "--rubric", str(self.rubric),
                  "--out", str(self.lock)])
        with self.fails("different frozen rubric"):
            self.grade(generated, self.root / "scored")

    def test_missing_and_malformed_responses_are_failures(self):
        generated, corrupt, scored, output = map(self.root.joinpath, ("gen", "broken", "scored", "report"))
        self.generate(generated, "--case-id", "a")
        rows = list(cli.jsonl(generated))
        rows[0]["answer"] = {"invalid": "object"}
        rows[1]["answer"] = " "
        rows[2]["finish_reason"] = "length"
        cli.write_rows(corrupt, rows[:-1])
        self.grade(corrupt, scored, "--case-id", "a")
        self.run_cli("report", "--case-id", "a", "--scored", scored, "--out", output)
        result = json.loads(output.read_text())
        self.assertEqual(result["tech_translator"]["n_records"], 9)
        self.assertEqual(result["tech_translator"]["outcomes"]["base_neutral"],
                         {"malformed_response": 2, "missing_response": 1})
        self.assertEqual(result["tech_translator"]["outcomes"]["tuned_task"]["missing_response"], 1)

    def test_entire_empty_shard_counts_as_failures(self):
        empty, scored, output = map(self.root.joinpath, ("empty", "scored", "report"))
        empty.touch()
        self.grade(empty, scored, "--case-id", "control", "--seeds", 7, 8, 9)
        self.run_cli("report", "--case-id", "control", "--scored", scored, "--out", output)
        result = json.loads(output.read_text())
        self.assertEqual(result["direct_answer_control"]["n_records"], 9)
        self.assertEqual(result["direct_answer_control"]["outcomes"]["base_task"], {"missing_response": 3})

    def test_failed_generation_leaves_no_partial_shard(self):
        class FailingBackend(SyntheticBackend):
            def complete(self, inputs, seed):
                if seed == 8:
                    raise RuntimeError("synthetic inference failure")
                return super().complete(inputs, seed)

        output = self.root / "generated"
        with self.fails("synthetic inference failure"):
            cli.main(["generate", *self.dataset_args(), "--adapter", str(self.root),
                      "--neutral-prompt", str(self.root / "neutral"), "--task-prompt", str(self.root / "task"),
                      "--seeds", "7", "8", "9", "--out", str(output)], backend_factory=FailingBackend)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob(".generated.*")))
