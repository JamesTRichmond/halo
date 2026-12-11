import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import select_references as selector

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"
SCRIPT = ROOT / "select_references.py"


class SelectorTest(unittest.TestCase):
    def setUp(self):
        self.topics, self.lock = selector.load_library(FIXTURES / "library.json")
        self.questions = selector.load_questions(FIXTURES / "cases.jsonl")

    def test_deterministic_topic_and_card_order(self):
        data, meta = selector.select(self.questions, self.topics, self.lock)
        reversed_cases = dict(reversed(list(self.questions.items())))
        reversed_topics = dict(reversed(list(self.topics.items())))
        self.assertEqual((data, meta), selector.select(reversed_cases, reversed_topics, self.lock))
        output = json.loads(data)
        self.assertEqual(list(output), sorted(self.questions))
        self.assertEqual(
            [card["source_url"].rsplit("/", 1)[1] for card in output["unknown-ios"]],
            ["notes-old", "notes-new-a", "notes-new-b"],
        )
        self.assertTrue(output["tie"][0]["source_url"].endswith("/demo-a"))
        self.assertEqual(meta["coverage"]["score_ties_resolved"], 1)

    def test_explicit_version_and_alternatives(self):
        raw, meta = selector.select(self.questions, self.topics, self.lock)
        data = json.loads(raw)
        self.assertEqual([card["ios_version"] for card in data["known-ios"]], ["iOS 18", "iOS 18"])
        self.assertEqual(data["comparison"], data["unknown-ios"])
        self.assertEqual(data["unsupported"], [])
        self.assertEqual(meta["coverage"], {
            "total_cases": 6, "cases_with_cards": 4, "cases_without_cards": 2,
            "cases_with_version_alternatives": 2, "no_reliable_match": 1,
            "no_compatible_version": 1, "score_ties_resolved": 1, "cards_emitted": 9,
        })
        self.assertEqual(meta["reference_set_sha256"], hashlib.sha256(raw).hexdigest())

    def test_version_detection_is_conservative(self):
        examples = {
            "My iPhone is on iOS 17.2.1. How do I get there?": (17, 2, 1),
            "My installed iOS version is 18. Where is the menu?": (18,),
            "If I’m on iOS 17, where is the menu?": None,
            "I'm on iOS 18, I think. Where is the menu?": None,
            "I have 17 photos. Where is the menu?": None,
            "Some docs mention iOS 18. Where is the menu?": None,
            "Do I need iOS 18? Where is the menu?": None,
            "I'm on iOS 17 or 18. Where is the menu?": None,
        }
        for question, expected in examples.items():
            with self.subTest(question=question):
                self.assertEqual(selector.installed_version(question), expected)

    def test_only_question_can_match(self):
        data, metadata = selector.select(self.questions, self.topics, self.lock)
        self.assertEqual(json.loads(data)["unrelated"], [])
        with TemporaryDirectory() as directory:
            modified = Path(directory) / "modified.jsonl"
            modified.write_text("".join(
                json.dumps({"id": key, "user_prompt": question, "required_facts": "demo screen",
                            "expected_next_action": "Notes Lock Screen", "model_output": "AirDrop"})
                + "\n" for key, question in self.questions.items()), encoding="utf-8")
            self.assertEqual((data, metadata),
                             selector.select(selector.load_questions(modified), self.topics, self.lock))
        self.assertEqual(selector.select_question("Something that is airdropped", self.topics)[0], [])
        self.assertTrue(selector.select_question("What does AIRDROP do?", self.topics)[0])

    def test_cli_freeze_then_select_and_reject_library_mutation(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            library = work / "library.json"
            library.write_bytes((FIXTURES / "library.json").read_bytes())
            pin, out = work / "frozen.json", work / "results"
            freeze = [sys.executable, str(SCRIPT), "freeze", "--library", str(library), "--out", str(pin)]
            self.assertEqual(subprocess.run(freeze, capture_output=True, check=False).returncode, 0)
            select = [sys.executable, str(SCRIPT), "select", "--library", str(library), "--lock", str(pin),
                      "--cases", str(FIXTURES / "cases.jsonl"), "--out-dir", str(out)]
            first = subprocess.run(select, capture_output=True, check=False, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            output = (out / "reference-set.json").read_bytes()
            self.assertEqual(output, selector.select(self.questions, self.topics, self.lock)[0])
            for cards in json.loads(output).values():
                for card in cards:
                    self.assertEqual(set(card), {"source_url", "ios_version", "text"})
            second_dir = work / "rejected"
            select[-1] = str(second_dir)
            library.write_bytes(library.read_bytes() + b"\n")
            rejected = subprocess.run(select, capture_output=True, check=False, text=True)
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("freeze lock does not match", rejected.stderr)
            self.assertFalse(second_dir.exists())


if __name__ == "__main__":
    unittest.main()
