"""Validate the frozen BoomEZ evaluation or a freshly authored replacement."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

FROZEN_SHA256 = "8e1ec7b2a4296328fe6001da5dca31712e12ec69ae59fdaf6db2803ff06932e2"
GROUP_COUNTS = {"tech_translator": 12, "settings_coach": 12, "direct_answer_control": 12}
STRING_FIELDS = (
    "id", "group", "topic", "user_prompt", "response_preference",
    "apple_source_url", "pass_rule",
)
LIST_FIELDS = ("required_facts", "disqualifying_errors")
FIELDS = set(STRING_FIELDS + LIST_FIELDS + ("applicable_ios_version", "expected_next_action"))


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def validate(path, fresh):
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if not fresh and digest != FROZEN_SHA256:
        raise ValueError(f"frozen SHA-256 mismatch: {digest}")

    groups = Counter()
    ids = set()
    for number, line in enumerate(data.splitlines(), start=1):
        try:
            row = json.loads(line, object_pairs_hook=unique_keys)
        except ValueError as exc:
            raise ValueError(f"line {number}: invalid JSON or duplicate key") from exc
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError(f"line {number}: unexpected case fields")
        for field in STRING_FIELDS:
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"line {number}: {field} must be a nonempty string")
        for field in LIST_FIELDS:
            if not isinstance(row[field], list):
                raise ValueError(f"line {number}: {field} must be a list")
        version = row["applicable_ios_version"]
        if version is not None and not isinstance(version, str):
            raise ValueError(f"line {number}: iOS version must be a string or null")
        group = re.sub(r"[^a-z0-9]+", "_", row["group"].lower()).strip("_")
        action = row["expected_next_action"]
        if group == "settings_coach":
            if not isinstance(action, dict) or not action:
                raise ValueError(f"line {number}: expected a next-action object")
        elif action is not None:
            raise ValueError(f"line {number}: expected a null next action")
        case_id = row["id"].strip()
        if case_id in ids:
            raise ValueError(f"line {number}: duplicate case ID")
        ids.add(case_id)
        groups[group] += 1

    if groups != GROUP_COUNTS:
        raise ValueError("expected 12 cases in each of the three groups")
    print(f"SHA-256: {digest}")
    print("Valid cases: 36 (12 Tech Translator, 12 Settings Coach, 12 direct-answer controls)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--fresh", action="store_true", help="Validate newly authored cases without the frozen hash.")
    args = parser.parse_args()
    try:
        validate(args.jsonl, args.fresh)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")


if __name__ == "__main__":
    main()
