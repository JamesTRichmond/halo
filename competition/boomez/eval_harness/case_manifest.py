"""Read the frozen cases and bind their deterministic rubrics to a lock."""
import hashlib
import json
import re

from response_scorer import Rubric

GROUPS = ("tech_translator", "settings_coach", "direct_answer_control")
SCORER = "local_rubric_v2"
FIELDS = ("id", "user_prompt", "group", "required_facts", "disqualifying_errors",
          "expected_next_action", "pass_rule")


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def source_texts(value, field):
    if isinstance(value, str):
        value = [value]
    if (not isinstance(value, list) or not all(map(nonempty, value))
            or len(set(value)) != len(value)):
        raise ValueError(f"{field} must contain distinct, nonempty strings")
    return value


def group_key(case):
    return re.sub(r"[\s_-]+", "_", case["group"].strip().casefold())


def load_dataset(cases_path, rubric_path):
    case_bytes, rubric_bytes = cases_path.read_bytes(), rubric_path.read_bytes()
    entries = json.loads(rubric_bytes.decode("utf-8"), object_pairs_hook=json_object)
    if not isinstance(entries, dict):
        raise ValueError("rubric must be a JSON object keyed by case ID")
    cases = {}
    for number, line in enumerate(case_bytes.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line, object_pairs_hook=json_object)
            if not isinstance(case, dict) or not all(field in case for field in FIELDS):
                raise ValueError(f"case requires these fields: {', '.join(FIELDS)}")
            case_id = case["id"]
            if not nonempty(case_id) or case_id != case_id.strip():
                raise ValueError("id must be a nonempty string without surrounding whitespace")
            if case_id in cases:
                raise ValueError(f"duplicate case id: {case_id!r}")
            if not nonempty(case["group"]) or group_key(case) not in GROUPS:
                raise ValueError(f"{case_id!r}: unknown group {case['group']!r}")
            if not nonempty(case["user_prompt"]) or not nonempty(case["pass_rule"]):
                raise ValueError(f"{case_id!r}: user_prompt and pass_rule must be nonempty text")
            action = case["expected_next_action"]
            if action is not None and not (nonempty(action) or (isinstance(action, dict) and action)):
                raise ValueError(f"{case_id!r}: expected_next_action must be a nonempty object, text or null")
            cases[case_id] = case
        except ValueError as exc:
            raise ValueError(f"{cases_path}:{number}: {exc}") from exc
    if not cases:
        raise ValueError("case file is empty")
    missing, extra = sorted(cases.keys() - entries.keys()), sorted(entries.keys() - cases.keys())
    if missing or extra:
        raise ValueError(f"rubric IDs differ from cases, missing={missing!r}, extra={extra!r}")

    rubrics = {}
    for case_id, case in cases.items():
        try:
            facts = source_texts(case["required_facts"], "required_facts")
            errors = source_texts(case["disqualifying_errors"], "disqualifying_errors")
            rubrics[case_id] = Rubric.from_entry(case, entries[case_id], facts, errors)
        except ValueError as exc:
            raise ValueError(f"{case_id!r}: {exc}") from exc
    lock = {
        "scorer": SCORER,
        "cases_sha256": hashlib.sha256(case_bytes).hexdigest(),
        "rubric_sha256": hashlib.sha256(rubric_bytes).hexdigest(),
    }
    return cases, rubrics, lock
