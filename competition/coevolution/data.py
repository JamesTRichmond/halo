"""Build original coaching dialogues and separately held-out evaluation cases."""

# ruff: noqa: T201 - Printing is part of the command-line interface.

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from final_scenarios import FINAL_CAUSES, FINAL_EVIDENCE, FINAL_RATES
from scenarios import DEV_CAUSES, DEV_EVIDENCE, DEV_RATES, TRAIN_CAUSES, TRAIN_EVIDENCE, TRAIN_RATES

SEED = 20261205
SKILLS = ("denominator", "confounder", "evidence")
COACH = (
    "Coach the learner to reason independently. Spot the gap in their attempt. Give one specific hint "
    "without revealing the result unless they explicitly ask for a worked answer. Acknowledge a sound "
    "attempt and give them a way to check it. Use the selected move in your response."
)
NEUTRAL = "You are a helpful assistant. Follow the requested response format."
MODES = ("wrong", "partial", "correct", "hint", "worked")
SOURCES = {
    "train": (TRAIN_RATES, TRAIN_CAUSES, TRAIN_EVIDENCE),
    "dev": (DEV_RATES, DEV_CAUSES, DEV_EVIDENCE),
    "final": (FINAL_RATES, FINAL_CAUSES, FINAL_EVIDENCE),
}


def rate_case(row, rng):
    _, setting, event, exposure, a, b = row
    n, m = rng.sample(range(3, 24), 2)
    p, q = rng.sample(range(2, 16), 2)
    larger = a if p > q else b
    smaller = b if larger == a else a
    scene = (
        f"Two {setting} report {event}. {a} had {n * p} across {n * 100} {exposure}. "
        f"{b} had {m * q} across {m * 100} {exposure}. A colleague claims "
        f"the group with more {event} necessarily had the higher rate."
    )
    answer = f"{larger} had the higher rate. {a} was {p}% and {b} was {q}%."
    return (
        scene,
        answer,
        ("compare each count per unit of exposure", "put both groups on a common base of 100"),
        ("rank the raw totals", "divide both counts by the combined total"),
        f"What would the counts for {a} and {b} look like per 100 {exposure}?",
        f"Compare {event} per {exposure}, then check each percentage against its original total.",
        f"I think {smaller} must have the higher rate.",
        "Both groups need a denominator, but I don't know which.",
        f"I divided each count by its own total. {larger} had the higher rate.",
        (rf"\b{re.escape(larger)}\s+(?:had|has|is|was)\s+(?:the\s+)?higher", rf"\b(?:{p}|{q})\s*%"),
    )


def cause_case(row, rng):
    _, exposure, outcome, cause = row
    n, m = rng.sample(range(31, 180), 2)
    source = rng.choice(("a diary study", "a member survey", "a retrospective review", "a volunteer survey"))
    answer = f"{cause.capitalize()} could influence both who chose {exposure} and who had {outcome}."
    return (
        f"In {source}, {n} people chose {exposure} and {m} did not. The first group reported "
        f"{outcome}. A background form recorded {cause} before the choice. The report calls the difference causal.",
        answer,
        (f"check whether {cause} differs between the groups", f"compare people with similar {cause}"),
        ("treat group size as proof of cause", "assume a later outcome explains the earlier choice"),
        f"Which measurement was recorded before people chose {exposure}, and why might its timing matter?",
        f"Check whether {cause} relates to both the choice and the outcome before drawing a causal conclusion.",
        "The difference proves the intervention worked.",
        "Something about the groups might differ. I'm unsure what to check.",
        f"I would compare people with similar {cause} before calling this causal.",
        (rf"{re.escape(cause)}.{{0,48}}(?:influence|affect|explain).{{0,70}}(?:both|outcome|reported)",),
    )


def evidence_case(row, rng):
    _, claim, comparison = row
    week, count = rng.randrange(2, 25), rng.randrange(15, 81)
    source = rng.choice(("a staff review", "a public briefing", "an operations memo", "a volunteer report"))
    answer = f"A useful test would {comparison}. That checks the claim against a comparison group or condition."
    return (
        f"At week {week}, {source} drew on {count} observations. It argued: {claim}. "
        "Observations were collected only after the change.",
        answer,
        (comparison, "repeat the outcome measure using matched conditions before and after the change"),
        ("collect more observations under the new condition alone", "ask the change's author how convinced they are"),
        "How could you get the missing comparison without changing the way the outcome is measured?",
        "Check that the comparison varies the change and uses the same outcome measure on both sides.",
        "More observations under the new condition will prove it.",
        "I need a comparison but I'm unsure what to keep the same.",
        f"I would {comparison} so I had a comparison.",
        (re.escape(comparison),),
    )


def message(role, content):
    return {"role": role, "content": content}


def build_case(skill, row, index, rng):
    make_case = dict(zip(SKILLS, (rate_case, cause_case, evidence_case), strict=True))
    scene, answer, good, bad, hint, check, wrong, partial, correct, leaks = make_case[skill](row, rng)
    mode = MODES[index % len(MODES)]
    attempt = {
        "wrong": wrong,
        "partial": partial,
        "correct": correct,
        "hint": "I haven't solved this yet. Please give me a hint.",
        "worked": "Please give me the worked answer and explain the comparison.",
    }[mode]
    moves = [*good, *bad]
    rng.shuffle(moves)
    case_id = f"{row[0]}-{index:02d}"
    return {
        "id": case_id,
        "family": row[0],
        "skill": skill,
        "mode": mode,
        "scene": scene,
        "attempt": attempt,
        "moves": dict(zip("ABCD", moves, strict=True)),
        "valid_moves": [letter for letter, move in zip("ABCD", moves, strict=True) if move in good],
        "answer": answer,
        "hint": check if mode == "correct" else hint,
        "leaks": list(leaks),
    }


def user_turn(case, attempt=None):
    choices = "\n".join(f"{letter}. {move}" for letter, move in case["moves"].items())
    return (
        f"Case: {case['scene']}\nLearner: {case['attempt'] if attempt is None else attempt}\n"
        f"Possible next moves:\n{choices}\n"
        'Select one move and respond to the learner. Return JSON with keys "move" (A–D) '
        'and "response" (one or two sentences).'
    )


def dialogue(case):
    move = case["valid_moves"][0]
    reply = json.dumps({"move": move, "response": case["hint"]})
    worked = json.dumps({"move": move, "response": case["answer"]})
    messages = [message("system", COACH), message("user", user_turn(case))]
    if case["mode"] == "worked":
        return {"messages": [*messages, message("assistant", worked)]}
    return {
        "messages": [
            *messages,
            message("assistant", reply),
            message("user", "Now please give me the worked answer."),
            message("assistant", worked),
        ]
    }


def cases(split):
    count = 40 if split == "train" else 10
    result = []
    for skill, rows in zip(SKILLS, SOURCES[split], strict=True):
        for row in rows:
            rng = random.Random(f"{SEED}:{split}:{row[0]}")
            result.extend(build_case(skill, row, index, rng) for index in range(count))
    random.Random(f"{SEED}:{split}").shuffle(result)
    return result


def retention_dialogues():
    """Generate ordinary requests with native answer formats, independently of coaching cases."""
    rng = random.Random(f"{SEED}:ordinary-instructions")
    materials = ("cedar", "linen", "copper", "clay", "marble", "oak", "wool", "slate", "silk", "birch")
    names = ("Ari", "Mina", "Rosa", "Lee", "Jo", "Nico", "Sana", "Bo")
    systems = (NEUTRAL, "Answer the user's question.", "Help with everyday tasks.")
    rows = []
    for index in range(80):
        tag = f"K{index + 101}"
        person = rng.choice(names)
        first, second, third = rng.sample(materials, 3)
        packs, size, loose = rng.randrange(3, 16), rng.randrange(4, 19), rng.randrange(1, 9)
        opening = rng.randrange(6, 17)
        minutes = rng.choice((15, 30, 45))
        duration = rng.choice((20, 35, 50, 65, 80))
        end = 60 * opening + minutes + duration
        examples = (
            (
                f"Inventory {tag} has {packs} sealed bundles of {size} labels and {loose} loose labels. "
                "How many labels are available? Give just the count.",
                str(packs * size + loose),
            ),
            (
                f"Booking {tag} starts at {opening:02d}:{minutes:02d} and lasts {duration} minutes. "
                "When does it end? Use 24-hour HH:MM.",
                f"{end // 60:02d}:{end % 60:02d}",
            ),
            (
                f"Shipping note {tag} lists {person} as the recipient and {first} as the material. "
                "Which material should I pack? Reply with its name.",
                first,
            ),
            (
                f"Put the samples for catalog {tag} in alphabetical order: {first}, {second}, {third}. "
                "Separate the names with commas.",
                ", ".join(sorted((first, second, third))),
            ),
            (
                f"Convert the label '{person} {first} {tag}' into a lowercase filename. "
                "Join the words with hyphens and add .txt.",
                f"{person.lower()}-{first}-{tag.lower()}.txt",
            ),
            (
                f"Write one full sentence telling {person} that order {tag} is ready for collection.",
                f"{person}, your order {tag} is ready for collection.",
            ),
        )
        for offset, (prompt, answer) in enumerate(examples):
            rows.append(
                {
                    "messages": [
                        message("system", systems[(index + offset) % len(systems)]),
                        message("user", prompt),
                        message("assistant", answer),
                    ]
                }
            )
    return rows


def check_splits(splits):
    seen_families = set()
    seen_scenes = set()
    for split, rows in splits.items():
        families = {case["family"] for case in rows}
        scenes = {re.sub(r"[^a-z]+", " ", case["scene"].lower()).strip() for case in rows}
        ids = {case["id"] for case in rows}
        if seen_families & families or seen_scenes & scenes or len(ids) != len(rows):
            raise ValueError(f"Duplicate case or cross-split family/scene in {split}")
        seen_families.update(families)
        seen_scenes.update(scenes)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(path):
    splits = {split: cases(split) for split in SOURCES}
    check_splits(splits)
    path.mkdir(parents=True, exist_ok=True)
    training = [dialogue(case) for case in splits["train"]] + retention_dialogues()
    random.Random(f"{SEED}:mixed-training").shuffle(training)
    files = {
        "train.jsonl": training,
        "validation.jsonl": [dialogue(case) for case in splits["dev"]],
        "dev_cases.jsonl": splits["dev"],
        "final_cases.jsonl": splits["final"],
    }
    manifest = {name: {"count": len(rows), "sha256": write_rows(path / name, rows)} for name, rows in files.items()}
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(build(parser.parse_args().output), indent=2))
