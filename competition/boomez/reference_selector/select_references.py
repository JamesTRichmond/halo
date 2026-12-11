#!/usr/bin/env python3
"""Freeze an Apple reference library and select cards using only user questions."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata
from urllib.parse import urlsplit

SELECTOR_VERSION = "1.1.0"
LIBRARY_SCHEMA = 1
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_-]*")
WORD = re.compile(r"[^\W_]+", re.UNICODE)
VERSION = r"(?P<version>[1-9][0-9]*(?:\.[0-9]+){0,2})(?![\w]|\.[0-9])"
VERSION_LABEL = re.compile(r"iOS " + VERSION + r"(?P<minimum> or later)?")
VERSION_MENTION = re.compile(r"\bios(?:\s+version)?\s+" + VERSION)
INSTALLED_VERSION = re.compile(
    r"\b(?:(?:"
    r"i(?:'m| am)\s+(?:on|using|running)|"
    r"i\s+(?:use|run|have)|"
    r"my\s+iphone\s+(?:runs|is running|is on|uses|has)"
    r")\s+ios(?:\s+version)?|"
    r"my\s+(?:installed\s+)?ios\s+version\s+is"
    r")\s+" + VERSION
)
UNCERTAIN_BEFORE = re.compile(
    r"\b(?:if|whether|assuming|assume|suppose|maybe|perhaps|think|guess|might|probably|not|unsure)\b"
)
UNCERTAIN_AFTER = re.compile(
    r"^\s*(?:\?|(?:,\s*)?(?:i think|maybe|perhaps|probably|or|i guess)\b)"
)


def normalized(text):
    return unicodedata.normalize("NFKC", text).casefold().replace("’", "'")


def words(text):
    return tuple(WORD.findall(normalized(text)))


def version_tuple(text):
    return tuple(map(int, text.split(".")))


def installed_version(question):
    text = normalized(question)
    versions = set()
    for match in INSTALLED_VERSION.finditer(text):
        clause = re.split(r"[.!?;:\n]", text[:match.start()])[-1]
        if UNCERTAIN_BEFORE.search(clause) or UNCERTAIN_AFTER.match(text[match.end():]):
            continue
        versions.add(version_tuple(match["version"]))
    if len(versions) != 1:
        return None
    installed = next(iter(versions))
    mentions = {version_tuple(match["version"]) for match in VERSION_MENTION.finditer(text)}
    if any(not compatible(installed, version) for version in mentions):
        return None
    return installed


def compatible(installed, documented):
    common = min(len(installed), len(documented))
    return installed[:common] == documented[:common]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encode_json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class Card:
    card_id: str
    version: tuple
    minimum: bool
    payload: dict


@dataclass(frozen=True)
class Topic:
    topic_id: str
    rules: tuple
    cards: tuple


def read_cards(values, topic_id, seen_ids):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{topic_id}: cards must be a nonempty array")
    cards = []
    for row in values:
        if (not isinstance(row, dict)
                or row.keys() != {"id", "source_url", "ios_version", "text"}
                or not all(map(nonempty, row.values()))):
            raise ValueError(f"{topic_id}: a card needs id, source_url, ios_version and text")
        card_id = row["id"]
        if not IDENTIFIER.fullmatch(card_id) or card_id in seen_ids:
            raise ValueError(f"invalid or duplicate card ID: {card_id!r}")
        seen_ids.add(card_id)
        version = VERSION_LABEL.fullmatch(row["ios_version"])
        if not version:
            raise ValueError(f"{card_id}: ios_version must look like iOS 18, iOS 18.2, or iOS 18 or later")
        url = urlsplit(row["source_url"])
        host = url.hostname or ""
        if (url.scheme != "https" or not (host == "apple.com" or host.endswith(".apple.com"))
                or url.username is not None or any(char.isspace() for char in row["source_url"])):
            raise ValueError(f"{card_id}: source_url must be an Apple HTTPS URL")
        cards.append(Card(card_id, version_tuple(version["version"]), bool(version["minimum"]),
                          {key: row[key] for key in ("source_url", "ios_version", "text")}))
    return tuple(sorted(cards, key=lambda card: (card.version, card.card_id)))


def read_rules(row, topic_id):
    rules = set()
    phrase_rules = row.get("match_all", [])
    single_terms = row.get("standalone_terms", [])
    if not isinstance(phrase_rules, list) or not isinstance(single_terms, list):
        raise ValueError(f"{topic_id}: match_all and standalone_terms must be arrays")
    for phrases in phrase_rules:
        if not isinstance(phrases, list) or not phrases or not all(map(nonempty, phrases)):
            raise ValueError(f"{topic_id}: each match_all rule is a nonempty array of phrases")
        rule = tuple(sorted(words(phrase) for phrase in phrases))
        if not all(rule) or len(set(rule)) != len(rule) or sum(map(len, rule)) < 2:
            raise ValueError(f"{topic_id}: match_all rules need distinct phrases totaling at least two tokens")
        rules.add(rule)
    for term in single_terms:
        if not nonempty(term) or len(words(term)) != 1:
            raise ValueError(f"{topic_id}: each standalone_terms entry must be one distinctive token")
        rules.add((words(term),))
    if not rules:
        raise ValueError(f"{topic_id}: define at least one match rule")
    return tuple(sorted(rules))


def load_library(path):
    raw = path.read_bytes()
    library = json.loads(raw, object_pairs_hook=unique_object)
    if (not isinstance(library, dict) or library.keys() != {"schema_version", "library_version", "topics"}
            or type(library["schema_version"]) is not int or library["schema_version"] != LIBRARY_SCHEMA
            or not nonempty(library["library_version"]) or not isinstance(library["topics"], list)
            or not library["topics"]):
        raise ValueError("library needs schema_version 1, a library_version, and a nonempty topics array")
    topics = {}
    seen_cards = set()
    for row in library["topics"]:
        if (not isinstance(row, dict) or row.keys() - {"id", "match_all", "standalone_terms", "cards"}
                or not nonempty(row.get("id")) or not IDENTIFIER.fullmatch(row["id"])):
            raise ValueError("each topic needs a lowercase ASCII id, rules, and cards")
        topic_id = row["id"]
        if topic_id in topics:
            raise ValueError(f"duplicate topic ID: {topic_id!r}")
        topics[topic_id] = Topic(topic_id, read_rules(row, topic_id),
                                 read_cards(row.get("cards"), topic_id, seen_cards))
    lock = {
        "library_version": library["library_version"],
        "library_sha256": sha256(raw),
        "selector_version": SELECTOR_VERSION,
        "selector_sha256": sha256(Path(__file__).read_bytes()),
    }
    return topics, lock


def load_questions(path):
    questions = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                parsed = json.loads(line, object_pairs_hook=unique_object)
                if not isinstance(parsed, dict):
                    raise ValueError("expected a JSON object")
                case_id, question = parsed.get("id"), parsed.get("user_prompt")
                if not nonempty(case_id) or case_id != case_id.strip() or not nonempty(question):
                    raise ValueError("expected nonempty id and user_prompt strings")
                if case_id in questions:
                    raise ValueError(f"duplicate case ID: {case_id!r}")
                questions[case_id] = question
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not questions:
        raise ValueError("case file has no questions")
    return questions


def card_compatible(installed, card):
    if not card.minimum:
        return compatible(installed, card.version)
    installed_floor = (installed + (0, 0))[:3]
    minimum = (card.version + (0, 0))[:3]
    return installed_floor >= minimum


def select_question(question, topics):
    tokens = words(question)

    def contains(phrase):
        return any(tokens[i:i + len(phrase)] == phrase for i in range(len(tokens) - len(phrase) + 1))

    candidates = []
    for topic in topics.values():
        hits = [sum(map(len, rule)) for rule in topic.rules if all(map(contains, rule))]
        if hits:
            candidates.append((-max(hits), -len(hits), topic.topic_id))
    if not candidates:
        return [], "no_reliable_match", False
    best = min(candidates)
    tied = sum(candidate[:2] == best[:2] for candidate in candidates) > 1
    cards = topics[best[2]].cards
    version = installed_version(question)
    if version is None:
        status = "version_alternatives" if len({card.version for card in cards}) > 1 else "matched"
    else:
        cards = tuple(card for card in cards if card_compatible(version, card))
        status = "matched" if cards else "no_compatible_version"
    return [card.payload for card in cards], status, tied


def select(questions, topics, lock):
    selected = {}
    coverage = Counter()
    for case_id, question in sorted(questions.items()):
        cards, outcome, tied = select_question(question, topics)
        selected[case_id] = cards
        coverage[outcome] += 1
        coverage["score_ties_resolved"] += tied
    data = encode_json(selected)
    metadata = {
        **lock,
        "case_questions_sha256": sha256(encode_json(questions)),
        "reference_set_sha256": sha256(data),
        "coverage": {
            "total_cases": len(questions),
            "cases_with_cards": sum(bool(cards) for cards in selected.values()),
            "cases_without_cards": sum(not cards for cards in selected.values()),
            "cases_with_version_alternatives": coverage["version_alternatives"],
            "no_reliable_match": coverage["no_reliable_match"],
            "no_compatible_version": coverage["no_compatible_version"],
            "score_ties_resolved": coverage["score_ties_resolved"],
            "cards_emitted": sum(map(len, selected.values())),
        },
    }
    return data, metadata


def run(args):
    topics, lock = load_library(args.library)
    if args.command == "freeze":
        with args.out.open("xb") as stream:
            stream.write(encode_json(lock))
        print(f"Library SHA-256 {lock['library_sha256']}")
        return
    frozen = json.loads(args.lock.read_bytes(), object_pairs_hook=unique_object)
    if frozen != lock:
        raise ValueError("freeze lock does not match the library and selector bytes")
    target = args.out_dir
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"output directory already exists: {target}")
    questions = load_questions(args.cases)
    data, metadata = select(questions, topics, lock)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        (staging / "reference-set.json").write_bytes(data)
        (staging / "selection-metadata.json").write_bytes(encode_json(metadata))
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"Reference-set SHA-256 {metadata['reference_set_sha256']}")
    print(json.dumps(metadata["coverage"], sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="pin the library and selector before selection")
    freeze.add_argument("--library", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    select_cmd = commands.add_parser("select", help="emit a pinned HALO reference set")
    select_cmd.add_argument("--library", type=Path, required=True)
    select_cmd.add_argument("--lock", type=Path, required=True)
    select_cmd.add_argument("--cases", type=Path, required=True)
    select_cmd.add_argument("--out-dir", type=Path, required=True)
    try:
        run(parser.parse_args())
    except (OSError, ValueError) as error:
        parser.exit(2, f"BoomEZ reference selector: {error}\n")


if __name__ == "__main__":
    main()
