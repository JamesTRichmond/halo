"""Deterministic scoring using approved phrases for the frozen case criteria."""
from dataclasses import dataclass
import re
import unicodedata

WORD = re.compile(r"[^\W_]+", re.UNICODE)
CLAUSE_BREAK = re.compile(r"[.!?;:\n]+|,\s*(?:but|instead|however)\b|\b(?:but|however|instead)\b")
ASK = re.compile(
    r"^(?:please )?(?:share|provide|specify|confirm|clarify)\b|\b(?:let me know|tell me|"
    r"would you like|do you want|can (?:you|i help)|could you|"
    r"(?:what|which) (?:version|ios))\b"
)
BAD_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]|<\|[^>]*>|<[^<]*\|>")
NON_ANSWER_PROTOCOL = re.compile(r"<\|(?:turn|channel|tool|call|response|think)")
NAVIGATION = set(
    "and then next now after that go going head navigate navigating to into open opening "
    "click clicking tap tapping select selecting choose choosing pick expand view find under "
    "within inside in from on menu tab page section panel option toggle switch turn set "
    "disable off the your is are located found listed".split()
)
CONTAINMENT = {"under", "within", "inside", "in"}
SEQUENCE = {"then", "next", "after", "open", "tap", "click", "choose", "select", "to", "into"}
NEGATORS = {"not", "never", "avoid", "without", "cannot", "neither"}
REQUIRED_TAIL = re.compile(r"^\s+(?:(?:it|this|that|option|setting)\s+)?"
                           r"(?:is|are|was|would be)\s+(?:not|never)\b")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return re.sub(r"n['’]t\b", " not", text)


def words(text):
    return tuple(WORD.findall(normalize(text)))


def aliases(value):
    if not isinstance(value, list) or not value or any(
        not isinstance(text, str) or not words(text) for text in value
    ):
        raise ValueError("expected a nonempty list of text aliases")
    return tuple(words(text) for text in value)


def mapped_aliases(mapping, criteria, field):
    if not isinstance(mapping, dict) or mapping.keys() != set(criteria):
        raise ValueError(f"rubric {field} keys must exactly match the source criteria")
    return tuple(aliases(mapping[criterion]) for criterion in criteria)


def spans(text, options):
    for option in options:
        size = len(option)
        for index in range(len(text) - size + 1):
            if text[index:index + size] == option:
                yield index, index + size


def asserted(text, options):
    matches = False
    negated = False
    for clause in CLAUSE_BREAK.split(text):
        tokens = list(WORD.finditer(clause))
        clause_words = tuple(token.group() for token in tokens)
        for start, end in spans(clause_words, options):
            prefix = clause_words[max(start - 8, 0):start]
            tail = clause[tokens[end - 1].end():]
            if any(token in NEGATORS and prefix[index:index + 2] != ("not", "only")
                   for index, token in enumerate(prefix)) or REQUIRED_TAIL.match(tail):
                negated = True
            else:
                matches = True
    return matches, negated


def route_matches(text, route, *, direction="forward"):
    tokens = list(WORD.finditer(text))
    route_words = tuple(token.group() for token in tokens)
    ends = {(end, False) for _, end in spans(route_words, route[0])}
    for step in route[1:]:
        next_ends = set()
        for start, end in spans(route_words, step):
            for previous, directed in ends:
                if not 0 <= start - previous <= 8:
                    continue
                gap = route_words[previous:start]
                punctuation = text[tokens[previous - 1].end():tokens[start].start()]
                if not all(word in NAVIGATION for word in gap) or re.search(r"[!?.;←<]", punctuation):
                    continue
                describes_containment = (
                    bool(CONTAINMENT.intersection(gap)) and not SEQUENCE.intersection(gap)
                    and not re.search(r"[→>»]", punctuation)
                )
                if direction == "containment" and not describes_containment:
                    continue
                next_ends.add((end, directed or not describes_containment))
        ends = next_ends
    return bool(ends) if direction == "containment" else any(directed for _, directed in ends)


def response_requests(text):
    return [part.strip() for part in re.findall(r"[^.!?;\n]+[.!?;]?", text)
            if part.rstrip().endswith("?") or ASK.search(part.strip())]


@dataclass(frozen=True)
class Rubric:
    required: tuple
    forbidden: tuple
    routes: tuple
    action_kind: str
    action_aliases: tuple

    @classmethod
    def from_entry(cls, case, entry, facts, errors):
        fields = {"required_facts", "disqualifying_errors", "expected_next_action",
                  "pass_rule", "pass_rule_checks", "settings_paths"}
        if not isinstance(entry, dict) or entry.keys() - fields:
            raise ValueError("rubric has unknown fields or is not an object")
        if entry.get("pass_rule") != case["pass_rule"]:
            raise ValueError("rubric pass_rule must reproduce the source pass_rule")
        required = mapped_aliases(entry.get("required_facts"), facts, "required_facts")
        forbidden = mapped_aliases(entry.get("disqualifying_errors"), errors, "disqualifying_errors")
        checks = entry.get("pass_rule_checks", {})
        if not isinstance(checks, dict) or checks.keys() - {"required", "forbidden"}:
            raise ValueError("pass_rule_checks accepts required and forbidden alias groups")
        for field in ("required", "forbidden"):
            if not isinstance(checks.get(field, []), list):
                raise ValueError(f"pass_rule_checks {field} must be a list of alias groups")
        required += tuple(map(aliases, checks.get("required", [])))
        forbidden += tuple(map(aliases, checks.get("forbidden", [])))
        path_list = entry.get("settings_paths", [])
        if not isinstance(path_list, list) or any(not isinstance(path, list) or len(path) < 2
                                                  for path in path_list):
            raise ValueError("settings_paths must be a list of paths of at least two steps")
        routes = tuple(tuple(map(aliases, path)) for path in path_list)
        action = entry.get("expected_next_action")
        if (not isinstance(action, dict) or "source" not in action
                or action["source"] != case["expected_next_action"]
                or action.keys() - {"source", "kind", "aliases"}):
            raise ValueError("rubric expected_next_action must bind to the source and declare a kind")
        kind = action.get("kind")
        if kind not in ("none", "step", "question"):
            raise ValueError("expected_next_action kind must be none, step or question")
        if (case["expected_next_action"] is None) != (kind == "none"):
            raise ValueError("a null expected_next_action requires kind none")
        if kind == "none" and action.get("aliases", []):
            raise ValueError("an action of kind none has no aliases")
        action_aliases = () if kind == "none" else aliases(action.get("aliases"))
        if not (required or routes or action_aliases):
            raise ValueError("rubric needs a required fact, Settings path, or expected action")
        return cls(required, forbidden, routes, kind, action_aliases)

    def judge(self, record):
        if record is None or record.get("answer") is None:
            return 0, "missing_response"
        answer = record["answer"]
        raw = record.get("raw_completion")
        if (not isinstance(answer, str) or BAD_TEXT.search(answer)
                or (isinstance(raw, str) and NON_ANSWER_PROTOCOL.search(raw))
                or record.get("finish_reason") not in (None, "stop")):
            return 0, "malformed_response"
        if not answer.strip():
            return 0, "missing_response"

        text = normalize(answer)
        requests = response_requests(text)
        if self.action_kind == "question":
            if not requests or not asserted(requests[0], self.action_aliases)[0]:
                return 0, "missing_required_question"
            if len(requests) != 1:
                return 0, "unnecessary_follow_up"
        elif requests:
            return 0, "unnecessary_follow_up"
        if any(asserted(text, options)[0] for options in self.forbidden):
            return 0, "disqualifying_error"
        if self.action_kind == "step":
            affirmative, negated = asserted(text, self.action_aliases)
            if negated:
                return 0, "negated_required_action"
            if not affirmative:
                return 0, "missing_required_action"
        if self.routes:
            direct = any(route_matches(text, path) for path in self.routes)
            contained = any(route_matches(text, path[::-1], direction="containment") for path in self.routes)
            reversed_path = any(
                route_matches(text, path[::-1], direction="reverse") for path in self.routes
            )
            if reversed_path or not (direct or contained):
                return 0, "wrong_settings_path"
        for fact in self.required:
            affirmative, negated = asserted(text, fact)
            if negated or not affirmative:
                return 0, "negated_required_fact" if negated else "missing_required_fact"
        return 1, "correct"
