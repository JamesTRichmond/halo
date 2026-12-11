# BoomEZ Apple reference selector

This local command converts an approved versioned library and case JSONL
into the exact reference-set format accepted by `final-rerun.sh`.
It uses Python 3.10+ and the standard library. It makes no network or model
calls.

## Freeze, select, and pass to HALO

Leader should review the Apple source cards and matching phrases and freeze
the library and selector **before the frozen final cases are used**. Keep
the lock alongside the approved library. The lock binds the exact
library bytes, selector bytes, and both version identifiers. The
selector enforces a matching lock. The approval and its timing belong
to the human workflow.

```sh
python3 select_references.py freeze \
  --library apple-reference-library.json --out apple-reference-library.lock.json

python3 select_references.py select \
  --library apple-reference-library.json --lock apple-reference-library.lock.json \
  --cases approved-cases.jsonl --out-dir reference-selection
```

Choose a new output directory. For each JSONL row, the command uses
`id` for output mapping and `user_prompt` as the only retrieval query.
Only that ID/question projection is hashed in case provenance. Neither
grades, expected actions, rubric fields, nor model outputs are inputs
to matching. They can be absent from the input file.

The output directory contains:

| File | Contents |
| --- | --- |
| `reference-set.json` | Case IDs mapped to arrays of cards with exactly `source_url`, `ios_version`, and `text`. |
| `selection-metadata.json` | Library SHA-256 and version, selector SHA-256 and version, ID/question projection hash, reference-set SHA-256, and coverage counts. |

Use the printed SHA-256 or the `reference_set_sha256` metadata field as
the actual pin in the existing Halo command:

```text
--reference-set reference-selection/reference-set.json --reference-set-sha256 <reference_set_sha256>
```

The reported coverage distinguishes cases with cards, cases without a
reliable topic match, known installed versions without compatible cards,
cases that retain multiple documented versions, tie resolutions, and
total emitted cards.

## Library format and deterministic rules

Use `tests/fixtures/library.json` as a synthetic example. The library
contains `schema_version: 1`, a `library_version` string, and a
`topics` array. Each topic has a stable lowercase ASCII `id`, `cards`,
and at least one of these fields:

- `match_all` is an array of alternative rules. Each rule is a list of
  contiguous phrases. Every listed phrase must occur somewhere in
  the question. Each rule must have at least two tokens in total.
  For example, `[["notes", "lock screen"], ["lockscreen notes"]]`
  matches both words/phrases in the first rule or the complete phrase in
  the second rule.
- `standalone_terms` allows distinctive single-token names such as
  `AirDrop`. Keep generic terms such as `settings` out of this field.

Cards have globally unique stable lowercase ASCII IDs, an Apple HTTPS
`source_url`, a numeric `ios_version` label such as `iOS 18` or
`iOS 18.2`, and source-grounded `text`. Store different documented
Settings paths as separate cards under the same topic. Validate the
actual source and content during review. The selector validates the URL
shape locally.

The selector uses Unicode NFKC normalization, case folding, and
whole-word tokenization. Across eligible topics it chooses the
highest token count in any matched rule, then the greatest number of
distinct matched rules, then the lexicographically smallest topic ID.
The library's topic and card order does not decide ties. Topic confidence
comes from the specific phrases approved in the library. With no rule
hit, the case emits `[]`.

A clearly self-reported installed iOS version narrows cards to
compatible numeric prefixes. For example, `iOS 18.2` can use a card
documented for `iOS 18`, and a question that supplies only `iOS 18` can
keep its documented patch alternatives. The recognizer accepts phrases
such as “I’m on iOS 18.2” and “my iPhone runs iOS 17”, and treats
hypotheticals, uncertain wording, and conflicting version mentions
conservatively. Generic version mentions and comparisons do not
establish the installed version. If no installed version is established,
the selector keeps all documented alternatives for the chosen topic.
If the installed version is known and none of the cards is compatible,
the case emits `[]`. Cards are ordered numerically by documented iOS
version and then lexicographically by card ID.

The matching rule has no learned or fuzzy fallback. A relevant question
with phrasing outside the frozen rules can emit an empty list.

## Synthetic checks

```sh
python3 -m unittest discover -s tests -v
```

`examples/synthetic-selection/` contains the actual generated
reference set and coverage sidecar for the bundled fixtures. The
bundled lock pins the synthetic library only.
