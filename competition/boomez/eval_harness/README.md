# BoomEZ evaluation on Halo 1.3.1

The harness uses Halo's active Python stack. `rerun.sh` invokes `python3` or
the interpreter selected by `PYTHON`. It performs no dependency installation
or environment creation. The stack needs CUDA PyTorch, Transformers with
Gemma 4 support, Accelerate and PEFT. Run it inside an existing allocation
with a local PEFT adapter. The model is
`google/gemma-4-E2B-it` at `4adf15748de9e1a0097b6274cee9c15836c41c37`.
The bundled chat template and decoding are shared across arms. A cold
checkpoint cache uses anonymous Hugging Face downloads. Use
`--local-files-only` to require a populated cache.

## Frozen cases and separate rubric

Provide the original JSONL as `--cases`. The harness reads every row and
leaves the file untouched. The case fields are:

| Field | Accepted value |
| --- | --- |
| `id` | Unique nonempty case ID string |
| `user_prompt` | Nonempty text used as the model's user turn |
| `group` | Tech Translator, Settings Coach, or direct-answer control. Capitalization, spaces, underscores, and hyphens in group labels are normalized for reporting. |
| `required_facts` | List of distinct nonempty criterion strings, or a single string |
| `disqualifying_errors` | List of distinct nonempty criterion strings, or a single string |
| `expected_next_action` | Nonempty object, nonempty text, or null |
| `pass_rule` | Nonempty text |

The rubric is a separate JSON object keyed by `id`, with one entry for
each case. `tests/fixtures/rubric.json` is a fully worked example.
Each rubric entry contains:

- `required_facts` and `disqualifying_errors`. Map each exact source
  criterion string to a nonempty list of phrase aliases. Use an empty
  object if the source list is empty. Every required fact must be affirmed.
  An affirmed disqualifying error fails the case.
- `expected_next_action`. Set `source` to the exact original value, and
  `kind` to `step`, `question`, or `none`. A `step` or `question`
  requires an `aliases` list. A step requires the action to be affirmed.
  A question requires exactly one recognized request for the specified
  information. `none` covers cases where the answer suffices.
- `pass_rule`. Copy the source text exactly. Encode any additional
  prose constraints as `pass_rule_checks.required` or
  `pass_rule_checks.forbidden` alias groups, as ordered `settings_paths`,
  or as the structured expected action. Each Settings path lists its
  steps from root to leaf, with a list of aliases per step.
  A forward path and explicit prose containment are supported.
  Reversed navigation instructions fail.

Review these rules before inference. The scorer enforces the structured
checks conjunctively. It uses declared phrases and bounded negation
detection, so handling new paraphrases or restrictions in the prose
requires encoding them in the rubric. For example, encode an unwanted
second action as a disqualifier when a case rules it out. Missing,
malformed, or truncated responses receive zero.

Freeze the reviewed corpus and rubric once before launching any shard:

```sh
python3 boomez_eval.py freeze \
  --cases tests/fixtures/cases.jsonl \
  --rubric tests/fixtures/rubric.json \
  --out synthetic-rubric.lock.json
```

The lock records SHA-256 hashes of both input files and the scorer version.
Keep the lock with the reviewed rubric. Generation checks the lock before
loading the model. Scoring and reporting check the same hashes against
the lock and the records. If any scoring inputs change, freeze a new
lock and regenerate the affected evaluation using that new lock.

## One-command evaluation after freezing

```sh
./rerun.sh \
  --cases tests/fixtures/cases.jsonl \
  --rubric tests/fixtures/rubric.json \
  --rubric-lock synthetic-rubric.lock.json \
  --neutral-prompt tests/fixtures/neutral.txt \
  --task-prompt prompts/task.txt \
  --adapter /path/to/local/adapter \
  --seeds 7 8 9 \
  --out-dir synthetic-results
```

The run emits `generated.jsonl`, `scored.jsonl`, and `report.json`.
Records are keyed by `(case_id, seed, arm)`. Three distinct seeds run across
the base neutral, base task, and tuned task arms. Both task arms use the
same prompt. The prompt asks for a single safe next step when the details
suffice, and one focused question when a missing detail changes the step.
The adapter must contain `adapter_config.json` and
`adapter_model.safetensors` and identify the pinned Hub model as its base.
When supplied in the adapter configuration, the base revision must match.

Use disjoint `--case-id` or `--case-ids-file` selections and separate output
directories for shards. Each shard uses the same full cases, rubric and
lock. Standalone `generate`, `score`, and `report` also take those three
inputs. The combined report exposes `tech_translator`, `settings_coach`,
and `direct_answer_control` independently:

```sh
python3 boomez_eval.py report \
  --cases cases.jsonl --rubric rubric.json --rubric-lock rubric.lock.json \
  --scored shard-a/scored.jsonl shard-b/scored.jsonl --out combined.json
```

Paired 95% bootstrap intervals resample cases within each group, keeping
their full set of arms and seeds together. A group with fewer than two
cases has no interval. To score an entirely empty generated shard via
`score`, pass the original three `--seeds` and select that shard's IDs.

## Tests

```sh
HF_HUB_OFFLINE=1 python3 -m unittest discover -s tests -v
```

The inference test uses fabricated Gemma and PEFT weights and runs when
the inference dependencies are available. The other tests use only the
standard library. The archive includes only synthetic cases.
