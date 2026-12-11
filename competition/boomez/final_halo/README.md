# BoomEZ final HALO rerun

Run from the root of this checkout in the existing Halo 1.3.1 allocation.
Use the image's active Python, or set `PYTHON` to that stack's Python
executable. The launcher creates no Python environment and installs no
packages. It requires the installed CUDA PyTorch, Transformers Gemma 4,
Accelerate, PEFT, and Hugging Face Hub client. It does not allocate a GPU.

## Exact invocation

Set these paths and values in the Halo shell before running the command:
`FINAL_CASES` (frozen JSONL), `FINAL_RUBRIC` (separate rubric JSON),
`FINAL_RUBRIC_LOCK` (existing matching lock), `ADAPTER_REPO` (public
`org/name`), `ADAPTER_REVISION` (full 40-character Hub commit SHA),
`HALO_HUB_CACHE` (external Hub cache directory), and `FINAL_RESULTS`
(a new, separate directory outside the checkout).

```sh
./final-rerun.sh \
  --cases "$FINAL_CASES" --rubric "$FINAL_RUBRIC" --rubric-lock "$FINAL_RUBRIC_LOCK" \
  --adapter-repo "$ADAPTER_REPO" --adapter-revision "$ADAPTER_REVISION" \
  --cache-dir "$HALO_HUB_CACHE" --out-dir "$FINAL_RESULTS" \
  --seeds 17 43 101 --device cuda
```

The rerun uses the neutral and task prompts in the bundle by default.
Use `--neutral-prompt` and `--task-prompt` to point to the exact approved
entry prompts if they differ. Choose and record those files before the
run. The patched backend uses
`google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37`,
the bundled chat template, and a common decoding configuration. Its
text and vision attention use SDPA and the audio configuration uses eager
attention. It loads the Gemma base once, completes both base arms, and
attaches the adapter once for the tuned task arm.

Hub calls are anonymous. The online adapter check verifies the repository
is public and ungated and the resolved commit matches the argument. Only
`adapter_config.json` and `adapter_model.safetensors` are requested from
that revision. The patched backend validates the adapter's declared base
and declared revision if provided. Provenance records the adapter repo,
commit, both file hashes, base revision, prompt hashes, tokenizer chat
template hash, and runtime stack. Use `--local-files-only` only for a
previously verified cache or for synthetic tests. Use a new or empty
cache for the first public end-to-end acceptance test.

## If the selected entry uses references

Prepare a JSON object whose keys match the frozen case IDs exactly.
Each value is an ordered array of cards. Each card stores `source_url`
(HTTPS), `ios_version`, and `text`. Use an empty array for a case with
no evidence. Keep the rubric, expected answers, and case scoring
metadata out of the cards. Preserve the exact file bytes and SHA-256
before the evaluation. The launcher verifies the pin and case coverage
before contacting the Hub.

Append these options to the same invocation:

```sh
--reference-set "$PINNED_REFERENCE_SET" --reference-set-sha256 "$PINNED_REFERENCE_SHA256"
```

Each case's ordered evidence and rendered user message stay identical in
all three arms. The two task arms must also match on complete chat messages
and actual encoded inputs. This keeps the neutral-vs-task and task-vs-tuned
comparisons on a common evidence condition. When references are absent,
each arm receives just the original user prompt.

## Results and remaining H200 checks

A run publishes the results directory after generation, verification,
scoring, and reporting all succeed. `VERIFICATION.json` records the exact
case × arm × seed coverage and prompt/evidence checks. `generated.jsonl`
and `scored.jsonl` are keyed by case, seed, and arm. `SUMMARY.md` opens
with the direct-answer controls and shows 95% paired uncertainty beside
the contrasts. `report.json` retains the full outcomes and provenance.
Intervals resample cases with their arms and seeds together. Groups
with fewer than two cases have no estimated interval.

After approval on H200, verify cold-cache, anonymous downloads of both
published revisions in Halo 1.3.1, full model and intended LoRA attachment,
BF16 with the patched attention settings, peak memory and wall time on
a short synthetic fixture run, and same-seed repeatability on that stack.
Then inspect the verification record and separate control results on the
authorized final run. No actual adapter selection or final case material
is included here.

## Synthetic CPU verification

On a system with the installed inference stack, run:

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python3 -m unittest discover -s tests -v
```

The shell regression constructs a temporary offline Hub cache with tiny
fabricated Gemma weights and a fabricated PEFT adapter. It runs the
actual launcher and checks all 36 generated and scored records.
`boomez-final-halo-tests.txt` contains the captured test output.
