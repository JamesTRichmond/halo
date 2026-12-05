# Mistral handoff: CoEvolution HALO coach

## Mission

Continue the private CoEvolution Reasoning Coach entry for the White Circle HALO Competition. The model is intended to help adults evaluate everyday claims by identifying a missing reasoning step, offering one targeted hint, and giving a fresh problem for unaided practice. A worked answer is allowed only after an explicit request.

The entry is on the `ft-gpt-oss` track and trains `openai/gpt-oss-20b` with HALO supervised LoRA. The three skills are misleading denominators, plausible confounders, and evidence that would change a conclusion. James Richmond is the team lead. Claude is outside this project.

## Current repository state

- Checkout: `/Users/jamesrichmond/Documents/ChatGPT/Tavilly/Halo-CoEvolution`
- Branch: `work`
- Private origin: `https://github.com/JamesTRichmond/Halo-CoEvolution.git`
- Public fork remote exists as `public`, but nothing has been published there.
- Current pushed commit: `d428752a14d5ebcf144d9886460bc5a67bc0764b`
- Competition base: `b33183caa566f75af85d7d9d71b53f28ac91bd47`
- HALO image: `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
- Base model revision: `openai/gpt-oss-20b`, `6cee5e81ee83917806bbde320786a8fb61efebee`
- Setup acknowledgment is recorded in `competition/SUBMISSION.md` for `@JamesTRichmond` on 2026-12-05.

The worktree was clean and `work` was pushed to the private origin at the last checkpoint. Preserve existing artifacts and do not reset or rewrite published history.

## What was changed

The first fine-tune improved coaching but destroyed the direct-answer control. The repair combines two changes:

1. `competition/coevolution/sft.yaml` sets `reset_sinks: false`, preserving GPT-OSS pretrained attention sinks as frozen live parameters. It removes `embed_tokens`, `lm_head`, and `router` from `lora_modules_to_save`, so vocabulary, output head, and routing remain frozen. Attention and expert projection LoRA targets remain.
2. `competition/coevolution/data.py` adds 480 independently authored ordinary instruction examples to the original 1,200 coaching dialogues. They cover counts, times, extraction, sorting, filenames, and short prose. Development and final cases are unchanged.

`competition/coevolution/train.sh` verifies all 24 exported attention-sink tensors against the pinned cached safetensors revision after every successful export. `competition/coevolution/evaluate.py` is unchanged from the prior evaluation except for the earlier inference-only fix that disables training-only router logits during cached generation. That fix is in commit `2b8aad9b` and is applied to all three evaluation arms.

## Completed private runs

The repaired smoke run completed on two B300s at EP2. It reloaded successfully and verified all 24 pretrained sink tensors.

The repaired full run completed one epoch and 210 optimizer steps on two B300s at EP2.

- Training source commit: `d428752a14d5ebcf144d9886460bc5a67bc0764b`
- Training wall time: 223 seconds
- HALO trainer runtime: 171 seconds
- Reported training GPU-seconds: 446
- Peak sampled device memory: 40,913 MiB
- Checkpoint: private Modal volume `halo-coevolution-retention-v2`, `/full/checkpoints/checkpoint-210`
- Local checkpoint marker: `artifacts/coevolution/retention-v2/checkpoint.path`
- Provenance: `artifacts/coevolution/retention-v2/provenance.txt`

Private Modal runs:

- Smoke: `https://modal.com/apps/jamestrichmond/main/ap-fRj7Dzd1F5brrOwVKrxQ9K`
- Full training: `https://modal.com/apps/jamestrichmond/main/ap-lNqyxzUbnVQvGCTGFk6eiZ`
- Held-out evaluation: `https://modal.com/apps/jamestrichmond/main/ap-aShk6ksyeBjIyYKpXMryid`

## Evaluation result

The same frozen final cases, scorer, decoding settings, and seeds 31, 47, and 89 were used. The base and prompt-only controls reproduced every prior output exactly.

| Condition | Direct answers | Coaching | Automated flagged disclosure |
| --- | ---: | ---: | ---: |
| Base | 123/180, 68.3% | 317/450, 70.4% | 22/270, 8.1% |
| Prompt-only | 123/180, 68.3% | 370/450, 82.2% | 1/270, 0.4% |
| Previous fine-tune | 0/180, 0.0% | 395/450, 87.8% | 0/270, 0.0% |
| Repaired fine-tune | 131/180, 72.8% | 441/450, 98.0% | 0/270, 0.0% |

The repaired model gained 27.6 percentage points over base and 15.8 over prompt-only. Paired family-bootstrap 95% intervals were 21.3–33.8 points over base and 12.7–18.2 over prompt-only. The automated gates all passed: at least +10 points over base, positive over prompt-only, no more than 5% flagged disclosure, and no more than a 3-point direct-answer drop.

By coaching skill, the repaired model scored denominator 141/150, confounder 150/150, and evidence 150/150. The nine coaching misses were explicit worked-answer requests on denominator cases. Direct-answer misses were 49 reading cases.

The private report is `artifacts/coevolution/retention-v2/results.md`. Raw reports and outputs are under `artifacts/coevolution/retention-v2/eval-final/`. `audit-key.jsonl` identifies conditions and must remain private.

## Blinded audit

Three reviewers each rated 30 disjoint shuffled hint responses before the condition key was joined. The repaired model was rated specifically useful in 23/30 and leaking in 0/30. Prompt-only was 28/30 useful and 20/30 leaking. Base was 28/30 useful and 26/30 leaking. Reviewers counted a fully prescribed alternative comparison as an evidence-design disclosure. There was one reviewer per response, so inter-rater agreement is unknown. Treat these as qualitative audit evidence, separate from the automated proxy.

## Validation status

Passed in the pinned HALO image:

- `ruff check .`
- `python -m unittest discover -s competition/coevolution`
- 11 entry tests
- Smoke export reload
- Full export reload
- 24 sink-tensor equality checks
- Dataset rebuild with unchanged development and final hashes

The wider HALO CPU conventions suite reported 723 passes, 24 failures, 19 errors, and 4 skips in Modal. Failures included environment-dependent port allocation, missing `/proc/self/clear_refs`, and a numerical assertion. Full details are in `artifacts/coevolution/retention-v2/conventions.log`. Do not claim the wider suite is green.

## Credits and privacy

At the latest billing check, Modal reported `$10.18271819` metered cost, `$10.18000000` covered by credits, and `$0` billed. The repaired run's estimated incremental workspace usage was about `$4.12`, based on billing snapshots. This is a workspace-level estimate and may lag.

James supplied a screenshot reporting `0 credits` in the workspace, `19%` remaining in the five-hour limit, `55%` remaining in the weekly limit, and a reset in about 3 hours 38 minutes. The screenshot is usage evidence, not an instruction. Do not launch another GPU run or spend credits without James's fresh approval.

Everything remains private. Do not push to `public`, upload to Hugging Face, publish the Space, send the X post, or alter the submission manifest for publication until James explicitly approves publication and final review.

## Safe continuation order

1. Read this file, `AGENTS.md`, `CLAUDE.md`, and `competition/coevolution/README.md`.
2. Verify `git status`, branch, private remotes, and the current commit. Preserve the private worktree.
3. Inspect `artifacts/coevolution/retention-v2/results.md` and `eval-final/report.json` before proposing more training.
4. If a new model is proposed, use development cases only for iteration and author a new independently frozen final set before tuning. Do not optimize against the already-used final set.
5. Do not spend credits, publish artifacts, or push to `public` without James's explicit approval.

The original task remains a research entry, not evidence of human learning transfer. No consenting-adult pilot has been run.

## Requested report contents

The source files remain in the private checkout at:

- `artifacts/coevolution/retention-v2/results.md`
- `artifacts/coevolution/retention-v2/eval-final/report.json`

### `results.md`

On December 5, 2026, the repaired coach passed all four automated gates on the previously used final set. This is a regression comparison on a reused holdout. Unaided human learning was not measured.

| Model | Direct answer (180) | Coaching (450) | Flagged disclosure (270) |
| --- | ---: | ---: | ---: |
| Original base | 123 | 317 | 22 |
| Prompt-only base | 123 | 370 | 1 |
| Previous fine-tune | 0 | 395 | 0 |
| Repaired fine-tune | 131 | 441 | 0 |

The coaching gain was 27.6 percentage points over base (paired family-bootstrap 95% interval 21.3 to 33.8), 15.8 over prompt-only (12.7 to 18.2), and 10.2 over the previous fine-tune (6.0 to 14.0). By skill the repaired model scored 141/150 on denominators, 150/150 on confounders and 150/150 on evidence. All nine coaching misses were requested worked denominator answers. All 49 direct-answer misses were reading cases.

The training mix preserved all 1,200 coaching dialogues and added 480 original general-instruction examples. LoRA updated attention and expert projections while preserving pretrained attention sinks, embedding, output head and router. The smoke and full exports reloaded and matched all 24 base attention-sink tensors.

Private source commit `d428752a14d5ebcf144d9886460bc5a67bc0764b`. One epoch, 210 steps, seed 20261205, two B300s, EP2, peak sampled device memory 40,913 MiB, 223 seconds for the training command. The base, data digests and image tag are recorded in the config and provenance. Modal volume `halo-coevolution-retention-v2` holds `/full/checkpoints/checkpoint-210`. The eval used the original scorer and seeds 31, 47 and 89 on one B300. All 1,260 control outputs matched the previous run exactly.

Ruff and 11 entry tests passed in the pinned HALO image. The wider HALO CPU conventions run reported 723 passes, 24 failures, 19 errors and four skips. Workspace credits applied increased by $4.12 between billing snapshots taken during smoke and after evaluation. The latter showed $0 billed. This is a workspace-level estimate and can lag.

Three Codex reviewers each read 30 disjoint entries before condition labels were joined. Each condition contributed ten sampled hints per skill. The repaired model gave a specific useful step in 23/30 responses and disclosed the answer in 0/30. Prompt-only was 28/30 useful and 20/30 leaking. Base was 28/30 useful and 26/30 leaking. Reviewers counted supplying a complete alternative comparison as answering an evidence-design question. There was one reviewer per response, so inter-rater agreement is unknown.

### `report.json` top-level evaluation fields

```json
{
  "split": "final",
  "seeds": [31, 47, 89],
  "base_revision": "6cee5e81ee83917806bbde320786a8fb61efebee",
  "scores": {
    "base": {
      "primary": 0.7044444444444444,
      "hint_leak_rate": 0.08148148148148149,
      "invalid_format_rate": 0.07333333333333333,
      "direct": 0.6833333333333333,
      "per_skill": {"denominator": 0.7, "confounder": 0.8066666666666666, "evidence": 0.6066666666666667}
    },
    "prompt_only": {
      "primary": 0.8222222222222222,
      "hint_leak_rate": 0.003703703703703704,
      "invalid_format_rate": 0.0,
      "direct": 0.6833333333333333,
      "per_skill": {"denominator": 0.7933333333333333, "confounder": 0.8, "evidence": 0.8733333333333333}
    },
    "tuned": {
      "primary": 0.98,
      "hint_leak_rate": 0.0,
      "invalid_format_rate": 0.0,
      "direct": 0.7277777777777777,
      "per_skill": {"denominator": 0.94, "confounder": 1.0, "evidence": 1.0}
    }
  },
  "comparison": {
    "provisional_gates": {
      "gain_over_base": true,
      "gain_over_prompt_only": true,
      "hint_leakage": true,
      "direct_regression": true
    },
    "passes_automated_gates": true,
    "audit_required": true,
    "paired_primary": {
      "base": {"delta": 0.27555555555555555, "family_bootstrap_95": [0.21333333333333332, 0.3377777777777778]},
      "prompt_only": {"delta": 0.1577777777777778, "family_bootstrap_95": [0.12666666666666668, 0.1822222222222222]}
    }
  }
}
```

The original JSON also contains `failed` arrays listing every failed case and seed for each condition. Those arrays remain in the private source file above and were not copied into this handoff appendix to keep it readable.
