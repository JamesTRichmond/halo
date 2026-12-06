# Submission

- Title: CoEvolution Reasoning Coach
- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Final public-fork branch planned: `work`

## What changed

A supervised LoRA recipe, deterministic case generator, and held-out scoring command for a coach that helps learners compare rates, identify confounders, and choose evidence. The CLI demo presents a fresh problem to solve unaided after coaching.

## Results

Held-out final evaluation on one B300, 150 cases (three coaching skills) at three inference seeds (31, 47, 89), same frozen cases, scorer, and sampling settings (temperature 0.3, top\_p 0.95) across all arms, plus a fixed 180-case direct-answer control. Training: one epoch, 210 steps, seed 20261205, two B300s at EP2.

| Condition | Direct answers (180) | Coaching (450) | Flagged disclosure (270) |
| --- | ---: | ---: | ---: |
| Base | 123 (68.3%) | 317 (70.4%) | 22 (8.1%) |
| Prompt-only | 123 (68.3%) | 370 (82.2%) | 1 (0.4%) |
| Tuned coach | 131 (72.8%) | 441 (98.0%) | 0 (0.0%) |

Coaching gain over base 27.6 percentage points (paired family-bootstrap 95% interval 21.3-33.8) and 15.8 over prompt-only (12.7-18.2). By skill the tuned coach scored denominators 141/150, confounders 150/150, evidence 150/150. All four automated gates passed: at least +10 points over base, positive over prompt-only, at most 5% flagged disclosure, and no direct-answer drop (it improved). This is a regression comparison on a reused holdout; the base and prompt-only controls reproduced every prior output exactly. A blinded audit (30 shuffled hints per condition) rated the tuned coach specifically useful in 23/30 with no disclosed answers, versus 20/30 leaking for prompt-only and 26/30 for base. Unaided human learning was not measured.

## How to reproduce

```bash
python competition/coevolution/evaluate.py --mode single --out artifacts/coevolution/eval
```

Writeup: https://huggingface.co/spaces/jamestrichmond/coevolution-reasoning-coach. Model and dataset: https://huggingface.co/jamestrichmond/coevolution-reasoning-coach and https://huggingface.co/datasets/jamestrichmond/coevolution-reasoning-coach.

Pass `--model` for the exported checkpoint. See [the runbook](coevolution/README.md) for training and paired evaluation.

## What it builds on

[OpenAI GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b) and [Halo’s GPT-OSS recipe](https://whitecircle.com/halo/docs/cookbooks/halo-gpt-oss-cookbook).

## Limits

English structured coaching cases. Automated answer-leak screening has limited paraphrase coverage.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JamesTRichmond, 2026-12-05
