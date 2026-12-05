# Submission

- Title: CoEvolution Reasoning Coach
- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Final public-fork branch planned: `work`

## What changed

A supervised LoRA recipe, deterministic case generator, and held-out scoring command for a coach that helps learners compare rates, identify confounders, and choose evidence. The CLI demo presents a fresh problem to solve unaided after coaching.

## Results

GPU training, checkpoint reload, and paired model evaluation are pending.

## How to reproduce

```bash
python competition/coevolution/evaluate.py --mode single --out artifacts/coevolution/eval
```

Pass `--model` for the exported checkpoint. See [the runbook](coevolution/README.md) for training and paired evaluation.

## What it builds on

[OpenAI GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b) and [Halo’s GPT-OSS recipe](https://whitecircle.com/halo/docs/cookbooks/halo-gpt-oss-cookbook).

## Limits

English structured coaching cases. Automated answer-leak screening has limited paraphrase coverage.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JamesTRichmond, 2026-12-05
