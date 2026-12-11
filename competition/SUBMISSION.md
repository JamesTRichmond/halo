# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, firecrawl
- Team lead: @JamesTRichmond
- Branch of the public fork that holds the final code: boomez

## What changed and why

An iPhone settings assistant trained with Halo LoRA to explain technical terms, give one next Settings action, and ask for the iOS version when it changes the answer.

## Result

The strict pass rate on the 24 main cases was **15.277778%** for base Gemma with the task prompt and **15.277778%** for the tuned adapter with the same prompt. Each arm produced 72 main responses. Direct-answer controls are reported separately.

| Group | Base, neutral prompt | Base, task prompt | Tuned, task prompt |
| --- | ---: | ---: | ---: |
| Main cases pooled | 4.166667% | 15.277778% | 15.277778% |
| Tech Translator | 0% | 0% | 0% |
| Settings Coach | 8.333333% | 30.555556% | 30.555556% |
| Direct-answer control | 5.555556% | 0% | 27.777778% |

## How to reproduce

```bash
bash competition/boomez/run-final.sh
```

One H200. The recorded cold run took 42.00 minutes.

## What it builds on

- https://github.com/whitecircle/halo
- https://huggingface.co/google/gemma-4-E2B-it
- https://support.apple.com/guide/iphone/welcome/ios

## Limits

Text-only iPhone tasks. No physical-device testing. The phrase-based scorer can miss valid paraphrases. The locked reference selector supplied zero cards on the 36 frozen cases. The trajectory archive contains chat exports and terminal logs; native Codex rollouts were unavailable.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JamesTRichmond, 2026-12-05
