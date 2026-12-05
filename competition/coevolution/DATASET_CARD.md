---
language: en
license: apache-2.0
tags:
- halo-competition
- reasoning
- education
---

# CoEvolution Reasoning Coach Dataset

Original synthetic teaching scenarios for the White Circle Halo Competition. The examples cover denominator errors, confounding, and evaluating evidence. The source generator and per-file hash manifest make the data reproducible.

| File | Rows | Use |
| --- | ---: | --- |
| train.jsonl | 1,680 | 1,200 coaching dialogues plus 480 ordinary requests |
| validation.jsonl | 150 | Development dialogues |
| dev_cases.jsonl | 150 | Development cases and answer keys |
| final_cases.jsonl | 150 | Frozen evaluation cases and answer keys |

Training and evaluation use disjoint scenario families and share some general question structures. The cases involve invented settings and do not contain participant data. Only the training dialogue file should be supplied as training input.
