---
base_model: openai/gpt-oss-20b
base_model_revision: 6cee5e81ee83917806bbde320786a8fb61efebee
language: en
license: apache-2.0
tags:
- halo-competition
- gpt-oss
- reasoning
- education
---

# CoEvolution Reasoning Coach

![CoEvolution Reasoning Coach](assets/model-card-banner.jpg)

A supervised LoRA fine-tune of GPT-OSS 20B for the White Circle Halo Competition (`ft-gpt-oss` track). Given a case, a learner attempt, and candidate next moves, the coach selects a move and gives concise feedback: identify the missing reasoning step, offer one targeted hint, and hand the learner a fresh problem for unaided practice. A worked answer is given only after an explicit request. The intended scope is everyday evidence evaluation in English across three skills: misleading denominators, plausible confounders, and evidence that would change a conclusion.

## Training

- Recipe: HALO supervised LoRA (`competition/coevolution/sft.yaml`), HALO image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
- Base: `openai/gpt-oss-20b`, revision `6cee5e81ee83917806bbde320786a8fb61efebee`
- Data: 1,200 original coaching dialogues plus 480 independently authored ordinary requests (counts, times, extraction, sorting, filenames, prose); dataset at `jamestrichmond/coevolution-reasoning-coach` (dataset)
- One epoch, 210 optimizer steps, seed 20261205, two B300 GPUs at EP2
- Training wall time 223 s; peak sampled device memory 40,913 MiB
- LoRA updates attention and expert projections; pretrained attention sinks, embedding, output head, and router stay frozen. All 24 exported attention-sink tensors verified equal to the pinned base after export and reload.

## Evaluation

Held-out final set of 150 cases across three skills, three inference seeds (31, 47, 89), sampled decoding (temperature 0.3, top_p 0.95, max_new_tokens 512), one B300. Same frozen cases, scorer, and settings across arms.

| Condition | Direct answers (180) | Coaching (450) | Flagged disclosure (270) |
| --- | ---: | ---: | ---: |
| Base | 123 (68.3%) | 317 (70.4%) | 22 (8.1%) |
| Prompt-only | 123 (68.3%) | 370 (82.2%) | 1 (0.4%) |
| Tuned coach | 131 (72.8%) | 441 (98.0%) | 0 (0.0%) |

Coaching gain over base 27.6 pp (paired family-bootstrap 95% interval 21.3-33.8) and over prompt-only 15.8 pp (12.7-18.2). By skill: denominators 141/150, confounders 150/150, evidence 150/150. A blinded audit (30 shuffled hints per condition, condition labels hidden) rated the tuned coach specifically useful in 23/30 with 0/30 disclosed answers, versus prompt-only 28/30 useful / 20/30 leaking and base 28/30 useful / 26/30 leaking. There was one reviewer per response, so inter-rater agreement is unknown.

This is a regression comparison on a reused holdout; the base and prompt-only controls reproduced every prior output exactly.

## Limitations

- English structured coaching cases; fitness for open-ended coaching is unmeasured.
- The automated answer-leak screen has limited paraphrase coverage; the blinded audit is qualitative and small.
- Unaided human learning was not measured; no consenting-adult pilot was run. This is a research entry, not evidence of human learning transfer.

Team lead: @JamesTRichmond. Trained with the White Circle HALO kit; see the competition writeup for full provenance.
