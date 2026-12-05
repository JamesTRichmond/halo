# Hugging Face Space writeup draft

## CoEvolution Reasoning Coach

An assistant can make a task easier in the moment. I wanted to test whether it could also help someone take the next reasoning step themselves. I chose three skills that show up in ordinary decisions. Compare rates using the right denominator, ask what might confound an apparent relationship, and identify the evidence that could change your mind.

The coach asks what you've tried and gives one concrete hint. Ask for a worked answer when you want one. The demo then gives you a fresh problem to work through on your own.

### Training and evaluation

The entry uses GPT-OSS 20B (`openai/gpt-oss-20b`, revision `6cee5e81ee83917806bbde320786a8fb61efebee`) and HALO supervised LoRA in the pinned image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The training examples are original synthetic dialogues: 1,200 coaching dialogues plus 480 ordinary requests that keep direct answering intact. One epoch, 210 steps, seed 20261205, two B300s at EP2, 223 seconds wall time, peak sampled device memory 40,913 MiB. LoRA updates attention and expert projections while the pretrained attention sinks, vocabulary, output head, and router stay frozen; all 24 exported attention-sink tensors verified equal to the pinned base after reload.

The final evaluation uses separate scenario families: 150 cases, three skills, three inference seeds (31, 47, 89), sampled decoding (temperature 0.3, top_p 0.95), on one B300. The tuned checkpoint is compared with the base and with the base using the same coaching prompt, plus a 180-case direct-answer control.

| Condition | Direct answers (180) | Coaching (450) | Flagged disclosure (270) |
| --- | ---: | ---: | ---: |
| Base | 123 (68.3%) | 317 (70.4%) | 22 (8.1%) |
| Prompt-only | 123 (68.3%) | 370 (82.2%) | 1 (0.4%) |
| Tuned coach | 131 (72.8%) | 441 (98.0%) | 0 (0.0%) |

Coaching gain over base: 27.6 percentage points (paired family-bootstrap 95% interval 21.3-33.8); over prompt-only: 15.8 points (12.7-18.2). By skill: denominators 141/150, confounders 150/150, evidence 150/150. A blinded audit of 30 shuffled hints per condition rated the tuned coach specifically useful in 23/30 with 0/30 disclosed answers, versus prompt-only 28/30 useful and 20/30 leaking, and base 28/30 useful and 26/30 leaking. One reviewer per response, so inter-rater agreement is unknown. This is a regression comparison on a reused holdout; the base and prompt-only controls reproduced every prior output exactly.

Links: model `https://huggingface.co/jamestrichmond/coevolution-reasoning-coach`, dataset `https://huggingface.co/datasets/jamestrichmond/coevolution-reasoning-coach`. The frozen final evaluation set is not distributed and was not used for tuning.

The automatic score measures behavior on structured cases. A separate learner study is needed to estimate how much the coaching improves unaided reasoning; no consenting-adult pilot was run, so human transfer is unmeasured.

Team lead: @JamesTRichmond

### Platforms used

- HALO image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with the `competition/coevolution/sft.yaml` supervised LoRA recipe.
- Modal (private runs): two B300s at EP2 for smoke and full training, one B300 for the three-arm evaluation; checkpoint and logs on the private volume `halo-coevolution-retention-v2`.
- Hugging Face: private model and dataset repositories listed above.
- Reproduce: `python competition/coevolution/data.py /tmp/coevolution-corpus`, then `bash competition/coevolution/train.sh full 2`, then `python competition/coevolution/evaluate.py --model "$(cat artifacts/coevolution/full/checkpoint.path)" --out artifacts/coevolution/eval`.

## X post draft (not sent)

I built a reasoning coach for White Circle's HALO competition. It helps you check a claim with one targeted hint, then gives you a fresh problem to try on your own. The GPT-OSS 20B recipe, dataset, and evaluation are in the writeup. [Space link]
