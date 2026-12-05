# CoEvolution Reasoning Coach

White Circle HALO Competition, `ft-gpt-oss`. Team lead @JamesTRichmond.

The coach uses a learner's attempt to give one useful next move. The text-only entry covers denominators, confounders, and evidence that could change a conclusion. The demo switches to a new problem for unaided practice.

## Reproduce

From the private checkout root before GPU work:

```bash
python competition/coevolution/data.py /tmp/coevolution-corpus
python -m unittest discover -s competition/coevolution -v
```

Use the pinned `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image on a credited B300 node with NVLink. Mount the checkout as a writable persistent directory. Confirm the node and credit coverage before launching the job.

```bash
export COEV_HALO_IMAGE=public.ecr.aws/whitecircle/halo:blackwell-1.3.0
bash competition/coevolution/train.sh smoke 2
bash competition/coevolution/train.sh full 2
python competition/coevolution/evaluate.py \
  --model "$(cat artifacts/coevolution/full/checkpoint.path)" \
  --out artifacts/coevolution/eval
python competition/coevolution/demo.py \
  --model "$(cat artifacts/coevolution/full/checkpoint.path)"
```

If the two-GPU smoke run fails for a layout or capacity reason, diagnose it from the logs. Preserve the previous output and repeat smoke on eight credited B300s before running full on eight. `train.sh` records training wall time and GPU seconds, the sampled device memory trace, the data hashes, and the checkpoint reload. Capture the resolved container digest from the provider alongside this log.

Use `--split dev` for iteration and save `final` for a frozen checkpoint. For a single model, add `--mode single` and omit `--model` for the base or pass `--model` for a tuned local or public checkpoint. When downloading tuned weights from Hugging Face, pass their commit with `--revision`. The default comparison uses the untouched base with a neutral system message, the untouched base with the coaching prompt, and the trained model with the same coaching prompt. All three use the same Harmony formatter, cases, and sampled decoding settings.

### Modal option

Once its credits are confirmed, the private Modal runner requests two B300s for smoke and full training and one B300 for evaluation. It persists logs, checkpoints, and data on the `halo-coevolution-retention-v2` volume. It packages the checked-in entry files and runs HALO 1.3.0 from the pinned image.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/coevolution/modal_runner.py --stage smoke
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/coevolution/modal_runner.py --stage full
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/coevolution/modal_runner.py --stage eval --split final
```

The smoke, full, and evaluation job timeouts are 30, 60, and 120 minutes respectively. Confirm the workspace can cover each stage before launching it.

### Checkpoint push and Hub evaluation

`push_checkpoint.py` uploads `checkpoint-210` from the retention volume to the private model repository, verifies every file by SHA-256 after downloading it back, and with `--stage eval` reloads it from the Hub and runs the single-arm evaluation against it. It needs a Modal secret named `hf-token` holding `HF_TOKEN` with write access to the model repository.

```bash
modal secret create hf-token HF_TOKEN=<write-scoped Hugging Face token>
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/coevolution/push_checkpoint.py --stage eval --split final
```

The push stage needs no GPU; the eval stage requests one B300. Outputs land on the retention volume at `artifacts/coevolution/eval-hub-<split>/`.

## Dataset and scoring

Original deterministic dialogue and case generation. Training mixes 1,200 coaching dialogues from 30 scenario families with 480 ordinary requests covering counts, times, extraction, sorting, filenames, and prose. The adapter trains with the pretrained attention sinks, vocabulary weights, and router frozen. The reload check compares every exported sink tensor with the pinned base. Development and final each have 150 cases from distinct sets of 15 families. Numeric variations within a family are correlated, so paired intervals resample families. Final case families were authored separately from training and development families. Some scenario and question structures are intentionally shared across all splits. The generator checks family overlap and scene overlap after stripping numbers and punctuation. The model sees candidate next moves. This evaluates selecting and delivering guidance on structured cases. Fitness for open-ended coaching remains unmeasured.

The automated proxy checks a valid next move, screens the visible response for case-specific answer phrases, and checks worked answers where requested. The direct-answer suite is a separate fixed set of 60 arithmetic, reading, and instruction-following cases. Use the frozen report to check +10 pp versus base, a positive gain versus prompt-only, at most 5% flagged premature disclosure, and a direct-answer drop no larger than 3 pp. The automatic leak screen has limited paraphrase coverage.

Review the shuffled `blinded-audit.jsonl` without opening `audit-key.jsonl`. Mark whether the hint identifies a specific useful step and whether it effectively answers the problem. Score each response from the learner's view, including paraphrases and contradictory guidance. Record disagreements and audited counts by condition before reporting results. If helpfulness or leakage findings contradict the automated result, hold the candidate and report the discrepancy. Treat automated scores as coaching behavior.

For an exploratory pilot, give consenting adults two matched blocks in counterbalanced order, one with the tuned coach and one with the prompt-only baseline. Use different but comparable scenario families across blocks, turn coaching off for each fresh follow-up, and score anonymized answers blind to condition. Record participant count, assignment, and paired differences. The CLI demo provides the practice flow. It records no learner data.

## Competition artifacts

- Dataset card and model card drafts accompany this runbook. Put the full training and development data on Hugging Face, with the final evaluation in distinct files excluded from training. Attach the pinned data and model revisions to the submission.
- Start from the [Space and X drafts](RELEASE_DRAFT.md) and the [competition brief](../SUBMISSION.md). Include actual before/after measurements, audit results, limitations, the team lead, and a Platforms used section.
- When ready, request James's publication approval for the public fork, Hugging Face artifacts, Space, X post, and final review flag. Keep the final work branch visible to the competition App ahead of the Dec 10, 5:59 p.m. ET cutoff.

Sources informing the design include the [Halo GPT-OSS cookbook](https://whitecircle.com/halo/docs/cookbooks/halo-gpt-oss-cookbook), [GPT-OSS 20B model card](https://huggingface.co/openai/gpt-oss-20b), [post-training research index](https://github.com/JamesTRichmond/awesome-post-training-RL), and [Bastani et al. on measuring unaided performance](https://pmc.ncbi.nlm.nih.gov/articles/PMC12232635/).
