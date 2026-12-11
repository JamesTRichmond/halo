# BoomEZ training data

ChatGPT authored the corpus from public Apple Support documentation. The
author used the held-out topic list in [eval-freeze.md](eval-freeze.md) to
exclude topic and version overlaps, kept train and development topics
disjoint, and returned a source ledger with each row's topic, Apple URL
and applicable iOS version. Each JSONL row has a user and assistant
conversation in a messages array.

The training corpus has 120 examples: 33 plain-language explanations,
41 one-step navigation answers, 12 iOS-version questions, and 34 concise
direct answers. The development set contains 24 separate examples.
The author checked documented Settings paths and sources. Physical-device
testing was outside this review. The trajectory archive includes the
authoring prompt and reported verification.

The pinned public dataset revision fff3e6f7f8747258750711e9dd5bd9290442be68 contains the
exact training bytes. The later dataset revision changed the wording of
five examples after training. Use the original revision for replay.

## Prepare the training input

From the root of the checkout, run this block in Bash:

    (
      set -euo pipefail
      target=competition/boomez/train-full.jsonl
      scratch=$(mktemp -d)
      trap 'rm -rf -- "$scratch"' EXIT
      curl -q -fsSL https://huggingface.co/datasets/jamestrichmond/boomez-iphone-settings/resolve/fff3e6f7f8747258750711e9dd5bd9290442be68/train.jsonl -o "$scratch/train.jsonl"
      printf '%s  %s\n' 70036a449b3ad7f45fd585d852e519aeac84e8174fdaa579b2be0d3d5eb968f1 "$scratch/train.jsonl" | shasum -a 256 -c -
      if [ -e "$target" ]; then
        cmp -s "$scratch/train.jsonl" "$target" || {
          printf 'Existing training input differs: %s\n' "$target" >&2
          exit 1
        }
      else
        cp "$scratch/train.jsonl" "$target"
      fi
    )

The recipe and Modal training runner are retained from the recorded
training commit 3d6bd06b. Keep the downloaded corpus outside the
submission commit. The manifest links to its public Hub revision.
