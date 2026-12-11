#!/usr/bin/env bash
set -euo pipefail
umask 077
b=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
s="$b/reference_selector"
run=$(mktemp -d "/tmp/boomez-final.XXXXXX")
printf 'Results directory: %s\n' "$run/results"

python3 "$s/select_references.py" select \
  --library "$s/apple-reference-library.json" \
  --lock "$s/apple-reference-library.lock.json" \
  --cases "$b/boomez-final-evaluation.jsonl" --out-dir "$run/selection"

python3 - "$b" "$run/selection/reference-set.json" <<'PINS'
import hashlib
from pathlib import Path
import sys

folder, reference = map(Path, sys.argv[1:])
pins = {
    folder / "boomez-final-evaluation.jsonl": "8e1ec7b2a4296328fe6001da5dca31712e12ec69ae59fdaf6db2803ff06932e2",
    folder / "boomez-final-rubric.json": "3e40b834d48aba08a328782bd97098e32d90d211f440d7e4c740d0a39a03d3bf",
    reference: "48789cb817205734943668cd5e932ec177627e40f1f8b7aa0afe7b46cf677ee3",
}
for path, expected in pins.items():
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch: {path.name}")
PINS

export HF_HOME="$run/hf-home" HF_HUB_OFFLINE=0
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
bash "$b/final_halo/final-rerun.sh" \
  --cases "$b/boomez-final-evaluation.jsonl" \
  --rubric "$b/boomez-final-rubric.json" \
  --rubric-lock "$b/boomez-final-rubric.lock.json" \
  --adapter-repo jamestrichmond/boomez-gemma-4-e2b \
  --adapter-revision 44302789a0116c476d48ed6c8fdbbdbcc594d3ce \
  --reference-set "$run/selection/reference-set.json" \
  --reference-set-sha256 48789cb817205734943668cd5e932ec177627e40f1f8b7aa0afe7b46cf677ee3 \
  --cache-dir "$run/cache" --out-dir "$run/results" --seeds 17 43 101 --device cuda

cat "$run/results/VERIFICATION.json" "$run/results/SUMMARY.md"
