#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

mode=${1:-}
gpus=${2:-2}
if [[ "$mode" != smoke && "$mode" != full ]] || [[ "$gpus" != 2 && "$gpus" != 8 ]]; then
    printf 'Usage: bash competition/coevolution/train.sh smoke|full [2|8]\n' >&2
    exit 2
fi
if [[ ${COEV_HALO_IMAGE:-} != public.ecr.aws/whitecircle/halo:blackwell-1.3.0 ]]; then
    printf 'Set COEV_HALO_IMAGE to the pinned HALO image tag used to start this container.\n' >&2
    exit 2
fi
if [[ "$mode" == full && ! -f artifacts/coevolution/smoke/reload-ok ]]; then
    printf 'Complete the smoke run and checkpoint reload first.\n' >&2
    exit 2
fi
if [[ "$mode" == full && "$(cat artifacts/coevolution/smoke/reload-ok)" != "$gpus" ]]; then
    printf 'Complete the smoke run on the same GPU count first.\n' >&2
    exit 2
fi
gpu_info=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits)
if [[ "$(printf '%s\n' "$gpu_info" | wc -l | tr -d ' ')" != "$gpus" ]] || grep -qv B300 <<< "$gpu_info"; then
    printf 'Expected %s visible B300 GPUs. Detected:\n%s\n' "$gpus" "$gpu_info" >&2
    exit 2
fi
run_dir="artifacts/coevolution/$mode"
if [[ -f "$run_dir/reload-ok" ]]; then
    printf 'A verified run already exists at %s.\n' "$run_dir" >&2
    exit 2
fi
if [[ -e "$run_dir" ]]; then
    preserved=$(mktemp -d "artifacts/coevolution/failed-$mode.XXXXXX")
    mv "$run_dir" "$preserved/"
    printf 'Preserved previous partial run at %s/%s.\n' "$preserved" "$mode"
fi
mkdir -p "$run_dir"
python competition/coevolution/data.py artifacts/coevolution/data
python - <<'PY'
from datasets import DatasetDict, load_dataset
root = "artifacts/coevolution/data"
data = load_dataset("json", data_files={"train": root + "/train.jsonl", "validation": root + "/validation.jsonl"})
DatasetDict({"train": data["train"], "test": data["validation"]}).save_to_disk("artifacts/coevolution/halo_dataset")
PY

{
    printf 'image=%s\ngpus=%s\n' "$COEV_HALO_IMAGE" "$gpus"
    printf 'source_commit=%s\n' "${COEV_GIT_REVISION:-$(git rev-parse HEAD)}"
    printf '%s\n' "$gpu_info"
    cat artifacts/coevolution/data/manifest.json
} > "$run_dir/provenance.txt"

nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,nounits -l 2 > "$run_dir/gpu-memory.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
extra=()
if [[ "$mode" == smoke ]]; then
    extra+=(--max_steps=10)
fi
start=$SECONDS
halo launch sft competition/coevolution/sft.yaml -n "$gpus" \
    --expert_parallel_size="$gpus" --output_dir="$run_dir/checkpoints" "${extra[@]}" 2>&1 | tee "$run_dir/train.log"
elapsed=$((SECONDS - start))
printf 'training_wall_seconds=%s\ntraining_gpu_seconds=%s\n' "$elapsed" "$((elapsed * gpus))" >> "$run_dir/provenance.txt"

checkpoint=$(find "$run_dir/checkpoints" -maxdepth 1 -type d -name 'checkpoint-*' -print)
if [[ -z "$checkpoint" || "$checkpoint" == *$'\n'* ]]; then
    printf 'Expected exactly one exported checkpoint.\n' >&2
    exit 1
fi
python - "$checkpoint" <<'PY'
import sys
sys.path.insert(0, "competition/coevolution")
from data import COACH, cases, message, user_turn
from evaluate import BASE, decode
from huggingface_hub import hf_hub_download
from pathlib import Path
import json
from safetensors import safe_open
import torch
import yaml

def sinks(directory):
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    result = {}
    for name, shard in index.items():
        if name.endswith(".sinks"):
            with safe_open(directory / shard, framework="pt") as weights:
                result[name] = weights.get_tensor(name)
    return result

revision = yaml.safe_load(Path("competition/coevolution/sft.yaml").read_text())["model_revision"]
index_path = hf_hub_download(BASE, "model.safetensors.index.json", revision=revision, local_files_only=True)
expected = sinks(Path(index_path).parent)
actual = sinks(Path(sys.argv[1]))
if not expected or actual.keys() != expected.keys() or any(
    not torch.equal(expected[key].to(actual[key].dtype), actual[key]) for key in expected
):
    raise RuntimeError("Export did not preserve the pretrained attention sinks")
print(f"Verified {len(actual)} pretrained attention sink tensors")

generate = decode(sys.argv[1], None, 1)
chat = [message("system", COACH), message("user", user_turn(cases("dev")[0]))]
if not next(generate([chat], 31)):
    raise RuntimeError("Exported checkpoint produced no visible final response")
PY
printf '%s\n' "$checkpoint" > "$run_dir/checkpoint.path"
printf '%s\n' "$gpus" > "$run_dir/reload-ok"
