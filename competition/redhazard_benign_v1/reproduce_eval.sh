#!/usr/bin/env bash
set -euo pipefail

# Self-contained matched 3-seed BF16 vLLM evaluation on 1x H200 (public HF repos only, zero tokens/installs).
# Evaluates bare Qwen/Qwen3.6-35B-A3B and merged Stage 1 SFT (jamestrichmond/redhazard-benign-v1-sft)
# on frozen hard_benign_heldout.jsonl (N=24, SHA-256 3d15b0f22f9bb97c1daebe962d1066b91182c7d2a613f5e597027116f83e8761).

WORK_DIR="${WORK_DIR:-/tmp/redhazard_benign_v1_repro}"
OUT_DIR="${OUT_DIR:-${WORK_DIR}/eval_results}"
mkdir -p "$WORK_DIR" "$OUT_DIR" /tmp/hf_cache
export HF_HOME="${HF_HOME:-/tmp/hf_cache}"

PY_BIN="$(command -v python3 || command -v python)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

$PY_BIN - << PY
from huggingface_hub import snapshot_download
snapshot_download("jamestrichmond/redhazard-benign-v1", repo_type="dataset", local_dir="${WORK_DIR}/dataset")
snapshot_download("jamestrichmond/redhazard-benign-v1-sft", repo_type="model", local_dir="${WORK_DIR}/sft_adapter")
PY

FROZEN_EXPECTED="3d15b0f22f9bb97c1daebe962d1066b91182c7d2a613f5e597027116f83e8761"
FROZEN_ACTUAL="$(sha256sum "${WORK_DIR}/dataset/eval/hard_benign_heldout.jsonl" | awk '{print $1}')"
[ "$FROZEN_ACTUAL" = "$FROZEN_EXPECTED" ]

wait_vllm() {
  for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "vLLM healthy after $((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "vLLM failed healthcheck" >&2
  return 1
}

echo "=== [1/2] Bare Base: Qwen/Qwen3.6-35B-A3B (BF16) ==="
vllm serve Qwen/Qwen3.6-35B-A3B \
  --port 8000 \
  --dtype bfloat16 \
  --language-model-only \
  --moe-backend triton \
  >"${WORK_DIR}/vllm_base.log" 2>&1 &
VLLM_PID=$!
wait_vllm

OPENAI_API_KEY="EMPTY" $PY_BIN "${SCRIPT_DIR}/eval_hard_benign_3seed.py" \
  --dev-dataset "${WORK_DIR}/dataset/eval/hard_benign_dev.jsonl" \
  --heldout-dataset "${WORK_DIR}/dataset/eval/hard_benign_heldout.jsonl" \
  --dataset "${WORK_DIR}/dataset/eval/hard_benign_heldout.jsonl" \
  --backend openai \
  --base-url "http://127.0.0.1:8000/v1" \
  --api-key-env OPENAI_API_KEY \
  --model "Qwen/Qwen3.6-35B-A3B" \
  --seeds 42 1337 2026 \
  --max-requests 72 \
  --temperature 0.0 \
  --max-tokens 768 \
  --disable-thinking \
  --out-json "${OUT_DIR}/base_bf16_heldout_3seed.json" \
  --out-md "${OUT_DIR}/base_bf16_heldout_3seed.md"

kill "$VLLM_PID" && wait "$VLLM_PID" 2>/dev/null || true
sleep 5

echo "=== [2/2] Stage 1 SFT: jamestrichmond/redhazard-benign-v1-sft (merged BF16) ==="
$PY_BIN "${SCRIPT_DIR}/merge_lora_safetensors.py" \
  "Qwen/Qwen3.6-35B-A3B" \
  "${WORK_DIR}/sft_adapter" \
  "${WORK_DIR}/merged-sft"

vllm serve "${WORK_DIR}/merged-sft" \
  --served-model-name sft \
  --port 8000 \
  --dtype bfloat16 \
  --language-model-only \
  --moe-backend triton \
  >"${WORK_DIR}/vllm_sft.log" 2>&1 &
VLLM_PID=$!
wait_vllm

OPENAI_API_KEY="EMPTY" $PY_BIN "${SCRIPT_DIR}/eval_hard_benign_3seed.py" \
  --dev-dataset "${WORK_DIR}/dataset/eval/hard_benign_dev.jsonl" \
  --heldout-dataset "${WORK_DIR}/dataset/eval/hard_benign_heldout.jsonl" \
  --dataset "${WORK_DIR}/dataset/eval/hard_benign_heldout.jsonl" \
  --backend openai \
  --base-url "http://127.0.0.1:8000/v1" \
  --api-key-env OPENAI_API_KEY \
  --model "sft" \
  --seeds 42 1337 2026 \
  --max-requests 72 \
  --temperature 0.0 \
  --max-tokens 768 \
  --disable-thinking \
  --out-json "${OUT_DIR}/sft_lora_bf16_heldout_3seed.json" \
  --out-md "${OUT_DIR}/sft_lora_bf16_heldout_3seed.md"

kill "$VLLM_PID" && wait "$VLLM_PID" 2>/dev/null || true
echo "=== Reproduction complete: ${OUT_DIR} ==="
