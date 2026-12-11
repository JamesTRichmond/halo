#!/bin/sh
# Run on the Halo image's active Python stack.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_ENDPOINT=https://huggingface.co PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python3}" -u "$root/final_rerun.py" "$@"
