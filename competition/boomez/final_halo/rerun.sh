#!/bin/sh
# Run with the active Python stack in the existing Halo 1.3.1 allocation.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
exec "${PYTHON:-python3}" "$root/boomez_eval.py" run "$@"
