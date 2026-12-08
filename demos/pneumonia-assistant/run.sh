#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
args=(
  --model "${WEPM_MODEL_DIR:-$HOME/.cache/wepm/WePocketModel1.0-2B-MLX}"
  --output "${WEPM_OUTPUT_DIR:-$HOME/wepm-pneumonia-runs}"
  --port "${PORT:-8774}"
)
if [[ -n "${WEPM_LORA_DIR:-}" ]]; then
  args+=(--lora "$WEPM_LORA_DIR")
fi
exec "${PYTHON:-.venv/bin/python}" app.py "${args[@]}" "$@"
