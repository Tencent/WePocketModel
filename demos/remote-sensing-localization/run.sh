#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

args=(
  --model "${WEPM_MODEL_DIR:-$HOME/.cache/wepm/WePocketModel1.0-2B-MLX}"
  --example assets/bridge.jpg
  --output "${WEPM_OUTPUT_DIR:-$HOME/wepm-localization-runs}"
  --port "${PORT:-8770}"
)
if [[ -n "${WEPM_LORA_DIR:-}" ]]; then
  args+=(--lora "$WEPM_LORA_DIR")
fi
exec "${PYTHON:-.venv/bin/python}" app.py "${args[@]}" "$@"
