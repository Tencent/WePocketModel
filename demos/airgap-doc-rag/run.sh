#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
  PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
elif [[ -x "${REPO_ROOT}/.venv-mlx/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/.venv-mlx/bin/python"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
else
  PYTHON_BIN="python3"
fi

if [[ -z "${WEPM_MODEL:-}" ]]; then
  if [[ -d "${REPO_ROOT}/checkpoints/WePocketModel1.0-2B-MLX" ]]; then
    WEPM_MODEL="${REPO_ROOT}/checkpoints/WePocketModel1.0-2B-MLX"
  elif [[ -d "${REPO_ROOT}/checkpoints/WePocketModel1.0-2B" ]]; then
    WEPM_MODEL="${REPO_ROOT}/checkpoints/WePocketModel1.0-2B"
  else
    WEPM_MODEL="tencent/WePocketModel1.0-2B"
  fi
fi

PORT="${PORT:-7860}"
EXTRA_ARGS=()
if [[ -d "${WEPM_MODEL}" ]]; then
  EXTRA_ARGS+=(--local-files-only)
fi

cd "${REPO_ROOT}"
exec "${PYTHON_BIN}" demos/airgap-doc-rag/app.py serve \
  --model "${WEPM_MODEL}" \
  --port "${PORT}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
