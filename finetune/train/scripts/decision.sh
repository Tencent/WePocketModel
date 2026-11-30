#!/usr/bin/env bash
set -euo pipefail

WEPM_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="$WEPM_REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" \
  -m finetune.train --task decision "$@"
