#!/usr/bin/env bash
# PhotoFinder 本地启动脚本
cd "$(dirname "$0")"
exec .venv/bin/uvicorn app:app --host 127.0.0.1 --port 8787 "$@"
