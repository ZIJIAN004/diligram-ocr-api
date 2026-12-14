#!/usr/bin/env bash
set -euo pipefail

# 启动 Diligram OCR 统一 API 服务（FastAPI）
# 用法：
#   cp .env.example .env && vim .env
#   bash scripts/start_api.sh
# 无 GPU 联调前端时：
#   DILIGRAM_MOCK_MODE=1 bash scripts/start_api.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

HOST="${DILIGRAM_HOST:-0.0.0.0}"
PORT="${DILIGRAM_PORT:-8080}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

exec "$PYTHON_BIN" -m uvicorn app:app --host "$HOST" --port "$PORT"
