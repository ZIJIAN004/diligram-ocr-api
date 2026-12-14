#!/usr/bin/env bash
set -euo pipefail

# Diligram OCR 底层 vLLM 统一启动脚本
# 用法：
#   bash inference/start_vllm.sh <role> <tier> <gpu_id> <port>
# 示例：
#   bash inference/start_vllm.sh id_card standard 0 8001
#   bash inference/start_vllm.sh id_card fast     0 8011   # 启用 GDN 静态图补丁 + DSpark 草稿模型
#   bash inference/start_vllm.sh ja_doc  standard 1 8002
#   bash inference/start_vllm.sh ja_doc  fast     1 8012

ROLE="${1:-id_card}"
TIER="${2:-standard}"
GPU_ID="${3:-0}"
PORT="${4:-8001}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi

PYTHON_BIN="${VLLM_PYTHON:-python3}"
GPU_UTIL="${GPU_UTIL:-0.64}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-2048}"
NUM_SPEC_TOKENS="${DSPARK_NUM_SPEC_TOKENS:-15}"

if [[ "$ROLE" == "id_card" ]]; then
  MODEL_PATH="${ID_CARD_MODEL_PATH:?请在 .env 中配置 ID_CARD_MODEL_PATH（本地权重路径）}"
  SERVED_NAME="${ID_CARD_SERVED_MODEL:-diligram-ocr-id-card-v1}"
  DRAFT_PATH="${ID_CARD_DRAFT_MODEL_PATH:-}"
elif [[ "$ROLE" == "ja_doc" ]]; then
  MODEL_PATH="${JA_DOC_MODEL_PATH:?请在 .env 中配置 JA_DOC_MODEL_PATH（本地权重路径）}"
  SERVED_NAME="${JA_DOC_SERVED_MODEL:-diligram-ocr-ja-doc-v1}"
  DRAFT_PATH="${JA_DOC_DRAFT_MODEL_PATH:-}"
else
  echo "Unknown role: $ROLE (expected: id_card | ja_doc)" >&2
  exit 1
fi

EXTRA_ARGS=()
if [[ "$TIER" == "fast" ]]; then
  export VLLM_GDN_STATIC_CAPTURE=1
  export PYTHONPATH="$REPO_ROOT/inference/bootstrap:$REPO_ROOT:${PYTHONPATH:-}"
  if [[ -n "$DRAFT_PATH" ]]; then
    EXTRA_ARGS+=(--speculative-config "{\"method\":\"dspark\",\"model\":\"$DRAFT_PATH\",\"num_speculative_tokens\":$NUM_SPEC_TOKENS}")
  else
    echo "[start_vllm] tier=fast: 已启用 GDN 静态图补丁（未配置 DRAFT_MODEL_PATH，暂不挂载草稿模型）" >&2
  fi
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
exec "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
  --trust-remote-code \
  "${EXTRA_ARGS[@]}"
