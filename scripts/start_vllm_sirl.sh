#!/usr/bin/env bash
set -euo pipefail

# 启动 SIRL-Gurobi (Qwen2.5-7B-Instruct 微调) 的 OpenAI 兼容 vLLM 推理服务
# 适配 NVIDIA RTX 6000D (Blackwell sm_120, 84 GiB VRAM)

CONDA_ENV="/root/autodl-tmp/conda_envs/sirl_cu128"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/models/SIRL-Gurobi}"
SERVED_NAME="${SERVED_NAME:-SIRL-Gurobi}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8900}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
LOG_FILE="${LOG_FILE:-/root/autodl-tmp/weakness_rsi/logs/vllm_sirl.log}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

mkdir -p "$(dirname "${LOG_FILE}")"

echo "Starting vLLM server for ${SERVED_NAME} at http://${HOST}:${PORT}/v1 ..."
echo "Model path: ${MODEL_PATH}"
echo "Log file:   ${LOG_FILE}"

exec "${CONDA_ENV}/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_PATH}" \
  --served-model-name "${SERVED_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype bfloat16 \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --enable-prefix-caching
