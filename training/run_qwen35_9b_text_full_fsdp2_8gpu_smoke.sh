#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-0}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

NUM_GPUS=${NUM_GPUS:-8}
MODEL=${MODEL:-checkpoints/Qwen3.5-9B-Base}
TRAIN_FILE=${TRAIN_FILE:-data/processed/qwen_sft_reasoning_train_full.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/qwen35_9b_text_full_fsdp2_${MAX_LENGTH:-512}_smoke}
MAX_LENGTH=${MAX_LENGTH:-512}
MAX_STEPS=${MAX_STEPS:-1}
LEARNING_RATE=${LEARNING_RATE:-1e-6}
FSDP_CONFIG=${FSDP_CONFIG:-training/configs/fsdp2_qwen35_text.json}
OVERLENGTH_STRATEGY=${OVERLENGTH_STRATEGY:-drop}
REPORT_TO=${REPORT_TO:-none}
MONITOR_GPU=${MONITOR_GPU:-1}
MONITOR_INTERVAL=${MONITOR_INTERVAL:-10}
MONITOR_LOG=${MONITOR_LOG:-logs/$(basename "${OUTPUT_DIR}")_gpu.csv}
MONITOR_PID=""

cleanup_monitor() {
  if [[ -n "${MONITOR_PID}" ]]; then
    kill "${MONITOR_PID}" 2>/dev/null || true
    wait "${MONITOR_PID}" 2>/dev/null || true
  fi
}

if [[ "${MONITOR_GPU}" == "1" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    mkdir -p "$(dirname "${MONITOR_LOG}")"
    nvidia-smi \
      --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
      --format=csv \
      -l "${MONITOR_INTERVAL}" \
      > "${MONITOR_LOG}" &
    MONITOR_PID=$!
    trap cleanup_monitor EXIT
    echo "GPU monitor: log=${MONITOR_LOG} interval=${MONITOR_INTERVAL}s pid=${MONITOR_PID}"
  else
    echo "GPU monitor requested but nvidia-smi was not found; continuing without GPU monitor" >&2
  fi
fi

conda run -n slm-coder-qwen35 python -m torch.distributed.run \
  --nproc_per_node "${NUM_GPUS}" \
  training/sft_full.py \
  --model "${MODEL}" \
  --train-file "${TRAIN_FILE}" \
  --output-dir "${OUTPUT_DIR}" \
  --max-length "${MAX_LENGTH}" \
  --overlength-strategy "${OVERLENGTH_STRATEGY}" \
  --epochs 1 \
  --max-steps "${MAX_STEPS}" \
  --learning-rate "${LEARNING_RATE}" \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 1 \
  --logging-steps 1 \
  --bf16 \
  --fsdp "full_shard auto_wrap" \
  --fsdp-config "${FSDP_CONFIG}" \
  --report-to "${REPORT_TO}" \
  --no-eval \
  --no-save \
  --no-final-save
