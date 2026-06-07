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
LOSS_IMPL=${LOSS_IMPL:-hf}
LOSS_CHUNK_TOKENS=${LOSS_CHUNK_TOKENS:-128}
LOSS_CHECKPOINT_CHUNKS=${LOSS_CHECKPOINT_CHUNKS:-0}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
LONG_CONTEXT_MODE=${LONG_CONTEXT_MODE:-none}
CONTEXT_PARALLEL_SIZE=${CONTEXT_PARALLEL_SIZE:-1}
CONTEXT_PARALLEL_BACKEND=${CONTEXT_PARALLEL_BACKEND:-local_ulysses}
CONTEXT_PARALLEL_DEBUG=${CONTEXT_PARALLEL_DEBUG:-0}
CONTEXT_PARALLEL_VALIDATE_NUMERICS=${CONTEXT_PARALLEL_VALIDATE_NUMERICS:-0}
LINEAR_ATTENTION_STREAM_SEGMENT_TOKENS=${LINEAR_ATTENTION_STREAM_SEGMENT_TOKENS:-8192}
LINEAR_ATTENTION_STREAM_DEBUG=${LINEAR_ATTENTION_STREAM_DEBUG:-0}
INSPECT_MODEL=${INSPECT_MODEL:-0}
PRINT_LAYER_TYPES=${PRINT_LAYER_TYPES:-0}
PRINT_KERNEL_ENV=${PRINT_KERNEL_ENV:-0}
PROFILE_MEMORY=${PROFILE_MEMORY:-0}
MONITOR_GPU=${MONITOR_GPU:-1}
MONITOR_INTERVAL=${MONITOR_INTERVAL:-10}
MONITOR_LOG=${MONITOR_LOG:-logs/$(basename "${OUTPUT_DIR}")_gpu.csv}
EXTRA_ARGS=()
if [[ "${LOSS_CHECKPOINT_CHUNKS}" == "1" ]]; then
  EXTRA_ARGS+=(--loss-checkpoint-chunks)
fi
if [[ "${CONTEXT_PARALLEL_DEBUG}" == "1" ]]; then
  EXTRA_ARGS+=(--context-parallel-debug)
fi
if [[ "${CONTEXT_PARALLEL_VALIDATE_NUMERICS}" == "1" ]]; then
  EXTRA_ARGS+=(--context-parallel-validate-numerics)
fi
if [[ "${LINEAR_ATTENTION_STREAM_DEBUG}" == "1" ]]; then
  EXTRA_ARGS+=(--linear-attention-stream-debug)
fi
if [[ "${INSPECT_MODEL}" == "1" ]]; then
  EXTRA_ARGS+=(--inspect-model)
fi
if [[ "${PRINT_LAYER_TYPES}" == "1" ]]; then
  EXTRA_ARGS+=(--print-layer-types)
fi
if [[ "${PRINT_KERNEL_ENV}" == "1" ]]; then
  EXTRA_ARGS+=(--print-kernel-env)
fi
if [[ "${PROFILE_MEMORY}" == "1" ]]; then
  EXTRA_ARGS+=(--profile-memory)
fi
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
  --loss-impl "${LOSS_IMPL}" \
  --loss-chunk-tokens "${LOSS_CHUNK_TOKENS}" \
  --attn-implementation "${ATTN_IMPLEMENTATION}" \
  --long-context-mode "${LONG_CONTEXT_MODE}" \
  --context-parallel-size "${CONTEXT_PARALLEL_SIZE}" \
  --context-parallel-backend "${CONTEXT_PARALLEL_BACKEND}" \
  --linear-attention-stream-segment-tokens "${LINEAR_ATTENTION_STREAM_SEGMENT_TOKENS}" \
  "${EXTRA_ARGS[@]}" \
  --no-eval \
  --no-save \
  --no-final-save
