#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-0}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

NUM_GPUS=${NUM_GPUS:-8}
MAX_LENGTH=${MAX_LENGTH:-4096}
MAX_STEPS=${MAX_STEPS:-5}
NUM_STAGES=${NUM_STAGES:-8}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/qwen_7b_full_pp_zero1_8gpu_${MAX_LENGTH}_speed}
TRAIN_FILE=${TRAIN_FILE:-data/processed/qwen_sft_reasoning_train_full.jsonl}
SAVE_STEPS=${SAVE_STEPS:-0}
SAVE_FINAL=${SAVE_FINAL:-0}
RESUME_FROM=${RESUME_FROM:-}
RESUME_TAG=${RESUME_TAG:-}

EXTRA_ARGS=()
if [[ "${SAVE_STEPS}" != "0" ]]; then
  EXTRA_ARGS+=(--save-steps "${SAVE_STEPS}")
fi
if [[ "${SAVE_FINAL}" == "1" ]]; then
  EXTRA_ARGS+=(--save-final)
fi
if [[ -n "${RESUME_FROM}" ]]; then
  EXTRA_ARGS+=(--resume-from "${RESUME_FROM}")
fi
if [[ -n "${RESUME_TAG}" ]]; then
  EXTRA_ARGS+=(--resume-tag "${RESUME_TAG}")
fi

python -m torch.distributed.run --nproc_per_node ${NUM_GPUS} training/pp_qwen2_full_zero1.py \
  --model checkpoints/Qwen2.5-Coder-7B \
  --train-file ${TRAIN_FILE} \
  --output-dir ${OUTPUT_DIR} \
  --deepspeed-config training/configs/deepspeed_pp_zero1_bf16.json \
  --max-length ${MAX_LENGTH} \
  --overlength-strategy drop \
  --max-steps ${MAX_STEPS} \
  --learning-rate 5e-6 \
  --num-stages ${NUM_STAGES} \
  --bf16 \
  "${EXTRA_ARGS[@]}"
