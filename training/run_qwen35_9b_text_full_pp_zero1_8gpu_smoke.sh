#!/bin/bash
# Qwen3.5 text-only full-model PP+ZeRO1 smoke test on 8 GPUs.
# Usage: bash training/run_qwen35_9b_text_full_pp_zero1_8gpu_smoke.sh
set -euo pipefail

export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

NUM_GPUS="${NUM_GPUS:-8}"
NUM_STAGES="${NUM_STAGES:-8}"
MAX_LENGTH="${MAX_LENGTH:-512}"
MAX_STEPS="${MAX_STEPS:-1}"
SAVE_STEPS="${SAVE_STEPS:-0}"
SAVE_FINAL="${SAVE_FINAL:-1}"
LEARNING_RATE="${LEARNING_RATE:-0.0}"
OPTIMIZER="${OPTIMIZER:-sgd}"
MODEL="${MODEL:-checkpoints/Qwen3.5-9B-Base}"
TRAIN_FILE="${TRAIN_FILE:-data/processed/qwen_sft_reasoning_train_full.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/qwen35_9b_text_pp_zero1_smoke}"
DS_CONFIG="${DS_CONFIG:-training/configs/deepspeed_pp_zero1_bf16.json}"
RESUME_FROM="${RESUME_FROM:-}"
RESUME_TAG="${RESUME_TAG:-}"
FREEZE_EMBED_LM_HEAD="${FREEZE_EMBED_LM_HEAD:-0}"
DISABLE_GRADIENT_CLIPPING="${DISABLE_GRADIENT_CLIPPING:-0}"
DIAGNOSE_TRAINABLE_PARAMS="${DIAGNOSE_TRAINABLE_PARAMS:-0}"

EXTRA_ARGS=()
if [[ "${SAVE_FINAL}" == "1" ]]; then
    EXTRA_ARGS+=(--save-final)
fi
if [[ "${SAVE_STEPS}" != "0" ]]; then
    EXTRA_ARGS+=(--save-steps "${SAVE_STEPS}")
fi
if [[ -n "${RESUME_FROM}" ]]; then
    EXTRA_ARGS+=(--resume-from "${RESUME_FROM}")
fi
if [[ -n "${RESUME_TAG}" ]]; then
    EXTRA_ARGS+=(--resume-tag "${RESUME_TAG}")
fi
if [[ "${FREEZE_EMBED_LM_HEAD}" == "1" ]]; then
    EXTRA_ARGS+=(--freeze-embed-lm-head)
fi
if [[ "${DISABLE_GRADIENT_CLIPPING}" == "1" ]]; then
    EXTRA_ARGS+=(--disable-gradient-clipping)
fi
if [[ "${DIAGNOSE_TRAINABLE_PARAMS}" == "1" ]]; then
    EXTRA_ARGS+=(--diagnose-trainable-params)
fi

conda run -n slm-coder-qwen35 torchrun \
    --nproc_per_node "${NUM_GPUS}" \
    training/pp_qwen35_text_full_zero1.py \
    --model "${MODEL}" \
    --train-file "${TRAIN_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    --deepspeed-config "${DS_CONFIG}" \
    --max-length "${MAX_LENGTH}" \
    --overlength-strategy drop \
    --max-steps "${MAX_STEPS}" \
    --learning-rate "${LEARNING_RATE}" \
    --optimizer "${OPTIMIZER}" \
    --num-stages "${NUM_STAGES}" \
    --bf16 \
    "${EXTRA_ARGS[@]}"
