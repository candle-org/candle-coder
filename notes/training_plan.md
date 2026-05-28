# Training Plan

## Current status

The first smoke run uses LoRA only. This is intentional: the goal is to validate the data path, tokenizer/chat template, model download, forward/backward pass, eval loop, and checkpoint saving without spending 8-GPU training time.

Smoke result:

```text
model: Qwen/Qwen2.5-Coder-1.5B
train file: data/processed/qwen_sft_reasoning_train_512.jsonl
eval file: data/processed/qwen_sft_reasoning_eval_64.jsonl
max steps: 10
trainable params: 18,464,768 / 1,562,179,072 = 1.1820%
final eval loss: 1.2142
output: outputs/qwen_1p5b_lora_smoke/final
```

## Why LoRA first

LoRA is only the sanity stage. It answers:

- Does the environment work?
- Does the dataset load?
- Does Qwen tokenizer/chat template work?
- Are reasoning traces preserved in the actual training text?
- Can we complete train/eval/save without OOM or format errors?

It is not the final training strategy.

## Planned stages

### Stage 0: Data and pipeline sanity

- Model: Qwen2.5-Coder-1.5B
- Method: LoRA
- Samples: 512-4k
- Context: 2k initially
- Goal: prove end-to-end training works.

Status: smoke run completed.

### Stage 1: Better 1.5B LoRA sanity

- Model: Qwen2.5-Coder-1.5B
- Method: LoRA
- Samples: 4k current reasoning-preserved sample
- Context: 2k-4k
- Goal: measure whether loss decreases and output style learns trace format.

### Stage 2: 7B LoRA / QLoRA baseline

- Model: Qwen2.5-Coder-7B or Qwen2.5-Coder-7B-Instruct depending on tokenizer/template behavior.
- Method: LoRA/QLoRA
- GPUs: 1-4 × 4090 first, then scale if needed.
- Context: 4k-8k.
- Goal: build a usable baseline without risking full fine-tune instability.

### Stage 2.1: 7B smoke policy

For 7B, QLoRA is only a smoke-test fallback, not the intended final method.

Why QLoRA first:

- verifies 7B model download/loading on one 4090;
- avoids OOM during the first 5-step check;
- validates assistant-only labels and LoRA module names on 7B;
- gives a quick failure signal before using multi-GPU time.

Preferred next experiments after smoke:

1. 7B bf16 LoRA with small rank/context if it fits.
2. 7B multi-GPU LoRA if single-card bf16 is tight.
3. Partial-layer SFT or full continued SFT with ZeRO/FSDP after data/eval quality is established.

Scripts:

```text
training/run_qwen_7b_qlora_smoke.sh  # 5-step single-GPU smoke
training/run_qwen_7b_lora_smoke.sh   # 5-step bf16 LoRA smoke, may require more VRAM
```


1. Partial-layer SFT
   - Freeze lower layers.
   - Train upper transformer blocks + LM head / embeddings if needed.
   - More stable and cheaper than full SFT.

2. Full-parameter SFT
   - Use 8 × 4090.
   - DeepSpeed ZeRO-3 or FSDP.
   - Start with 7B at 4k/8k context.
   - Only run after LoRA baselines and eval are meaningful.

3. Continued pretraining-style SFT
   - Keep reasoning traces and long-form assistant outputs.
   - Lower LR than instruction SFT.
   - Mix general/math/code reasoning, not code-only.

### Stage 4: Agent/tool alignment

- Add format/tool-call rewards.
- DPO/GRPO after we have reliable positive/negative traces.
- Do not start here until supervised behavior is stable.

## Stage 1 sanity result

The 100-step assistant-only LoRA sanity run completed successfully.

```text
output: outputs/qwen_1p5b_lora_sanity/final
trainable params: 18,464,768 / 1,562,179,072 = 1.1820%
train runtime: 793.5s
train loss: 1.2383
eval loss progression:
- step 25: 1.0411
- step 50: 0.9963
- step 75: 0.9805
- step 100: 0.9747
```

Generation check:

- Base model answers normally but can drift into unrelated repetition on debugging prompts.
- LoRA adapter clearly learned to start with `<think>` and produce reasoning-style responses.
- The 100-step adapter also shows repetition on simple prompts, especially when asked for trivial code. This is expected for a tiny overfit/sanity run and means we should tune data mix, max length, and decoding before treating it as a useful model.

Next action: move to a 7B LoRA/QLoRA baseline with a larger, cleaner reasoning-preserved sample, while keeping eval prompts to monitor repetition and answer quality.


Current clean reasoning-preserved mix:

```text
math: 2104
general: 999
coding: 892
```

This is acceptable for early reasoning transfer. Later coder specialization should upweight coding, tool trajectories, repo edits, and debug feedback.
