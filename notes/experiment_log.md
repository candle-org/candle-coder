# SLM Coder Experiment Log

## Current objective

Build a small/medium Coder SLM training pipeline that can eventually support Claude Code / Codex-like agent workflows. The current stage is not model quality yet; it is validating data, environment, training, and checkpoint flow.

## Hardware

```text
8 x NVIDIA GeForce RTX 4090, 24GB each
```

Verified in environment:

```bash
conda activate slm-coder-qwen3
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
```

Result:

```text
torch 2.8.0+cu128
CUDA runtime 12.8
GPU count 8
```

## Environment

Main environment:

```bash
conda activate slm-coder-qwen3
```

Key packages:

```text
transformers 4.57.1
accelerate   1.11.0
datasets     4.8.5
peft         0.19.1
trl          1.5.1
deepspeed    0.19.0
vllm         0.11.0
modelscope   1.32.0
bitsandbytes 0.49.2
```

Notes:

- `slm-coder-train` was created earlier but is incomplete; do not use it.
- Use `slm-coder-qwen3` for current experiments.
- Hugging Face direct access may hang; `hf-mirror.com` works for dataset/model metadata.
- Qwen 7B checkpoint should be downloaded through ModelScope for speed.

## Repository structure created

```text
data/
  raw/          # ignored
  processed/    # ignored
  eval/         # ignored
scripts/
training/
  configs/
eval/
gateway/
models/
  thinker_talker/
notes/
outputs/        # ignored
logs/           # ignored
checkpoints/    # ignored
runs/           # ignored
```

Important ignore policy:

- Raw/processed data is ignored.
- Checkpoints and outputs are ignored.
- `.env`, model weights, logs, caches are ignored.

## Research / planning docs

```text
SLM_CODER_RESEARCH_AND_PLAN.md
notes/training_plan.md
notes/hf_datasets_inspection.md
notes/data_schema.md
training/ENVIRONMENT.md
training/README.md
```

## Target datasets

Configured in:

```text
training/configs/datasets_opus_trace.yaml
```

Datasets:

```text
Jackrong/Claude-opus-4.6-TraceInversion-9000x
Jackrong/Claude-opus-4.7-TraceInversion-5000x
angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k
Roman1111111/claude-opus-4.6-10000x
```

Confirmed files:

```text
Jackrong/Claude-opus-4.6-TraceInversion-9000x
- claude-opus-4.6-traceInversion-9000x.jsonl

Jackrong/Claude-opus-4.7-TraceInversion-5000x
- claude-opus-4.7-traceInversion-5000x.jsonl

angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k
- code_train.jsonl
- code_train_no_reasoning.jsonl
- full_train.jsonl
- full_train_no_reasoning.jsonl
- instruct_train.jsonl
- instruct_train_no_reasoning.jsonl
- roleplay_train.jsonl
- roleplay_train_no_reasoning.jsonl

Roman1111111/claude-opus-4.6-10000x
- opus46_final.jsonl
```

## Data access utilities

```text
scripts/list_hf_dataset_files.py
scripts/sample_hf_dataset_file.py
scripts/inspect_hf_datasets.py
```

Useful commands:

```bash
python scripts/list_hf_dataset_files.py \
  Jackrong/Claude-opus-4.6-TraceInversion-9000x \
  Jackrong/Claude-opus-4.7-TraceInversion-5000x \
  angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k \
  Roman1111111/claude-opus-4.6-10000x \
  --mirror
```

```bash
python scripts/sample_hf_dataset_file.py \
  Jackrong/Claude-opus-4.6-TraceInversion-9000x \
  claude-opus-4.6-traceInversion-9000x.jsonl \
  --mirror \
  --lines 1000 \
  --output data/raw/opus46_trace_1k.jsonl
```

## Controlled data sample

Downloaded 1000 lines from each source:

```text
data/raw/opus46_trace_1k.jsonl
data/raw/opus47_trace_1k.jsonl
data/raw/angry_code_1k.jsonl
data/raw/roman_opus46_1k.jsonl
```

These files are ignored by Git.

## Data profiling

Profiler:

```text
scripts/profile_data.py
```

Reports generated:

```text
notes/raw_1k_profile_report.md
notes/canonical_4k_profile_report.md
notes/canonical_4k_clean_profile_report.md
notes/canonical_4k_reasoning_clean_profile_report.md
notes/sanity_train_profile_report.md
notes/sanity_eval_profile_report.md
notes/sanity_reasoning_train_preview.md
notes/qwen_sft_reasoning_profile_report.md
```

## Canonical conversion

Generic converter:

```text
scripts/convert_to_canonical.py
```

Reasoning-preserving Opus converter:

```text
scripts/convert_opus_trace_to_canonical.py
```

Important decision:

The Gemini discussion and data inspection showed that reasoning fields are important. The generic converter was not enough because it did not explicitly preserve fields like:

```text
inverted_reasoning
reasoning_bubble
```

The current source-specific converter injects these fields into assistant content as:

```text
<think>
...
</think>
```

This is the preferred canonical data path for now.

## Clean reasoning-preserved canonical dataset

Generated:

```text
data/processed/opus_trace_reasoning_canonical_4k.jsonl
data/processed/opus_trace_reasoning_canonical_4k.clean.jsonl
data/processed/opus_trace_reasoning_canonical_4k.rejects.jsonl
```

Filtering command used `scripts/filter_canonical.py`.

Result:

```text
total=4000
kept=3995
reject_too_long=4
reject_secret=1
reject_secret_openai_key=1
```

Clean profile:

```text
records: 3995
explicit categories:
- math: 2104
- general: 999
- coding: 892

inferred categories:
- reasoning_trace: 3995
- debug_or_test_feedback: 539
- tool_trajectory: 457
- python: 1808
- javascript: 606
- typescript: 496
- shell: 181
- rust: 28
- go: 28

text length:
- median: 1752 chars
- mean: 3197 chars
- p90: 7821 chars
- p99: 19894 chars
- max: 54897 chars

potential secrets:
- none detected after filtering
```

## Sanity split

Splitter:

```text
scripts/split_canonical.py
```

Generated:

```text
data/processed/sanity_reasoning_train.jsonl 3795 records
data/processed/sanity_reasoning_eval.jsonl  200 records
```

Category mix:

```text
train:
- math: 1999
- general: 949
- coding: 847

eval:
- math: 105
- general: 50
- coding: 45
```

## Qwen SFT formatting

Formatter:

```text
scripts/format_qwen_sft.py
```

Important correction:

The first smoke version trained on the entire rendered chat text. This was corrected. The current trainer uses assistant-only labels:

```text
system/user/tool labels: -100
assistant labels: target tokens
```

Generated small SFT files:

```text
data/processed/qwen_sft_reasoning_train_512.jsonl
data/processed/qwen_sft_reasoning_eval_64.jsonl
```

Each row includes:

```json
{
  "id": "...",
  "category": "...",
  "messages": [...],
  "text": "rendered chat template",
  "metadata": {...}
}
```

Training uses `messages`, while `text` is kept for inspection.

## 1.5B LoRA sanity

Model:

```text
Qwen/Qwen2.5-Coder-1.5B
```

Trainer:

```text
training/sft_lora.py
```

Scripts:

```text
training/run_qwen_1p5b_lora_smoke.sh
training/run_qwen_1p5b_lora_sanity.sh
```

Smoke output:

```text
outputs/qwen_1p5b_lora_smoke/final
```

100-step sanity output:

```text
outputs/qwen_1p5b_lora_sanity/final
```

100-step sanity metrics:

```text
trainable params: 18,464,768 / 1,562,179,072 = 1.1820%
train runtime: 793.5s
train loss: 1.2383

eval loss:
- step 25: 1.0411
- step 50: 0.9963
- step 75: 0.9805
- step 100: 0.9747
```

Generation comparison:

```text
notes/base_generation_small.md
notes/lora_generation_small.md
```

Observation:

- Base model answered normally but drifted into unrelated repetition on one debug prompt.
- LoRA adapter clearly learned `<think>` reasoning style.
- The 100-step adapter also repeated itself on simple code prompts. This is expected for a tiny sanity run and should not be treated as model quality.

## 7B checkpoint

User requested ModelScope for checkpoint download because it is faster.

Downloader:

```text
scripts/download_modelscope.py
```

Download command:

```bash
conda run -n slm-coder-qwen3 python scripts/download_modelscope.py \
  Qwen/Qwen2.5-Coder-7B \
  --output-dir checkpoints/Qwen2.5-Coder-7B
```

Downloaded checkpoint:

```text
checkpoints/Qwen2.5-Coder-7B
```

Size:

```text
15G
```

Files:

```text
config.json
configuration.json
generation_config.json
LICENSE
merges.txt
model-00001-of-00004.safetensors
model-00002-of-00004.safetensors
model-00003-of-00004.safetensors
model-00004-of-00004.safetensors
model.safetensors.index.json
README.md
tokenizer_config.json
tokenizer.json
vocab.json
```

Local load smoke:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n slm-coder-qwen3 python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; import torch; p='checkpoints/Qwen2.5-Coder-7B'; tok=AutoTokenizer.from_pretrained(p, trust_remote_code=True); print('tok', tok.__class__.__name__, tok.vocab_size); m=AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation='sdpa', device_map='auto'); print('model', m.__class__.__name__)"
```

Result:

```text
tok Qwen2TokenizerFast 151643
model Qwen2ForCausalLM
```

## 7B LoRA plan

Do not use QLoRA as the main path because the machine has 8 × 4090.

Current preferred 7B path:

```text
bf16 LoRA on 8 GPUs first
then multi-GPU LoRA sanity/full run
then partial-layer or full continued SFT after baseline is meaningful
```

Scripts:

```text
training/run_qwen_7b_lora_8gpu_smoke.sh
training/run_qwen_7b_lora_smoke.sh
training/run_qwen_7b_qlora_smoke.sh  # fallback only, not main path
```

The 8-GPU script now loads local checkpoint:

```text
checkpoints/Qwen2.5-Coder-7B
```

Planned next command:

```bash
conda activate slm-coder-qwen3
training/run_qwen_7b_lora_8gpu_smoke.sh
```

## 7B 8-GPU LoRA smoke result

First attempt crashed with:

```text
RuntimeError: Expected to mark a variable ready only once.
```

Cause: DDP + PEFT LoRA + reentrant gradient checkpointing on Qwen2.

Fixes applied in `training/sft_lora.py`:

```text
- call get_peft_model BEFORE gradient_checkpointing_enable
- model.enable_input_require_grads()
- gradient_checkpointing_kwargs={"use_reentrant": False} on both model and TrainingArguments
- ddp_find_unused_parameters=False
```

Re-ran with `training/run_qwen_7b_lora_8gpu_smoke.sh` on 8 × 4090, 10 steps,
bf16, per-device bs=1, grad-accum=1, max-length=2048, lr=1e-4, lora_r=16.

```text
trainable params: 40,370,176 / 7,655,986,688 = 0.5273%
train runtime: 55.5s
train loss: 1.2251
eval loss step 5:  1.2113
eval loss step 10: 1.1882
```

Adapter saved at:

```text
outputs/qwen_7b_lora_8gpu_smoke/final
outputs/qwen_7b_lora_8gpu_smoke/checkpoint-10
```

The crash signature is now resolved; 8 卡 bf16 LoRA 通路验证通过。

## 7B base vs 10-step LoRA generation check

Command shape:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n slm-coder-qwen3 python training/generate_with_lora.py \
  --model checkpoints/Qwen2.5-Coder-7B \
  --max-new-tokens 160

CUDA_VISIBLE_DEVICES=1 conda run -n slm-coder-qwen3 python training/generate_with_lora.py \
  --model checkpoints/Qwen2.5-Coder-7B \
  --adapter outputs/qwen_7b_lora_8gpu_smoke/final \
  --max-new-tokens 160
```

Observation:

- Base 7B answered both simple prompts normally.
- 10-step LoRA answered the binary-search prompt correctly at first, then drifted into a `<|file_sep|>` / Java source artifact.
- 10-step LoRA answered the simple `add(a, b)` prompt similarly to base.

Conclusion: the adapter loads and generates, but this run is only a pipeline smoke. Quality needs a longer run and eval prompts should explicitly watch for `<|file_sep|>`, unrelated source-file continuation, and repetition.

## Length / parallelism correction

The 7B 8-GPU DDP run is now treated as a pipeline smoke only, not the main training path. DDP replicates the full 7B model on every GPU, so it improves throughput but does not use 8 × 4090 memory to support longer context. The main 7B multi-GPU path is now FSDP.

The previous `--max-length 2048` setting is also smoke-only. It is not a reasonable reasoning-trace SFT length because it silently cuts many examples and can destroy the reasoning/answer boundary.

Current Qwen-tokenized small SFT sample length profile:

```text
data/processed/qwen_sft_reasoning_train_512.jsonl
count: 512
mean: 834.9
p50: 526
p90: 2046
p95: 2934
p99: 4134
max: 6625
>2048: 52 (10.2%)
>4096: 7 (1.4%)
>8192: 0 (0.0%)

data/processed/qwen_sft_reasoning_eval_64.jsonl
count: 64
mean: 1066.1
p50: 667
p90: 2636
p95: 3400
p99: 4195
max: 4916
>2048: 12 (18.8%)
>4096: 2 (3.1%)
>8192: 0 (0.0%)
```

Changes made:

```text
scripts/profile_qwen_token_lengths.py
training/configs/fsdp_qwen2.json
training/run_qwen_7b_lora_fsdp_8gpu_8k_smoke.sh
```

Trainer changes:

```text
- default --max-length is now 8192
- --overlength-strategy is explicit: error/drop/truncate_left/truncate_right
- default strategy is error, so long samples cannot be silently truncated
- FSDP arguments are exposed via --fsdp and --fsdp-config
```

Current next training command:

```bash
conda activate slm-coder-qwen3
training/run_qwen_7b_lora_fsdp_8gpu_8k_smoke.sh
```

## Full Qwen SFT files and token length profile

Generated full Qwen-formatted SFT files from the reasoning-preserved sanity split:

```text
data/processed/qwen_sft_reasoning_train_full.jsonl 3793 records
data/processed/qwen_sft_reasoning_eval_full.jsonl  200 records
```

Token profile with `scripts/profile_qwen_token_lengths.py`:

```text
data/processed/qwen_sft_reasoning_train_full.jsonl
count: 3793
mean: 814.2
p50: 505
p90: 1945
p95: 2886
p99: 4689
max: 16279
>2048: 358 (9.4%)
>4096: 66 (1.7%)
>8192: 4 (0.1%)
>16384: 0 (0.0%)

data/processed/qwen_sft_reasoning_eval_full.jsonl
count: 200
mean: 907.9
p50: 527
p90: 2219
p95: 3429
p99: 4916
max: 5503
>2048: 25 (12.5%)
>4096: 6 (3.0%)
>8192: 0 (0.0%)
```

Decision: use 8k for the next baseline. 16k is not necessary yet because only 4 train examples exceed 8k and eval has none above 8k.

Next baseline script:

```text
training/run_qwen_7b_lora_fsdp_8gpu_8k_baseline.sh
```

Baseline settings:

```text
train: data/processed/qwen_sft_reasoning_train_full.jsonl
eval:  data/processed/qwen_sft_reasoning_eval_full.jsonl
max_length: 8192
overlength_strategy: drop
max_steps: 200
eval_steps: 25
save_steps: 50
fsdp: full_shard auto_wrap
activation_checkpointing: false for now
```

## FSDP 8k smoke result

A 1-step FSDP 8k LoRA smoke completed successfully after disabling FSDP activation checkpointing.

Command shape:

```bash
python -m torch.distributed.run --nproc_per_node 8 training/sft_lora.py \
  --model checkpoints/Qwen2.5-Coder-7B \
  --train-file data/processed/qwen_sft_reasoning_train_512.jsonl \
  --eval-file data/processed/qwen_sft_reasoning_eval_64.jsonl \
  --output-dir outputs/qwen_7b_lora_fsdp_8gpu_8k_arg_smoke \
  --max-length 8192 \
  --overlength-strategy drop \
  --max-steps 1 \
  --bf16 \
  --fsdp "full_shard auto_wrap" \
  --fsdp-config training/configs/fsdp_qwen2.json
```

Result:

```text
trainable params: 40,370,176 / 7,655,986,688 = 0.5273%
train rows: kept=512 total=512 dropped_overlength=0 max_length=8192
eval rows:  kept=64  total=64  dropped_overlength=0 max_length=8192
loss: 1.0975
eval_loss: 1.2122
train_runtime: 461.2s
```

Notes:

- `training/configs/fsdp_qwen2.json` currently sets `activation_checkpointing=false`.
- With `activation_checkpointing=true`, PyTorch checkpoint recompute hit a bf16/float32 metadata mismatch in backward.
- The FSDP path is now validated for 8k context, but it is slow without activation checkpointing; next optimization is fixing checkpointing or trying a compatible mixed-precision/FSDP config before longer runs.

## Full-model distributed training speed tests

Switched from LoRA probing to full-model SFT speed tests. Trainer now supports:

```text
--train-mode full
--no-eval
--no-save
--no-final-save
--deepspeed <config>
```

Pure train speed tests used no eval and no checkpoint/final save, so the numbers reflect forward/backward/optimizer step only.

### FSDP full shard, unbucketed 4k

```text
script: training/run_qwen_7b_full_fsdp_8gpu_speed.sh
max_length: 4096
max_steps: 5
kept: 3727 / 3793
dropped_overlength: 66
train_runtime: 202.0s
train_steps_per_second: 0.025
step time: ~40.4s
train_loss: 1.2837
```

### FSDP full shard, length-bucketed 4k

```text
script: training/run_qwen_7b_full_fsdp_8gpu_bucketed_speed.sh
train_file: data/processed/qwen_sft_reasoning_train_full.bucketed.jsonl
max_length: 4096
max_steps: 5
train_runtime: 207.2s
train_steps_per_second: 0.024
step time: ~41.4s
train_loss: 1.2270
```

Bucketed data did not improve short-run speed; FSDP communication / checkpointing dominates over padding skew at this scale.

### DeepSpeed ZeRO-3, length-bucketed 4k

```text
script: training/run_qwen_7b_full_zero3_8gpu_speed.sh
config: training/configs/deepspeed_zero3_bf16.json
max_length: 4096
max_steps: 5
train_runtime: 239.4s
train_steps_per_second: 0.021
step time: ~47.9s
train_loss: 1.2269
```

DeepSpeed ZeRO-3 was slower than FSDP and emitted allocator cache flush warnings, suggesting high memory pressure. Current best path is FSDP full_shard unbucketed at 4k.

Current performance baseline:

```text
7B full-model SFT, 8 x RTX 4090, bf16, FSDP full_shard, 4k context: ~40s/step
100 steps: ~67 min train-only
200 steps: ~2.2 h train-only
```

### FSDP2 full shard, unbucketed 4k

```text
config: training/configs/fsdp2_qwen2.json
script: training/run_qwen_7b_full_fsdp2_8gpu_speed.sh
fsdp_version: 2
max_length: 4096
max_steps: 5
train_runtime: 202.1s
train_steps_per_second: 0.025
step time: ~40.4s
train_loss: 1.2836
```

FSDP2 works but did not improve short-run training speed versus FSDP1 in this Trainer-based setup.

## Thinker-Talker / MoE discussion status

No MoE or Thinker-Talker implementation has been started yet.

Reason:

- Current priority is establishing reliable data and baseline training.
- Architecture changes should be driven by observed baseline failures.
- 1.5B LoRA already showed one relevant failure: `<think>` style is learned, but simple prompts can become repetitive.

Recommended architecture path:

1. Finish 7B baseline first.
2. Build Talker-v0 as a post-hoc formatter / de-repetition / output controller.
3. Then experiment with hidden-state Talker.
4. Only later consider MoE upcycling, likely only high-layer MLP MoE rather than full Qwen rewrite.

## DeepSpeed Pipeline Parallel + ZeRO-1 full-model training probe

Implemented a custom DeepSpeed PipelineModule trainer for Qwen2.5-Coder-7B:

```text
training/pp_qwen2_full_zero1.py
training/configs/deepspeed_pp_zero1_bf16.json
training/run_qwen_7b_full_pp_zero1_8gpu_speed.sh
```

Setup:

```text
model: checkpoints/Qwen2.5-Coder-7B
train mode: full-parameter SFT
parallelism: pipeline parallel, 8 stages, data parallel size 1
optimizer: DeepSpeed FusedAdam
ZeRO: stage 1
max_length: 4096
overlength_strategy: drop
train rows: kept=3727 / 3793, dropped_overlength=66
micro batch: 1
bf16: true
eval/save: disabled for speed probe
```

Important implementation details:

- The PP trainer avoids Hugging Face Trainer and builds a `PipelineModule` directly.
- Each rank loads only local pipeline-stage tensors from safetensors using `model.safetensors.index.json`.
- Cross-stage activations pass only one floating tensor (`hidden_states`) plus integer masks/positions; causal mask and RoPE are recomputed locally to avoid DeepSpeed trying to transmit gradients for non-gradient float tensors.
- PyTorch AdamW caused an OOM around step 72 because foreach Adam temporarily allocated ~3.77 GiB on rank 7; switching to DeepSpeed `FusedAdam` fixed it.

5-step speed probe:

```text
step 1: 29.47s  # warmup / first pipeline step
step 2: 4.75s
step 3: 2.45s
step 4: 1.75s
step 5: 1.69s
train_runtime: 40.1s
average including warmup: ~8.0s/step
```

100-step short training with FusedAdam:

```text
output dir: outputs/qwen_7b_full_pp_zero1_8gpu_4096_train100_fusedadam
logged_steps: 100
first_step_time: 27.21s
mean_all: 1.588s/step
mean_after_first: 1.329s/step
median_after_first: 1.28s/step
min_after_first: 0.54s
max_after_first: 4.49s
train_runtime: 158.8s
train_steps_per_second: 0.6298
loss_first10_mean: 0.9207
loss_last10_mean: 0.6928
```

Conclusion:

PP+ZeRO-1 is currently much faster than the earlier Trainer/FSDP full-model path for this 4k, batch=1 speed probe. The prior FSDP baseline was ~40.4s/step, while PP+ZeRO-1 stabilizes around ~1.3s/step after warmup. This is now the preferred full-model training path to continue testing. Checkpoint save/resume support is now available in the PP trainer.

Added CLI / script controls:

```text
--save-steps / SAVE_STEPS
--save-final / SAVE_FINAL
--resume-from / RESUME_FROM
--resume-tag / RESUME_TAG
```

Save smoke:

```text
command shape:
MAX_STEPS=3 SAVE_STEPS=2 SAVE_FINAL=1 OUTPUT_DIR=outputs/qwen_7b_full_pp_zero1_ckpt_smoke \
  conda run -n slm-coder-qwen3 bash training/run_qwen_7b_full_pp_zero1_8gpu_speed.sh

saved checkpoint: tag=step2
saved final checkpoint: tag=step3_final
```

Resume smoke:

```text
command shape:
MAX_STEPS=2 RESUME_FROM=outputs/qwen_7b_full_pp_zero1_ckpt_smoke RESUME_TAG=step2 \
  OUTPUT_DIR=outputs/qwen_7b_full_pp_zero1_ckpt_resume_smoke \
  conda run -n slm-coder-qwen3 bash training/run_qwen_7b_full_pp_zero1_8gpu_speed.sh

resumed checkpoint: outputs/qwen_7b_full_pp_zero1_ckpt_smoke/step2/...
continued global steps: 3, 4
step after resume warmup: ~24.85s
next step: ~1.15s
```

Checkpoint writing is slow on the current filesystem. The 3-step save smoke took 443.9s because it wrote both model layer shards and ZeRO optimizer states. For real training, use sparse checkpoint intervals rather than frequent saves.

Conclusion: PP+ZeRO-1 full-model SFT now supports both fast short training and resumable checkpointing.

## PP checkpoint export to Hugging Face format

Exporter:

```text
scripts/export_pp_qwen2_to_hf.py
```

Mapping:

```text
PP layer_00 -> model.embed_tokens
PP layer_01..28 -> model.layers.0..27
PP layer_29 -> model.norm + lm_head
```

Smoke export command:

```bash
conda run -n slm-coder-qwen3 python scripts/export_pp_qwen2_to_hf.py \
  --base-model checkpoints/Qwen2.5-Coder-7B \
  --pp-checkpoint outputs/qwen_7b_full_pp_zero1_ckpt_smoke/step3_final \
  --output-dir outputs/qwen_7b_full_pp_zero1_ckpt_smoke_hf \
  --overwrite
```

Result:

```text
wrote model-00001-of-00004.safetensors: 104 tensors
wrote model-00002-of-00004.safetensors: 122 tensors
wrote model-00003-of-00004.safetensors: 112 tensors
wrote model-00004-of-00004.safetensors: 1 tensors
exported Hugging Face checkpoint to outputs/qwen_7b_full_pp_zero1_ckpt_smoke_hf
```

Load/generation smoke:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n slm-coder-qwen3 python training/generate_with_lora.py \
  --model outputs/qwen_7b_full_pp_zero1_ckpt_smoke_hf \
  --max-new-tokens 96
```

The exported checkpoint loads through `AutoModelForCausalLM.from_pretrained` and generates. The 3-step smoke checkpoint already shows the known artifact risk: on the binary-search prompt it answers correctly first, then drifts into `<|file_sep|>` and unrelated source-file continuation. This should be treated as a data/training-quality issue, not an export failure.

## 1000-step PP+ZeRO-1 run and step500 recovery

A 1000-step PP+ZeRO-1 run was started with:

```text
MAX_STEPS=1000
SAVE_STEPS=500
SAVE_FINAL=1
OUTPUT_DIR=outputs/qwen_7b_full_pp_zero1_8gpu_4096_train1000
```

It reached `step500` and saved a checkpoint, then continued to `step921` before failing on rank 7 during a DeepSpeed ZeRO-1 optimizer step:

```text
logged_steps: 921
latest_step: 921
latest_loss: 0.3750
latest_step_time: 1.35s
loss_first10_mean: 0.9230
loss_last10_mean: 0.2992

error: torch.OutOfMemoryError
location: deepspeed/runtime/zero/stage_1_and_2.py optimizer step
rank: 7
attempted allocation: 3.77 GiB
```

The usable checkpoint is:

```text
outputs/qwen_7b_full_pp_zero1_8gpu_4096_train1000/step500
```

Exported step500 to Hugging Face format:

```bash
conda run -n slm-coder-qwen3 python scripts/export_pp_qwen2_to_hf.py \
  --base-model checkpoints/Qwen2.5-Coder-7B \
  --pp-checkpoint outputs/qwen_7b_full_pp_zero1_8gpu_4096_train1000/step500 \
  --output-dir outputs/qwen_7b_full_pp_zero1_8gpu_4096_train1000_step500_hf \
  --overwrite
```

Generation comparison files:

```text
notes/qwen_7b_base_generation_compare.md
notes/qwen_7b_pp_step500_generation_compare.md
notes/qwen_7b_pp_step500_generation_long.md
```

Observations:

- Base 7B answers normally but can drift into `<|file_sep|>` and unrelated source continuation after answering, so that artifact is partly inherited from the base coder distribution.
- Step500 clearly learned the `<think>...</think>` style.
- With 160 new tokens, step500 often spends the whole budget inside `<think>` and does not reach the final answer.
- With 384 new tokens, step500 closes `<think>` and gives useful final answers, but shows repetition and role-continuation artifacts such as starting another `assistant <think>` block after the answer.

Current conclusion: step500 is useful enough to continue/evaluate, but the data/training mix over-encourages verbose thinking. Future runs should include generation checks for think length, answer boundary, repetition, `<|file_sep|>`, and role-continuation artifacts.

## Step500 -> step800 resume result

Resumed from the saved step500 checkpoint to global step800:

```text
RESUME_FROM=outputs/qwen_7b_full_pp_zero1_8gpu_4096_train1000
RESUME_TAG=step500
MAX_STEPS=300
SAVE_STEPS=0
SAVE_FINAL=1
OUTPUT_DIR=outputs/qwen_7b_full_pp_zero1_8gpu_4096_resume_step500_to800
```

Result:

```text
checkpoint: outputs/qwen_7b_full_pp_zero1_8gpu_4096_resume_step500_to800/step800_final
script steps: 300
global steps: 501-800
train_runtime: 625.5s
train_steps_per_second: 0.4796
step time including load/final-save: ~2.1s
latest_loss: 0.1113
loss_first10_mean: 0.2155
loss_last10_mean: 0.1461
```

Exported step800 final to Hugging Face format:

```bash
conda run -n slm-coder-qwen3 python scripts/export_pp_qwen2_to_hf.py   --base-model checkpoints/Qwen2.5-Coder-7B   --pp-checkpoint outputs/qwen_7b_full_pp_zero1_8gpu_4096_resume_step500_to800/step800_final   --output-dir outputs/qwen_7b_full_pp_zero1_8gpu_4096_step800_hf   --overwrite
```

Generation comparison file:

```text
notes/qwen_7b_pp_step800_generation_long.md
```

Step800 observations:

- Compared with step500, the `<think>` section is shorter and more natural.
- It closes `</think>` and gives useful final answers for both smoke prompts.
- It still continues after the final answer with a new `assistant <think>` block, so role-continuation / over-generation remains unresolved.
- No `<|file_sep|>` artifact appeared in the sampled step800 outputs, but the sample size is too small to conclude it is fixed.
- The very low train loss and repeated assistant continuation suggest we should stop scaling this exact data mix and work on formatting/boundary controls before longer runs.

## Generation artifact evaluation and stop-control decision

Added artifact evaluator:

```text
scripts/eval_generation_artifacts.py
notes/generation_artifact_eval_summary.md
```

It detects:

```text
<|file_sep|> / <|fim_prefix|>
unclosed <think>
multiple <think> blocks
assistant continuation after answer
overlong think sections
repeated answer sentences
```

Summary on the current smoke generations:

```text
base:    1/2 outputs had <|file_sep|>; no think-format failures
step500: 1/2 unclosed think, 1/2 multiple think, 1/2 assistant-after-answer, 1/2 overlong think
step800: 2/2 unclosed think, 2/2 multiple think, 2/2 assistant-after-answer, 1/2 overlong think
```

Important decision: heuristic stop controls should NOT be enabled by default because they hide model boundary failures that matter for Claude Code / Codex-like integration. The generation script now defaults to raw model output. Artifact stops are opt-in only:

```text
training/generate_with_lora.py --use-artifact-stops --show-stop-reason
```

A stopped debug sample exists:

```text
notes/qwen_7b_pp_step800_generation_stopped.md
```

This is for debugging only and should not be used as a model-quality result.

## Qwen SFT artifact filtering

Added data artifact filter:

```text
scripts/filter_qwen_sft_artifacts.py
```

Strict clean command shape:

```bash
python scripts/filter_qwen_sft_artifacts.py   --input data/processed/qwen_sft_reasoning_train_full.jsonl   --output data/processed/qwen_sft_reasoning_train_full.artifact_clean.jsonl   --rejects data/processed/qwen_sft_reasoning_train_full.artifact_rejects.jsonl   --report notes/qwen_sft_reasoning_train_artifact_filter_report.json   --reject-multi-assistant   --reject-multi-think   --reject-role-literal
```

Train result:

```text
total: 3793
kept: 3476
rejected: 317
assistant_literal: 1
multi_assistant: 306
multi_think: 306
role_literal: 22
missing_think: 953  # profiled only, not rejected
```

Eval result:

```text
total: 200
kept: 179
rejected: 21
multi_assistant: 21
multi_think: 21
role_literal: 1
missing_think: 45  # profiled only, not rejected
```

Clean token profile:

```text
train clean count: 3476
mean: 615.7
p50: 474
p90: 1222
p95: 1701
p99: 2791
max: 16279
>2048: 106 (3.0%)
>4096: 12 (0.3%)
>8192: 4 (0.1%)

eval clean count: 179
mean: 608.9
p50: 483
p90: 1244
p95: 1615
p99: 2119
max: 3429
>2048: 5 (2.8%)
>4096: 0
```

Key finding: the formatted SFT files do not contain `<|file_sep|>` / FIM markers. The generation boundary problem is more likely from multi-assistant / multi-think trajectories and base-model code-pretraining artifacts than from literal file-separator strings in this fine-tuning dataset.

## Clean-data PP+ZeRO-1 500-step run

Run:

```text
train file: data/processed/qwen_sft_reasoning_train_full.artifact_clean.jsonl
output: outputs/qwen_7b_full_pp_zero1_8gpu_4096_clean_train500
checkpoint: outputs/qwen_7b_full_pp_zero1_8gpu_4096_clean_train500/step500_final
HF export: outputs/qwen_7b_full_pp_zero1_8gpu_4096_clean_train500_hf
generation: notes/qwen_7b_pp_clean500_generation_long.md
artifact eval: notes/generation_artifact_eval_clean500_summary.md
```

Training completed successfully:

```text
logged_steps: 500
latest_step: 500
latest_loss: 1.1797
latest_step_time: 1.29s
loss_first10_mean: 0.9226
loss_last10_mean: 0.8069
train_runtime: 884.8s
train_steps_per_second: 0.5651
```

Raw generation artifact comparison:

```text
base:     1/2 file_sep, 0/2 unclosed think, 0/2 multiple think, 0/2 assistant-after-answer
step800:  0/2 file_sep, 2/2 unclosed think, 2/2 multiple think, 2/2 assistant-after-answer
clean500: 0/2 file_sep, 0/2 unclosed think, 0/2 multiple think, 0/2 assistant-after-answer
```

Reasoning-length metrics are kept as a profile, not a failure signal, because the target model should support long reasoning and eventually long contexts such as 256k.

Interpretation:

- The 2-prompt smoke result was too optimistic; larger raw eval without chat EOS still repeats assistant turns heavily.
- The main boundary issue for integration is EOS configuration: Qwen's chat template terminates assistant turns with `<|im_end|>`, but `generation_config.json` uses `<|endoftext|>` as `eos_token_id`.
- With `<|im_end|>` included as an EOS token, assistant continuation dropped from 17/20 to 0/20 and multiple-think dropped from 11/20 to 0/20.
- Long `<think>` sections are expected for this project and should be tracked as capacity/behavior distribution, not counted as artifact failures. The remaining format failure in the chat-EOS eval is one unclosed `</think>` within 768 new tokens.

Larger eval results on 20 clean eval prompts:

```text
without chat EOS:
file_sep: 0/20
unclosed_think: 11/20
multiple_think_blocks: 11/20
assistant_after_answer: 17/20
repeated_answer_sentence: 10/20
think_tokenish: min=0 p50=154 p90=224 max=426
answer_tokenish: min=83 p50=291 p90=369 max=402

with chat EOS (<|endoftext|> + <|im_end|>):
file_sep: 0/20
unclosed_think: 1/20
multiple_think_blocks: 0/20
assistant_after_answer: 0/20
repeated_answer_sentence: 2/20
think_tokenish: min=0 p50=154 p90=251 max=426
answer_tokenish: min=10 p50=83 p90=250 max=402
```

Artifacts:

```text
notes/qwen_7b_pp_clean500_generation_eval20_raw.md
notes/generation_artifact_eval_clean500_eval20_summary.md
notes/qwen_7b_pp_clean500_generation_eval20_chat_eos.md
notes/generation_artifact_eval_clean500_eval20_chat_eos_summary.md
```

## Full-model post-training route clarification

The main training route is full-model post-training/fine-tuning, not LoRA/QLoRA. LoRA/QLoRA runs remain useful only as historical smoke tests. Current and future 7B training should use sharded full-model methods, with PP+ZeRO-1 as the current preferred path after the speed/resume/export validation. FSDP remains a useful comparison path, but DDP and LoRA are not the main route.

Inference/evaluation may still use the historical script name `training/generate_with_lora.py`, but default usage loads a full Hugging Face checkpoint without an adapter. The optional `--adapter` path is legacy compatibility only.

## AgentBench-v0 offline baseline

Added a deterministic offline code-agent eval harness:

```text
eval/agentbench_v0/fixtures/
eval/agentbench_v0/tasks.jsonl
scripts/run_agentbench_v0.py
```

Scope:

- local toy repo fixtures
- prompt includes repo context and task
- model emits answer/code patch text
- runner scores rubric pass/fail, artifact metrics, generation-length diagnostics, and length profiles
- no autonomous tool execution yet; this is AgentBench-v0, not a full Claude Code loop

Clean500 full-model checkpoint result:

```text
model: outputs/qwen_7b_full_pp_zero1_8gpu_4096_clean_train500_hf
tasks: 6
passed: 6
patch_parse_failures: 0
length_diagnostics.hit_max_new_tokens: 2  # profile only, not failure
artifact_failures: repeated_answer_sentence=1

by_family:
debug_fix: 2/2
single_file_edit: 1/1
test_repair: 2/2
repo_read: 1/1

prompt_tokens: min=165 p50=268 p90=342 max=343
generated_tokens: min=293 p50=363 p90=1024 max=1024
think_tokenish: min=91 p50=138 p90=164 max=198
answer_tokenish: min=33 p50=92 p90=365 max=423
```

Interpretation:

- The small clean500 checkpoint can solve the toy offline code-agent tasks when context is short and the rubric is simple.
- Hitting `max_new_tokens=1024` is a length diagnostic only, not a failure, because long reasoning/context is a target capability. It becomes concerning only when paired with malformed structure or clear repetition.
- The main v0 artifact issue is one repeated-answer sentence; future AgentBench iterations should make tasks harder and add stricter patch/application scoring, but v0 is sufficient as a regression harness for boundary behavior and basic code edits.

## Long-context smoke: clean500 full-model checkpoint

Added long-context smoke evaluator:

```text
scripts/run_long_context_smoke.py
notes/long_context_smoke_clean500_8k_32k/
notes/long_context_smoke_clean500_8k_32k.log
```

Scope:

- full Hugging Face checkpoint inference, no adapter
- default chat EOS (`<|endoftext|>` + `<|im_end|>`)
- task sets: `needle`, `repo_context`
- lengths: 8k, 16k, 32k
- metrics: success, artifact failures, prompt/generated token lengths, runtime, CUDA peak memory, think/answer profiles

Clean500 result:

```text
model: outputs/qwen_7b_full_pp_zero1_8gpu_4096_clean_train500_hf
cases: 6
success: 5/6
needle: 3/3
repo_context: 2/3
artifact_failures: repeated_answer_sentence=4

prompt_tokens: min=8195 p50=16385 p90=32785 max=32804
generated_tokens: min=150 p50=169 p90=640 max=777
seconds: min=23.779 p50=29.081 p90=93.959 max=117.203
peak_memory_gb: min=15.722 p50=17.253 max=20.313
think_tokenish: min=63 p50=68 p90=203 max=251
answer_tokenish: min=12 p50=22 p90=150 max=205
```

Per-case summary:

```text
8k needle: success, 26.08s, peak 15.726GB
8k repo_context: success, 92.55s, peak 15.722GB
16k needle: success, 23.78s, peak 17.253GB
16k repo_context: failed correctness, 93.96s, peak 17.250GB
32k needle: success, 29.08s, peak 20.308GB
32k repo_context: success, 117.20s, peak 20.313GB
```

Interpretation:

- Retrieval is healthy up to the current 32k config limit on this synthetic needle task.
- Repo-context reasoning is less stable: the 16k repo case chose the wrong tax/discount order, while 8k and 32k produced the expected expression.
- Boundary behavior is stable: no file separator leakage, no assistant continuation, no multiple-think blocks, and no unclosed think in the formal 8k/16k/32k run.
- The main visible artifact is repeated answer sentences/sections; this should be handled as repetition/answer quality, not a long-output failure.
- 32k prompts slightly exceeded the base model's `max_position_embeddings=32768` in this run (`32785` / `32804` prompt tokens). The smoke script now clamps future prompt budgets with a safety margin to avoid accidental context overflow.
- Peak memory around 20.3GB on one 4090 for 32k inference suggests 32k single-GPU evaluation is feasible, but training at 32k still needs sharded full-model planning and likely lower throughput.

## Base model candidate: Ministral-3-8B-Base-2512

Decision: evaluate `mistralai/Ministral-3-8B-Base-2512` as the next long-context base candidate while keeping `Qwen2.5-Coder-7B` as the current code-agent pipeline baseline.

ModelScope metadata download succeeded for:

```text
mistralai/Ministral-3-8B-Base-2512
```

Key facts from `config.json` and `README.md`:

```text
license: Apache-2.0
type: base pre-trained, not instruct
architecture: Mistral3ForConditionalGeneration
model_type: mistral3
text model_type: ministral3
language model size: 8.4B
vision encoder: 0.4B
hidden_size: 4096
layers: 34
attention_heads: 32
kv_heads: 8
vocab_size: 131072
dtype: bf16
max_position_embeddings: 262144
rope: YaRN, factor=16, original_max_position_embeddings=16384, rope_theta=1000000
sliding_window: null
eos_token_id: 2 (`</s>`)
pad_token_id: 11 (`<pad>`)
recommended inference: vLLM >= 1.12.0
Transformers requirement: 5.0.0rc0 or main plus mistral-common >= 1.8.6
```

Comparison to current Qwen baseline:

```text
Qwen2.5-Coder-7B:
- strong coder-specialized baseline
- pipeline already validated with PP+ZeRO-1
- native context 32k
- Qwen-specific PP trainer/export scripts already exist

Ministral-3-8B-Base-2512:
- 256k long-context native target via YaRN config
- base model, good for full-model post-training
- Apache-2.0
- 8B scale is realistic for 8 x 4090
- not coder-specialized; code/agent ability must be measured
- current Qwen PP trainer cannot be reused directly because architecture differs
- likely needs a separate environment because current stack is Transformers 4.57 / vLLM 0.11, while the model card requests Transformers 5 / vLLM >= 1.12
```

Planned bake-off before switching training base:

1. Download full weights from ModelScope to `checkpoints/Ministral-3-8B-Base-2512`. Done: local checkpoint is ~34GB and includes both `consolidated.safetensors` and 4 HF safetensor shards.
2. Create a separate `slm-coder-ministral3` environment or otherwise avoid breaking the Qwen environment. Required: current `slm-coder-qwen3` has Transformers 4.57.1, vLLM 0.11.0, mistral-common 1.8.5. Tokenizer loads with `eos_token_id=2`, `pad_token_id=11`, but `AutoConfig.from_pretrained` fails with `KeyError: 'ministral3'`; the model card asks for Transformers 5.0.0rc0/main and mistral-common >= 1.8.6.
3. Validate text-only load/generate with official tokenizer backend.
4. Run generation artifact eval, AgentBench-v0, and long-context smoke at 32k/64k/128k/256k.
5. If code-agent quality is acceptable and 128k/256k behavior is stable, adapt full-model training to Ministral3.
## Base model decision: Qwen3.5-9B-Base

Decision update: use `Qwen/Qwen3.5-9B-Base` as the next main base candidate instead of Ministral3. Keep Qwen2.5-Coder-7B as the validated pipeline baseline, but switch the long-context candidate path back to Qwen because Qwen3.5 matches the existing chat/control-token ecosystem and has stronger expected agent/coding alignment.

ModelScope metadata and full checkpoint download succeeded:

```text
checkpoint: checkpoints/Qwen3.5-9B-Base
size: ~19GB
files: 4 safetensor shards plus config/tokenizer metadata
license: Apache-2.0
type: pre-trained/base model for fine-tuning, ICL experiments, research/development
architecture: Qwen3_5ForConditionalGeneration
model_type: qwen3_5
text model_type: qwen3_5_text
language model size: 9B
hidden_size: 4096
layers: 32
vocab_size: 248320
context: 262,144 native, extensible up to 1,010,000 tokens
attention: hybrid linear attention + full attention; full attention interval = 4
rope_theta: 10,000,000
eos_token_id: 248044 (`<|endoftext|>`)
chat end token: 248046 (`<|im_end|>`)
```

Environment:

```text
env: slm-coder-qwen35
python: 3.11
torch: 2.8.0+cu128
transformers: 5.10.0.dev0 from Hugging Face main
accelerate: 1.13.0
numpy: 2.4.6
```

Compatibility results:

```text
AutoConfig loads: Qwen3_5Config, qwen3_5 / qwen3_5_text, max_position_embeddings=262144
AutoTokenizer loads: Qwen2Tokenizer, eos_token_id=248044, pad_token_id=248044, <|im_end|>=248046
AutoModelForCausalLM text-generation smoke loads and generates on cuda:0
```

Smoke generation output for prompt `The answer to 2+2 is`:

```text
input_tokens: 8
generated_tokens: 64
output starts: " 4. This is a fundamental arithmetic fact..."
```

Important note: initial heredoc-based `conda run ... python - <<'PY'` smoke commands produced empty output because the script body was not passed as intended. Writing a temporary Python script and running it via `conda run -n slm-coder-qwen35 python /tmp/qwen35_smoke.py` works.

Next validation steps:

1. Adapt generation/eval scripts to work cleanly under `slm-coder-qwen35` with Qwen3.5's EOS and tokenizer.
2. Run generation artifact eval on 20 prompts.
3. Run AgentBench-v0 against Qwen3.5 base.
4. Run long-context smoke at 32k/64k/128k/256k.
5. If evals are strong, plan full-model post-training for Qwen3.5; Qwen2-specific PP trainer will still need architecture adaptation because Qwen3.5 uses hybrid linear/full attention and different model classes.

## Qwen3.5-9B-Base bake-off partial results

Script fixes made before eval:

```text
scripts/run_long_context_smoke.py: prompt budget now reads model.config/text_config.max_position_embeddings before tokenizer.model_max_length, so Qwen3.5 uses its 262,144-token config instead of a 32k fallback.
scripts/run_agentbench_v0.py: added missing --raw-eos flag because generation already supports Qwen chat EOS via <|im_end|>.
```

AgentBench-v0 result:

```text
model: checkpoints/Qwen3.5-9B-Base
env: slm-coder-qwen35
tasks: 6
passed: 4
patch_parse_failures: 2
length_diagnostics.hit_max_new_tokens: 3  # profile-only, not a failure by itself
artifact_failures: repeated_answer_sentence=2
by_family:
- debug_fix: 1/2
- repo_read: 1/1
- single_file_edit: 0/1
- test_repair: 2/2
```

Interpretation: raw base Qwen3.5 is usable but weaker than the Qwen2.5-Coder clean500 post-trained baseline on this toy AgentBench-v0 slice (Qwen2.5 clean500: 6/6). The main observed task issue is instruction/format discipline: two code/patch tasks did not produce a parseable fenced code block. AgentBench-v0 is a lightweight rubric/proxy benchmark, not execution-verified task success: 3/6 hit `max_new_tokens`, 2/6 failed patch parsing, 3/6 had mismatched think tags after rescoring, 2/6 repeated answer sentences, and at least one counted pass was truncated. This does not rule out Qwen3.5 as a base; it means post-training data should emphasize code-agent patch formatting, well-formed reasoning tags, and concise final-answer structure.

Long-context preflight:

```text
command: 32k, task-set=both, max_new_tokens=512, single CUDA_VISIBLE_DEVICES=1
result: failed during first generation prefill with torch.OutOfMemoryError
memory at failure: GPU process used ~23.44GiB / 23.52GiB; PyTorch allocated ~22.96GiB
stack: qwen3_5 linear_attn torch_chunk_gated_delta_rule fallback path
warning: fast path unavailable; missing flash-linear-attention and/or causal-conv1d
```

Interpretation: this is not a model context-limit failure; config loading reports 262,144 max positions. It is a runtime/kernel issue on a single 24GB 4090 when Transformers falls back to the torch implementation for Qwen3.5 hybrid linear attention. Before meaningful 32k/64k/128k/256k eval, install the recommended fast-path dependencies or use an optimized runtime/multi-GPU inference setup. Generation artifact sanity:

```text
full eval20 command: stopped after ~45 minutes because Qwen3.5 Transformers torch fallback was too slow on single GPU for 20 x 768-token generations. The original eval20 markdown is a non-result/empty artifact and should not be cited. A fast-path eval20 rerun with max_new_tokens=256 was also stopped after ~22 minutes with no flushed output; treat eval20 as unresolved for this bake-off. Usable evidence is eval3 sanity, AgentBench-v0, and long-context smoke.
small sanity command: limit=3, max_new_tokens=256, single GPU
outputs: 3
has_file_sep: 0
unclosed_think: 0
mismatched_think: 1
multiple_think_blocks: 0
assistant_after_answer: 0
repeated_answer_sentence: 0
think_tokenish: all 0
answer_tokenish: min=8, p50=188, max=198
```

The mismatched case is an isolated closing `</think>` at the end of the answer without a preceding `<think>`. `scripts/eval_generation_artifacts.py` now tracks `mismatched_think = think_open != think_close`; `scripts/run_agentbench_v0.py` and `scripts/run_long_context_smoke.py` include that artifact key in summaries.

Updated AgentBench-v0 artifact summary after rescoring with `mismatched_think`:

```text
tasks: 6
passed: 4
patch_parse_failures: 2
artifact_failures:
- mismatched_think: 3
- repeated_answer_sentence: 2
```

Operational conclusion: fast path is now required and available for Qwen3.5 eval. `flash-linear-attention==0.5.0` installed cleanly. `causal-conv1d==1.6.2.post1` needed a patched local source build because the official wheel download was unreliable and the package hard-coded many CUDA architectures. Working recipe:

```text
conda install -n slm-coder-qwen35 -c nvidia -y cuda-nvcc=12.8.93 cuda-cudart-dev=12.8 cuda-cccl=12.8
python -m pip download --no-binary causal-conv1d --no-deps causal-conv1d==1.6.2.post1 -d /tmp/causal-conv1d-build
tar xzf /tmp/causal-conv1d-build/causal_conv1d-1.6.2.post1.tar.gz
patch setup.py CUDA cc_flag gencode list to only:
  -gencode arch=compute_89,code=sm_89
CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=16 conda run -n slm-coder-qwen35 python -m pip install --no-build-isolation --no-cache-dir .
conda run -n slm-coder-qwen35 python -m pip install flash-linear-attention==0.5.0
```

Validation:

```text
import causal_conv1d, causal_conv1d_cuda: OK
Qwen3.5 short generate fast-path warning count: 0
```

Fast-path 32k long-context smoke:

```text
model: checkpoints/Qwen3.5-9B-Base
env: slm-coder-qwen35
runtime: single RTX 4090, CUDA_VISIBLE_DEVICES=0
length: 32768
task-set: both
max_new_tokens: 256
cases: 2
success: 1/2
needle: 1/1
repo_context: 0/1
artifact_failures: none
seconds: min=79.862, max=126.703
peak_memory_gb: 21.992
generated_tokens: both hit 256  # profile-only
```

Interpretation: enabling FLA + causal-conv1d resolves the previous single-card 32k OOM and removes the Qwen3.5 fast-path warning. Single-card 32k is close to the 4090 memory limit (~22GB allocated peak), so 64k+ should be profiled carefully and may require multi-GPU inference even with fast path.

64k single-card fast-path preflight:

```text
length: 65536
runtime: single RTX 4090, CUDA_VISIBLE_DEVICES=0
result: failed with torch.OutOfMemoryError in FLA chunk_gated_delta_rule_fwd_h
allocation at failure: requested 1024 MiB; process used ~23.46 GiB / 23.52 GiB
```

Interpretation: 64k exceeds single-card 4090 memory even with Qwen3.5 fast path, so 64k/128k/256k smoke should use multi-GPU inference or lower generation/cache settings.

64k 8-GPU fast-path smoke after prompt-construction optimization:

```text
runtime: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 with device_map=auto
length: requested 65536; actual prompt tokens ~64459-64462 before later fill-margin adjustment
cases: 2
success: 2/2
needle: 1/1
repo_context: 1/1
artifact_failures: mismatched_think=2
seconds: min=77.268, max=112.508
generated_tokens: min=144, max=256
```

Operational note: the first 64k 8-GPU run appeared stuck for ~30 minutes because prompt construction was O(N^2): the runner appended one filler paragraph at a time and retokenized the whole prompt. `scripts/run_long_context_smoke.py` now estimates filler repeats and trims with binary search, reducing 64k prompt construction to about 4 seconds. It also records multi-GPU peak memory as per-device max and sum rather than only `cuda:0`.

128k 8-GPU fast-path smoke:

```text
runtime: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 with device_map=auto
length: 131072 prompt tokens
cases: 2
success: 2/2
needle: 1/1
repo_context: 1/1
artifact_failures: mismatched_think=2
seconds: min=125.901, max=162.297
generated_tokens: min=151, max=256
peak_memory_gb per-device max: 20.04
peak_memory_sum_gb: 132.509
```

Interpretation: 128k is feasible on 8 x RTX 4090 with Qwen3.5 fast path enabled, with per-device memory still below 24GB but limited headroom. Persistent artifact issue remains mismatched/stray `</think>` even when task success is high.

256k 8-GPU fast-path preflight:

```text
runtime: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 with device_map=auto
length: 262144
result: failed with torch.OutOfMemoryError during FLA chunk_gated_delta_rule prefill
allocation at failure: requested ~1016 MiB on GPU 1; process used ~22.86 GiB / 23.52 GiB
stack: fla.ops.gated_delta_rule.chunk_fwd chunk_gated_delta_rule_fwd_intra allocating A = torch.zeros(B, T, HV, BT, ...)
```

Interpretation: this is a memory/runtime ceiling on 8 x 24GB for this Transformers+Accelerate inference path, not a model config context-limit failure. Native 256k is supported by config, but this runtime cannot prefill 256k on 8 x 4090 with the current device map and max_new_tokens=256. A 192k follow-up probe also failed with OOM in FLA prefill (`chunk_delta_h.py`, requested 3.00 GiB on GPU 1 with ~1.80 GiB free). A 160k probe also failed with OOM in FLA prefill (`chunk_o.py`, requested 1.25 GiB on GPU 1 with ~1.20 GiB free). A 144k probe passed but is close to the memory limit.

144k 8-GPU fast-path smoke:

```text
runtime: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 with device_map=auto
length: 147456 prompt tokens
cases: 2
success: 2/2
needle: 1/1
repo_context: 1/1
artifact_failures: mismatched_think=1
seconds: min=130.836, max=166.796
generated_tokens: min=151, max=256
peak_memory_gb per-device max: 22.242
peak_memory_sum_gb: 146.977
```

Long-context conclusion for Qwen3.5-9B-Base on this runtime:

```text
32k single RTX 4090: pass, peak ~21.99GB
64k single RTX 4090: OOM
64k 8 x RTX 4090: pass, 2/2
128k 8 x RTX 4090: pass, 2/2, per-device peak ~20.04GB
144k 8 x RTX 4090: pass, 2/2, per-device peak ~22.24GB
160k 8 x RTX 4090: OOM
192k 8 x RTX 4090: OOM
256k 8 x RTX 4090: OOM
```

Practical smoke ceiling is therefore about 144k for `transformers==5.10.0.dev0` + Accelerate `device_map=auto` + FLA/causal-conv1d on 8 x 24GB 4090. The model config supports 262k, but this local inference stack does not reach native 256k without a more memory-efficient runtime, different device mapping, lower cache/generation settings, or additional offload/parallelism. Persistent quality artifact across long-context runs: stray/mismatched `</think>`.

## Qwen3.5 full-model training adaptation notes

A workflow audit of the existing Qwen2 PP+ZeRO1 trainer/exporter found that Qwen3.5 adaptation must be treated as a new architecture, not a model-path swap.

Key corrections:

```text
Existing Qwen2 trainer assumptions:
- imports Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding, create_causal_mask
- assumes homogeneous full-attention decoder layers
- assumes HF language weights under model.embed_tokens, model.layers.N, model.norm, lm_head
- exporter hard-codes final PP output layer as 29 for the 28-layer Qwen2.5 model

Qwen3.5 local checkpoint realities:
- top-level architecture: Qwen3_5ForConditionalGeneration, not a plain text-only CausalLM
- language config is nested under text_config
- text_config.num_hidden_layers = 32
- text_config.layer_types mixes linear_attention and full_attention, roughly three linear layers then one full-attention layer
- text weights are under model.language_model.*:
  - model.language_model.embed_tokens.weight
  - model.language_model.layers.{i}.*
  - model.language_model.norm.weight
  - lm_head.weight remains top-level
- checkpoint also contains model.visual.* and mtp.* tensors plus multimodal processor metadata
```

Implication: a Qwen3.5 PP trainer should likely be a new `training/pp_qwen35_full_zero1.py` that explicitly trains the **text language model submodule** only. It should instantiate upstream Qwen3.5 text decoder layers from the matching Transformers source, preserve `text_config.layer_types`, and not decompose linear-attention internals. It must mirror the upstream text forward for masks, RoPE/M-RoPE, cache_position, and layer call arguments; blindly reusing Qwen2 `create_causal_mask` / `Qwen2RotaryEmbedding` is unsafe.

Exporter decision is required before implementation:

1. **Text-only export**: rewrite config/model type to a compatible text-only CausalLM artifact and export only language weights under text-style prefixes. This is simpler for code-agent SFT but must not pretend to be the original multimodal `Qwen3_5ForConditionalGeneration` artifact.
2. **Full conditional-generation export with pass-through**: replace trained `model.language_model.*` and `lm_head.weight` tensors, while copying unchanged `model.visual.*`, `mtp.*`, and processor/config metadata from the base checkpoint. This preserves original load semantics but requires explicit pass-through handling in the exporter.

The first implementation step should not be full distributed training. Do preflight scripts first:

```text
1. Inspect the exact upstream Qwen3.5 text class names in the installed Transformers source.
2. Load top-level config and derive the effective text config.
3. Instantiate one linear_attention layer (e.g. layer 0) and one full_attention layer (e.g. layer 3).
4. Compare their state_dict suffixes against model.language_model.layers.0.* and model.language_model.layers.3.* in model.safetensors.index.json.
5. Do a zero-step load/save/export roundtrip before any paid training run.
```

Preflight status:

```text
script: scripts/inspect_qwen35_text_stack.py
no-load output: notes/qwen35_text_stack_preflight_noload.json
full output: notes/qwen35_text_stack_preflight_full.json
status: PASS

AutoModelForCausalLM class: Qwen3_5ForCausalLM
root text model class: Qwen3_5TextModel
root children: embed_tokens, layers, norm, rotary_emb
loaded module prefix: model.*
checkpoint text prefix: model.language_model.*

layer 0:
- class: Qwen3_5DecoderLayer
- type: linear_attention
- children: linear_attn, mlp, input_layernorm, post_attention_layernorm
- checkpoint prefix: model.language_model.layers.0.
- state suffix count: 14
- checkpoint suffix count: 14
- missing/extra/shape mismatches: none

layer 3:
- class: Qwen3_5DecoderLayer
- type: full_attention
- children: self_attn, mlp, input_layernorm, post_attention_layernorm
- checkpoint prefix: model.language_model.layers.3.
- state suffix count: 11
- checkpoint suffix count: 11
- missing/extra/shape mismatches: none
```

Important implementation implication: `AutoModelForCausalLM` already exposes a natural text-only `Qwen3_5ForCausalLM` / `Qwen3_5TextModel` view. The checkpoint index uses full-wrapper keys (`model.language_model.*`), but the loaded text-only module uses `model.*`; suffixes match exactly for both linear-attention and full-attention decoder layers. Therefore the first trainer/exporter should target a text-only CausalLM artifact. Export should rewrite from PP text stages into a text-only HF layout (`model.embed_tokens`, `model.layers.*`, `model.norm`, `lm_head`) rather than preserving the original full conditional-generation index with visual/MTP tensors. A full-wrapper pass-through exporter can be added later if multimodal compatibility becomes necessary.

Training route note: PP+ZeRO1 remains the best currently validated 8-GPU full-model route in this repo, but the remembered project preference is still sharded full-model post-training over LoRA/QLoRA/DDP. For Qwen3.5, decide after a one-step PP smoke and a key-mapping/export roundtrip whether PP+ZeRO1 remains the main path or whether FSDP2/other sharded full-model training is a better long-context route.

## Qwen3.5 text-only PP+ZeRO1 smoke/export result

Validated the Qwen3.5 text-only PP path through one smoke train step, DeepSpeed checkpoint save, text-only HF export, and HF load/generation.

```text
training log: logs/qwen35_9b_text_pp_zero1_smoke_sgd.log
export log: logs/qwen35_9b_text_pp_zero1_smoke_sgd_export.log
trainer: training/pp_qwen35_text_full_zero1.py
exporter: scripts/export_pp_qwen35_text_to_hf.py
base checkpoint: checkpoints/Qwen3.5-9B-Base
PP topology: input=0 decoder=1..32 output=33 across 8 stages
model view: Qwen3.5 text-only CausalLM, source keys from model.language_model.*
layers: 32 total = 24 linear_attention + 8 full_attention
dataset: 1955 usable samples, 1838 overlength dropped from 3793 total
optimizer: SGD smoke mode with DeepSpeed zero_allow_untested_optimizer
max_steps: 1
result: step 1/1 completed, loss=1.1172, iter time=68.186s, elapsed=68.2s
training wall clock: 176.2s total, 176.23s/step
checkpoint: outputs/qwen35_9b_text_pp_zero1_smoke_sgd tag=step1_final
```

Exported HF artifact:

```text
artifact: outputs/qwen35_9b_text_pp_zero1_smoke_sgd_hf
safetensor shards: 4
shard tensor counts: 14, 53, 58, 302
export tensor count: 427
export metadata total_size: 17,907,606,528 bytes
safetensor file-size sum: 17,907,655,856 bytes
config architecture: Qwen3_5ForCausalLM
config model_type: qwen3_5_text
config layers/hidden/vocab: 32 / 4096 / 248320
index layout: text-only HF keys such as lm_head.weight, model.embed_tokens.weight, model.layers.*, model.norm.weight
excluded by design: no model.visual.* or mtp.* keys in the exported index
```

HF load/generation verification used `outputs/qwen35_9b_text_pp_zero1_smoke_sgd_hf` with `AutoTokenizer` and `AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)`. It loaded all 427 tensors as `Qwen3_5ForCausalLM`; a forward pass on `def add(a, b):` produced logits shape `(1, 6, 248320)` and all-finite logits. Greedy `max_new_tokens=8` generation output:

```text
def add(a, b):
    return a + b

def
```

Interpretation: the PP stage construction, base weight load, forward/backward schedule, checkpoint write, text-only key remap, HF config/index, and minimal inference path are now smoke-validated. This is plumbing validation only: the successful run used SGD with `lr=0.0` to avoid Adam moment memory, so it does not demonstrate meaningful training quality. Earlier failed attempts remain useful optimizer/runtime notes:

```text
logs/qwen35_9b_text_pp_zero1_smoke.log
- loaded HF safetensors into 8-way PP stages and reached max_steps=1 training start
- then NCCL watchdog reported stuck collectives after ~480s, so no completed step/checkpoint from this run

logs/qwen35_9b_text_pp_zero1_smoke_fixed.log
- fixed topology/model load still reached weight loading and dataset setup
- DeepSpeed FusedAdam extension build failed because CUDA headers were incomplete in the env:
  fatal error: cusparse.h: No such file or directory

logs/qwen35_9b_text_pp_zero1_smoke_fixed_adamw.log
- torch AdamW avoided the FusedAdam compile path but OOMed at the first step on 24GB 4090s
- ranks reported ~4.0-4.6 GiB allocation failures with ~19-22 GiB already in use
```

Before real Qwen3.5 post-training, fix the optimizer strategy/toolchain and rerun a short nonzero-LR job plus generation/eval sanity checks from the exported HF artifact.

Follow-up update-proof smoke:

```text
lr=1e-7 one-step SGD smoke:
- log: logs/qwen35_9b_text_pp_zero1_smoke_sgd_lr1e7.log
- checkpoint: outputs/qwen35_9b_text_pp_zero1_smoke_sgd_lr1e7 tag=step1_final
- completed step 1/1 with loss=1.1172, but tensor deltas were too small for a convincing update proof
- delta vs lr=0.0 smoke: lm_head nonzero=1242 / 1,017,118,720, max_abs_delta≈9e-14; embed and layer norm remained exact-zero

lr=1e-2 five-step SGD smoke:
- log: logs/qwen35_9b_text_pp_zero1_sgd_lr1e2_steps5.log
- completed step 1/5, then failed on the next optimizer step in DeepSpeed ZeRO grad-norm calculation
- OOM site: torch.linalg.vector_norm(g.data.double()) inside deepspeed/runtime/zero/stage_1_and_2.py
- ranks 0/7 attempted ~7.58 GiB double grad-norm allocation with ~17.5-18.0 GiB already in use

lr=1e-2 one-step SGD smoke:
- log: logs/qwen35_9b_text_pp_zero1_sgd_lr1e2_step1.log
- checkpoint: outputs/qwen35_9b_text_pp_zero1_sgd_lr1e2_step1 tag=step1_final
- completed step 1/1, loss=1.1172, iter time=68.408s, training wall clock=169.4s
- tensor deltas vs base checkpoint are finite and bf16-visible:
  - model.language_model.embed_tokens.weight: nonzero=15027, max_abs_delta=3.0518e-05
  - layer0 input_layernorm.weight: nonzero=4, max_abs_delta=4.7684e-07
  - layer0 linear_attn.in_proj_qkv.weight: nonzero=18943, max_abs_delta=3.0518e-05
  - layer0 linear_attn.out_proj.weight: nonzero=43202, max_abs_delta=1.0681e-04
  - layer0 mlp.gate_proj.weight: nonzero=44265, max_abs_delta=1.5259e-05
  - lm_head.weight: nonzero=13674, max_abs_delta=1.2207e-04
- exported artifact: outputs/qwen35_9b_text_pp_zero1_sgd_lr1e2_step1_hf
- export log: logs/qwen35_9b_text_pp_zero1_sgd_lr1e2_step1_export.log
- export result: 4 safetensor shards, 427 tensors, total_size=17,907,606,528 bytes
- HF roundtrip: AutoModelForCausalLM loads as Qwen3_5ForCausalLM, logits shape=(1, 6, 248320), finite=True, short greedy generation matches the plumbing smoke format
```

Interpretation: the PP trainer now has a true low-memory update proof, not just lr=0 serialization. This still does not solve real post-training: multi-step SGD can OOM in ZeRO grad-norm double conversion, torch AdamW OOMs on Adam moment state, and FusedAdam needs a working CUDA header/toolchain path.

2026-05-30 optimizer stabilization follow-up:

```text
No-clip SGD 5-step control:
- log: logs/qwen35_9b_text_pp_zero1_sgd_lr1e2_steps5_noclip.log
- command mode: OPTIMIZER=sgd, LEARNING_RATE=1e-2, MAX_STEPS=5, SAVE_FINAL=0, DISABLE_GRADIENT_CLIPPING=1, DIAGNOSE_TRAINABLE_PARAMS=1
- runtime config mutation worked: DeepSpeed gradient clipping disabled at runtime; SGD used as client optimizer with zero_allow_untested_optimizer=true
- completed 5/5 finite-loss steps:
  step 1 loss=1.1172, elapsed=69.1s
  step 2 loss=1.1250, elapsed=70.7s
  step 3 loss=1.7734, elapsed=72.1s
  step 4 loss=6.5312, elapsed=73.7s
  step 5 loss=9.3125, elapsed=75.1s
- Training complete: 5 steps in 75.1s (15.02s/step)
```

Interpretation: the previous multi-step SGD OOM was not a fundamental PP training-loop failure. It came from DeepSpeed ZeRO gradient clipping/global-grad-norm behavior, specifically the large temporary double-precision norm allocation. Disabling clipping is enough for the low-memory SGD control to proceed.

```text
Frozen-vocab FusedAdam no-clip smoke:
- log: logs/qwen35_9b_text_pp_zero1_fusedadam_freeze_vocab_noclip_steps2.log
- output dir: outputs/qwen35_9b_text_pp_zero1_fusedadam_freeze_vocab_noclip_steps2
- command mode: OPTIMIZER=fused_adam, LEARNING_RATE=5e-6, MAX_STEPS=2, MAX_LENGTH=512, SAVE_FINAL=0, FREEZE_EMBED_LM_HEAD=1, DISABLE_GRADIENT_CLIPPING=1, DIAGNOSE_TRAINABLE_PARAMS=1
- FusedAdam toolchain/JIT path was no longer the blocker; optimizer started and completed the first train_batch log line
- endpoint freezing worked:
  rank 0 params: total=1,235,525,824 trainable=218,407,104 frozen=1,017,118,720 newly_frozen=1,017,118,720
  rank 7 params: total=1,226,846,720 trainable=209,728,000 frozen=1,017,118,720 newly_frozen=1,017,118,720
- non-endpoint ranks still each owned about 1.07B-1.08B trainable decoder parameters:
  rank 1 trainable=1,083,352,320
  rank 2 trainable=1,083,352,320
  rank 3 trainable=1,074,669,120
  rank 4 trainable=1,083,352,320
  rank 5 trainable=1,083,352,320
  rank 6 trainable=1,083,352,320
- reached:
  optimizer: fused_adam
  DeepSpeed gradient clipping disabled at runtime
  Starting training: max_steps=2
  steps: 1 loss: 1.1172 iter time (s): 72.595 samples/sec: 0.014
  step 1/2 loss=1.1172 elapsed=72.6s
- then failed during the optimizer step for the next train_batch with CUDA OOM on decoder-heavy non-endpoint ranks:
  deepspeed/runtime/zero/stage_1_and_2.py, line 2184, in step
      int(self.partition_size[i])).to(self.single_partition_of_fp32_groups[i].dtype)
  torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.04 GiB (rank 2)
  torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB (rank 3)
  torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.04 GiB (rank 4)
- torchrun/elastic reported ChildFailedError with root cause rank 2 exitcode=1, and conda run reported the trainer command failed
```

Interpretation: freezing `embed_tokens` and `lm_head` removes the endpoint vocab Adam-state problem, and disabling clipping removes the double-norm temporary allocation, but PP+ZeRO1 with data-parallel size 1 still does not shard optimizer/FP32 state across pipeline stages. The decoder-heavy stages retain roughly 1.08B trainable parameters each, so FusedAdam still needs another ~4 GiB allocation during ZeRO stage-1/2 optimizer stepping and OOMs on 24GB GPUs. Therefore Qwen3.5-9B text-only PP+ZeRO1 is validated for plumbing, low-memory SGD controls, checkpoint/export/HF roundtrip, and update proof, but it is not a viable real full-rank Adam/FusedAdam training route on the current 8x24GB setup without additional sharding/offload.

Operational note: the background task notification for the frozen-vocab FusedAdam smoke reported exit code 0 even though the trainer failed. The likely cause is running a failing training command through `tee` without preserving the upstream exit status. Future long-running training commands that pipe to logs should use a pipefail wrapper, for example:

```bash
bash -o pipefail -c '... 2>&1 | tee logs/file.log'
```

Next architectural branch: stop PP+ZeRO1 Adam retries unless a new memory-reduction strategy is introduced. Plan a Qwen3.5 text-only sharded/offloaded path instead, most likely ZeRO-3, FSDP2, CPU optimizer offload, or another topology that shards optimizer state beyond pipeline-local ownership.

2026-05-30 FSDP2 feasibility follow-up:

Implementation changes for the FSDP2 smoke path:

```text
training/configs/fsdp2_qwen35_text.json
- new Qwen3.5 text FSDP2 config
- fsdp_version=2
- fsdp_transformer_layer_cls_to_wrap=["Qwen3_5DecoderLayer"]
- fsdp_offload_params=false
- fsdp_use_orig_params=true
- activation_checkpointing=false, so training/sft_lora.py uses standard non-reentrant gradient checkpointing

training/run_qwen35_9b_text_full_fsdp2_8gpu_smoke.sh
- new launcher around training/sft_lora.py
- default model: checkpoints/Qwen3.5-9B-Base
- default train file: data/processed/qwen_sft_reasoning_train_full.jsonl
- default MAX_LENGTH=512, MAX_STEPS=1, LEARNING_RATE=1e-6
- uses conda env slm-coder-qwen35
- uses --train-mode full, --bf16, --fsdp "full_shard auto_wrap", --no-eval, --no-save, --no-final-save
- REPORT_TO=none by default so the qwen35 env does not require tensorboard

training/sft_lora.py
- PEFT imports are now lazy, so full-model FSDP2 does not require peft in the qwen35 env
- added --report-to, with 'none' disabling Trainer reporting callbacks
- message encoding now falls back to role-prefixed text if the Qwen3.5 chat template rejects a row or prefix with errors such as 'No user query found in messages'
```

Static/model checks:

```text
conda run -n slm-coder-qwen35 python -m py_compile training/sft_lora.py training/pp_qwen35_text_full_zero1.py
bash -n training/run_qwen35_9b_text_full_fsdp2_8gpu_smoke.sh

Qwen3.5 config introspection:
- config_class: Qwen3_5Config
- model_type: qwen3_5
- architectures: ['Qwen3_5ForConditionalGeneration']
- text_config_class: Qwen3_5TextConfig
- text_num_hidden_layers: 32
- text_hidden_size: 4096
- text_vocab_size: 248320

Meta-device AutoModelForCausalLM load:
- model_class: Qwen3_5ForCausalLM
- core_class: Qwen3_5TextModel
- layers: ModuleList, 32
- layer0_class: Qwen3_5DecoderLayer
```

FSDP2 smoke/ramp results:

```text
512 / 1-step smoke:
- log: logs/qwen35_9b_text_full_fsdp2_512_step1_smoke.log
- output dir: outputs/qwen35_9b_text_full_fsdp2_512_step1_smoke
- command: MAX_LENGTH=512 MAX_STEPS=1, pipefail + tee
- trainable params: 8,953,803,264 / 8,953,803,264 (100%)
- train rows: kept=1955 total=3793 dropped_overlength=1838
- completed 1/1 optimizer step
- loss=0.7334, grad_norm=5.688, learning_rate=1e-6
- train_runtime=70.61s, train_samples_per_second=0.113, train_steps_per_second=0.014

1024 / 3-step ramp:
- log: logs/qwen35_9b_text_full_fsdp2_1024_steps3_smoke.log
- output dir: outputs/qwen35_9b_text_full_fsdp2_1024_steps3_smoke
- train rows: kept=2996 total=3793 dropped_overlength=797
- completed 3/3 optimizer steps
- step losses: 1.097, 0.7261, 0.7223
- grad_norms: 4.406, 3.516, 2.844
- train_runtime=161.5s, train_samples_per_second=0.149, train_steps_per_second=0.019, train_loss=0.8486

2048 / 3-step ramp:
- log: logs/qwen35_9b_text_full_fsdp2_2048_steps3_smoke.log
- output dir: outputs/qwen35_9b_text_full_fsdp2_2048_steps3_smoke
- train rows: kept=3468 total=3793 dropped_overlength=325
- completed 3/3 optimizer steps
- step losses: 0.8372, 0.8134, 1.071
- grad_norms: 3.969, 2.672, 2.969
- train_runtime=171.7s, train_samples_per_second=0.140, train_steps_per_second=0.017, train_loss=0.9073

4096 / 2-step ramp:
- log: logs/qwen35_9b_text_full_fsdp2_4096_steps2_smoke.log
- output dir: outputs/qwen35_9b_text_full_fsdp2_4096_steps2_smoke
- train rows: kept=3762 total=3793 dropped_overlength=31
- completed 2/2 optimizer steps
- step losses: 0.9731, 1.084
- grad_norms: 2.344, 2.016
- train_runtime=278.3s, train_samples_per_second=0.057, train_steps_per_second=0.007, train_loss=1.029
```

Interpretation: Qwen3.5-9B text-only full-model FSDP2 is feasible on the 8x24GB setup at least through 4096 context for short Adam-style optimizer-step smokes, without CPU offload and without FSDP activation checkpointing. This is much slower than the Qwen2.5 7B PP+ZeRO1 path, but unlike Qwen3.5 PP+ZeRO1 FusedAdam it actually shards enough optimizer/model state to complete real full-rank optimizer steps. The next validation should be a longer no-save stability run at 4096 context, then a small native Trainer/FSDP save/load smoke before using this as the Qwen3.5 main training route.

2026-05-31 Qwen3.5-4B FSDP2 follow-up:

The 9B FSDP2 path can complete short 4096-context smokes, but the longer 4096 no-save stability run later hit a real memory ceiling around step 14 during backward on a longer sample. To test whether model size is the practical limiter for long-sequence SFT on 8x24GB, switched the same text-only FSDP2 path to `Qwen/Qwen3.5-4B`.

Checkpoint download notes:

```text
checkpoint: checkpoints/Qwen3.5-4B
source: Qwen/Qwen3.5-4B via hf-mirror.com
files:
- model.safetensors-00001-of-00002.safetensors: 5,329,398,688 bytes
- model.safetensors-00002-of-00002.safetensors: 3,990,429,408 bytes
- model.safetensors.index.json: 738 tensors, metadata total_size=9,319,737,856
verification:
- both safetensors headers parsed successfully
- index tensors=738, file tensors=738, missing=0, extra=0
```

The mirror connection was unreliable for large files through `hf download` / Python `hf_hub_download` / one-shot `curl`, repeatedly failing with SSL record-layer or timeout errors. A looped `wget -c` resume strategy completed both shards and avoided concurrent per-rank downloads.

4B config/model introspection:

```text
config_class: Qwen3_5Config
text_config_class: Qwen3_5TextConfig
architectures: ['Qwen3_5ForConditionalGeneration']
text_num_hidden_layers: 32
text_hidden_size: 2560
text_vocab_size: 248320
FSDP wrap class: Qwen3_5DecoderLayer, same as the 9B text-only config
```

Static checks:

```text
conda run -n slm-coder-qwen35 python -m py_compile training/sft_full.py
bash -n training/run_qwen35_9b_text_full_fsdp2_8gpu_smoke.sh
```

4B FSDP2 smoke/stability results:

```text
512 / 1-step smoke:
- command: MODEL=checkpoints/Qwen3.5-4B MAX_LENGTH=512 MAX_STEPS=1 OUTPUT_DIR=outputs/qwen35_4b_text_full_fsdp2_512_step1_smoke bash training/run_qwen35_9b_text_full_fsdp2_8gpu_smoke.sh
- log: logs/qwen35_4b_text_full_fsdp2_512_step1_smoke.log
- GPU monitor: logs/qwen35_4b_text_full_fsdp2_512_step1_smoke_gpu.csv
- trainable params: 4,205,751,296 / 4,205,751,296 (100%)
- train rows: kept=1955 total=3793 dropped_overlength=1838
- completed 1/1 optimizer step
- loss=0.9058, grad_norm=9, learning_rate=1e-6
- train_runtime=45.76s, train_samples_per_second=0.175, train_steps_per_second=0.022
- peak GPU memory from monitor: 12,841 MiB

4096 / 3-step smoke:
- command: MODEL=checkpoints/Qwen3.5-4B MAX_LENGTH=4096 MAX_STEPS=3 OUTPUT_DIR=outputs/qwen35_4b_text_full_fsdp2_4096_step3_smoke bash training/run_qwen35_9b_text_full_fsdp2_8gpu_smoke.sh
- log: logs/qwen35_4b_text_full_fsdp2_4096_step3_smoke.log
- GPU monitor: logs/qwen35_4b_text_full_fsdp2_4096_step3_smoke_gpu.csv
- train rows: kept=3762 total=3793 dropped_overlength=31
- completed 3/3 optimizer steps
- step losses: 1.105, 1.23, 1.272
- grad_norms: 4.25, 4.312, 5.094
- train_runtime=84.06s, train_samples_per_second=0.286, train_steps_per_second=0.036, train_loss=1.202
- peak GPU memory from monitor: 21,020 MiB

4096 / 20-step stability smoke:
- command: MODEL=checkpoints/Qwen3.5-4B MAX_LENGTH=4096 MAX_STEPS=20 OUTPUT_DIR=outputs/qwen35_4b_text_full_fsdp2_4096_step20_smoke bash training/run_qwen35_9b_text_full_fsdp2_8gpu_smoke.sh
- log: logs/qwen35_4b_text_full_fsdp2_4096_step20_smoke.log
- GPU monitor: logs/qwen35_4b_text_full_fsdp2_4096_step20_smoke_gpu.csv
- train rows: kept=3762 total=3793 dropped_overlength=31
- completed 20/20 optimizer steps with no OOM
- step losses: 1.105, 1.229, 1.272, 1.098, 1.126, 1.006, 1.201, 1.242, 0.9795, 0.9202, 1.152, 0.9205, 0.8044, 0.88, 1.257, 0.8975, 1.054, 0.6318, 1.284, 1.129
- grad_norms: 4.25, 4.281, 4.781, 4.656, 4.5, 4.094, 4.25, 9.125, 4.656, 6, 7.969, 4.125, 5.438, 3.891, 4.031, 4.781, 3.484, 5.75, 3.484, 4.25
- train_runtime=457.8s, train_samples_per_second=0.35, train_steps_per_second=0.044, train_loss=1.059
- peak GPU memory from monitor: 21,844 MiB
- per-GPU peak memory: g0=20,379 MiB, g1=18,964 MiB, g2=19,066 MiB, g3=21,364 MiB, g4=21,844 MiB, g5=21,844 MiB, g6=14,986 MiB, g7=21,040 MiB
```

Interpretation: Qwen3.5-4B is the first Qwen3.5 candidate in this repo that completed a 4096-context, full-model, Adam-style FSDP2 stability smoke for 20 optimizer steps on 8x24GB without CPU offload and without FSDP activation checkpointing. It still uses most of the 24GB cards on long samples (~21.8GB peak observed), so there is limited headroom for larger batch size or much longer packed sequences under this exact config. However, compared with 9B, the 4B model appears to make 4096-context full-model SFT practically viable on the current machine. Next recommended validation is a small native Trainer/FSDP save/load smoke, then a longer real training run at 4096 with periodic saves.
