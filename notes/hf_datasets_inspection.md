# Hugging Face Opus Trace Dataset Inspection

## Access

Direct Hugging Face access was slow/hanging in this environment. `hf-mirror.com` works when using `huggingface_hub` with:

```bash
HF_ENDPOINT=https://hf-mirror.com
```

The generic `datasets` streaming inspection was slow, so file-level access through `huggingface_hub` is preferred for now.

## Target datasets

### `Jackrong/Claude-opus-4.6-TraceInversion-9000x`

Files:

```text
.gitattributes
README.md
claude-opus-4.6-traceInversion-9000x.jsonl
```

Sample access succeeded through mirror.

### `Jackrong/Claude-opus-4.7-TraceInversion-5000x`

Files:

```text
.gitattributes
README.md
claude-opus-4.7-traceInversion-5000x.jsonl
```

Sample access succeeded through mirror.

### `angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k`

Files:

```text
.gitattributes
README.md
code_train.jsonl
code_train_no_reasoning.jsonl
full_train.jsonl
full_train_no_reasoning.jsonl
instruct_train.jsonl
instruct_train_no_reasoning.jsonl
roleplay_train.jsonl
roleplay_train_no_reasoning.jsonl
```

Initial sample used `code_train.jsonl` and succeeded through mirror.

### `Roman1111111/claude-opus-4.6-10000x`

Files:

```text
.gitattributes
README.md
opus46_final.jsonl
```

Sample access succeeded through mirror.

## Sample profile summary

Command used:

```bash
conda activate slm-coder-qwen3
python scripts/sample_hf_dataset_file.py <dataset> <file> --mirror --lines 2 --output /tmp/sample.jsonl
python scripts/profile_data.py /tmp/*sample.jsonl
```

Combined 8-line sample profile:

```text
records: 8
common keys:
- messages: 8
- id: 4
- conversations: 4
- input: 4
- inverted_reasoning: 4
- reasoning_bubble: 4
- output: 4
- domain: 4
- meta: 4
- category: 2
- model: 2
- metadata: 2

message roles:
- user: 8
- assistant: 8
- system: 4

explicit categories:
- coding: 2

inferred categories:
- generic_chat_or_qa: 6
- tool_trajectory: 1
- debug_or_test_feedback: 1

text lengths:
- min: 815 chars
- median: 2211 chars
- mean: 2954 chars
- p90: 6009 chars
- p99: 6563 chars
- max: 6563 chars

potential secrets:
- none detected by lightweight regex scan
```

## Initial interpretation

- All sampled files are JSONL.
- All sampled records contain `messages`.
- The two Jackrong TraceInversion datasets appear to include fields like `inverted_reasoning`, `reasoning_bubble`, `input`, `output`, `domain`, and `meta` in sampled rows.
- The `angrygiraffe` dataset has multiple variants; `code_train.jsonl` should be prioritized for Coder experiments.
- The current generic converter should work for `messages`-based training records, but we likely need a source-specific converter to preserve `inverted_reasoning` / `reasoning_bubble` cleanly.

## 4k controlled sample run

Downloaded 1000 lines from each of the four target sources through `hf-mirror.com`:

```text
data/raw/opus46_trace_1k.jsonl
data/raw/opus47_trace_1k.jsonl
data/raw/angry_code_1k.jsonl
data/raw/roman_opus46_1k.jsonl
```

Generated reports:

```text
notes/raw_1k_profile_report.md
notes/canonical_4k_profile_report.md
notes/canonical_4k_clean_profile_report.md
notes/sanity_train_profile_report.md
notes/sanity_eval_profile_report.md
```

Canonical conversion:

```text
data/processed/opus_trace_canonical_4k.jsonl      4000 records
data/processed/opus_trace_canonical_4k.clean.jsonl 3999 records
```

One record was rejected for a suspected OpenAI API key:

```text
data/processed/opus_trace_canonical_4k.rejects.jsonl
```

Clean profile summary:

```text
records: 3999
explicit categories:
- generic_chat_or_qa: 2702
- coding: 879
- reasoning_trace: 170
- math: 121
- tool_trajectory: 106
- debug_fix: 21

text length:
- median: 669 chars
- mean: 2249 chars
- p90: 6585 chars
- p99: 18425 chars
- max: 28185 chars

potential secrets:
- none detected after filtering
```

Sanity split:

```text
data/processed/sanity_train.jsonl 3800 records
data/processed/sanity_eval.jsonl  199 records
```

Train category mix:

```text
generic_chat_or_qa: 2567
coding: 835
reasoning_trace: 162
math: 115
tool_trajectory: 101
debug_fix: 20
```

Eval category mix:

```text
generic_chat_or_qa: 135
coding: 44
reasoning_trace: 8
math: 6
tool_trajectory: 5
debug_fix: 1
```

Recommended next step:

1. Manually inspect 20-50 `sanity_train.jsonl` rows.
2. Decide whether to preserve `inverted_reasoning` / `reasoning_bubble` in a source-specific format.
3. Build a tiny SFT dataset formatter for Qwen chat template.
4. Run a 1.5B LoRA overfit/sanity experiment.

## Compliance caution

Before full training, check each dataset card and license terms. These datasets appear to be distilled from commercial model outputs, so usage rights and redistribution of derived weights may be restricted or unclear.
