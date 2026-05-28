# Data Schema for First Experiments

## Goal

Before training any model, normalize distillation data into a small number of explicit task categories. The first experiments should validate format, tool trajectories, and FIM behavior rather than chase benchmark scores.

## Canonical JSONL record

Each line should be one training or evaluation sample:

```json
{
  "id": "sample-000001",
  "category": "tool_trajectory",
  "source": "opus_distill",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {
      "role": "assistant",
      "content": "...",
      "tool_calls": [
        {
          "name": "read_file",
          "arguments": {"path": "src/example.py"}
        }
      ]
    },
    {"role": "tool", "name": "read_file", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "metadata": {
    "language": "python",
    "repo_task": true,
    "has_tests": true,
    "context_chars": 12000,
    "license": "unknown"
  }
}
```

## Categories

### `tool_trajectory`

Multi-turn Agent traces involving tool calls and observations.

Must preserve:

- system prompt if present;
- user request;
- assistant tool call;
- tool observation;
- final answer or next action.

### `repo_edit`

Repository editing tasks, ideally with diffs or changed files.

Useful signals:

- file paths;
- before/after code;
- patch/diff;
- tests or verification result.

### `debug_fix`

Tasks involving traceback, compiler errors, test failures, lint failures, or runtime logs.

Useful signals:

- original error;
- diagnosis;
- edit;
- verification output.

### `fim`

Fill-in-the-middle samples.

Preferred format:

```json
{
  "id": "fim-000001",
  "category": "fim",
  "source": "derived_from_repo_patch",
  "prefix": "def add(a, b):\n",
  "suffix": "\nprint(add(1, 2))\n",
  "middle": "    return a + b",
  "metadata": {"language": "python", "path": "example.py"}
}
```

Training conversion for Qwen-style FIM should happen later, not in the raw canonical record:

```text
<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}
```

### `format_only`

Small targeted samples for JSON/XML/Markdown/patch correctness.

Use for format reward and Talker experiments.

### `negative_or_repair`

Samples containing failed tool calls, invalid JSON, empty patches, repeated actions, or repaired outputs.

These are useful for DPO/GRPO and explicit failure-mode evaluation.

## Required preprocessing checks

Run `scripts/profile_data.py` first on any raw file.

Check:

- parse errors;
- top-level keys;
- role distribution;
- inferred categories;
- text length distribution;
- potential secrets;
- whether data is ordinary QA or real trajectory data.

## Initial data quality rules

Reject or quarantine samples that:

- contain detected secrets;
- contain private keys or credentials;
- are pure benchmark answers without provenance;
- exceed the intended context window by a large margin;
- have tool calls without corresponding observations;
- have final answers but no useful intermediate trace for Agent training.

## First target split

For the first 1.5B sanity check, create:

```text
data/processed/sanity_train.jsonl   100-1000 samples
data/processed/sanity_eval.jsonl    50-100 samples
```

Suggested mix:

- 40% tool trajectories;
- 25% repo edits / patches;
- 20% debug/test feedback;
- 10% FIM;
- 5% format-only negative/repair samples.
