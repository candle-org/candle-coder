# SLM Coder 研究记录与实操路线

> 目标：构建一个面向代码智能体的 SLM/Coder 模型，优先接入 Claude Code / Codex 类工作流，尽量在特定工程任务上平替 Sonnet。  
> 当前约束：暂不优先考虑推理时计算；第一阶段重点是模型底座、数据、训练与 Agent 格式能力。  
> 硬件：8 × RTX 4090 24GB，4 × RTX 2080 Ti 11GB。  
> 数据现状：暂时没有自有数据；可能使用开源 Claude Opus 蒸馏/轨迹数据。  
> 说明：本文整理自前期讨论。外部项目与论文结论需要在实操前逐项核验，尤其是 Hugging Face/GitHub 页面、论文细节、许可证和数据合规性。

---

## 1. 总体判断

2024-2026 年 SLM 追赶 LLM 的关键不再只是参数规模，而是以下组合：

1. 高质量数据与数据退火：少而精的数据、合成数据、代码/数学/工具轨迹数据，往往比无差别大规模网页语料更重要。
2. 领域蒸馏与专项对齐：Coder SLM 不应追求全能，应优先针对代码、仓库理解、工具调用、编译反馈、FIM 补全和多轮修复对齐。
3. Agent 格式稳定性：Claude Code / Codex 类系统要求模型不仅会写代码，还要稳定遵循工具协议、JSON/XML/Markdown 格式和多轮计划。
4. 长上下文工程能力：跨文件修改、定位、重构、测试修复依赖 16K-64K 以上上下文内的稳定注意力。
5. 架构解耦：Thinker-Talker、MoE、格式专家等路线可能比单纯 SFT 一个 dense 7B 更有研究价值。

最现实的第一阶段路线：

- 用成熟 Coder Base 模型起步，例如 Qwen2.5-Coder-7B-Base / 14B-Base。
- 用 Opus/Claude 轨迹数据做数据清洗、SFT、DPO/GRPO 或格式奖励训练。
- 先跑通一个可接入 Claude Code / Codex 风格网关的最小闭环。
- 再探索 Thinker-Talker + MoE 的架构创新。

---

## 2. 2024-2026 年 SLM 达到 LLM 能力的主要技术路径

### 2.1 高质量数据与数据退火

代表方向：MiniCPM、Phi、Qwen Coder、各类 synthetic data 工作。

核心观点：

- SLM 性能差通常不是因为架构本身不行，而是数据密度不足或数据质量差。
- 对小模型来说，低质量网页语料会严重浪费容量。
- 训练末期加入高质量“黄金数据”进行数据退火，可以显著提升小模型能力。
- 对 Coder 模型而言，高质量数据应包括：
  - 高质量代码仓库片段；
  - README / 文档 / 测试 / 错误日志；
  - 编译器或测试反馈；
  - 多轮代码修复轨迹；
  - 工具调用轨迹；
  - FIM 补全样本。

对我们的启发：

- 不要一开始抓全量 GitHub 低质代码。
- 如果只有 Opus 蒸馏数据，应先做严格筛选和结构化，而不是直接全量灌入。
- 第一批数据宁可 5K-20K 条高质量长轨迹，也不要 50K-500K 条低质量问答。

### 2.2 深度蒸馏与专项对齐

代表方向：Qwen2.5-Coder、Phi、Opus/Qwen 蒸馏模型、Pico 类小模型。

关键点：

- 普通 QA 蒸馏只学到答案表面形式。
- 高价值蒸馏数据应包含：
  - 任务分解；
  - 错误尝试；
  - 自我修正；
  - 工具选择；
  - 观察结果后的下一步动作；
  - 最终 patch / test / verify。
- 对 Agent Coder 来说，轨迹比单轮答案更重要。

对我们的启发：

- 数据优先级：Agent trajectory > compiler/test feedback > multi-file refactor > ordinary code QA。
- 需要将 Opus 蒸馏数据改造成 ChatML / tool-call / FIM / repo-task 等统一格式。

### 2.3 架构创新与计算效率

代表方向：MoE、Mamba/RWKV/混合架构、GQA/MQA、MTP、多头结构、Thinker-Talker。

关键点：

- Dense 7B 的容量上限有限。
- MoE 可以提高总知识容量，同时保持较低激活参数量。
- Thinker-Talker 可以将“理解/规划”和“格式/表达”拆开，减少同一模型同时承担推理和严格格式输出的冲突。
- 对 Coder Agent，格式崩溃是小模型最常见失败点之一，因此格式解耦尤其有价值。

对我们的启发：

- 单纯 SFT Qwen2.5-Coder-7B 是工程 baseline。
- 更有研究价值的路线是：Coder Thinker + Tool/FIM Talker + MoE 专家。

### 2.4 推理时计算与 RL

虽然当前第一阶段先不优先考虑推理时计算，但仍需保留后续接口。

代表方向：R1 类 GRPO、自我反思、Verifier、MCTS、代码执行反馈。

对我们的启发：

- Coder 任务天然有可验证信号：测试是否通过、JSON 是否可解析、patch 是否可应用、lint/typecheck 是否通过。
- 后续可用 GRPO / DPO / rejection sampling 将这些信号转为奖励。
- 即使不做复杂推理时计算，也可以做训练期的格式和工具奖励。

---

## 3. 讨论过的项目与可借鉴点

### 3.1 MiniMind / MiniMind-3

链接：

- GitHub：`https://github.com/jingyaogong/minimind`
- Hugging Face：`https://huggingface.co/jingyaogong/minimind-3`

待核验项：

- 具体版本、模型规模、训练脚本、GRPO/Agent RL 支持程度、许可证。

可借鉴点：

1. 白盒极简实现
   - 适合作为理解 LLM 训练全链路的参考。
   - LoRA、DPO、KV Cache、训练/推理流程更容易读懂。

2. 小模型训练闭环
   - 提供从预训练、SFT、RL 到推理服务的低成本闭环参考。
   - 适合作为 2080 Ti 小集群上的快速实验对象。

3. Qwen/ChatML 生态对齐
   - 如果 MiniMind-3 已对齐 Qwen 风格，可参考其 tokenizer、chat template 和 tool/agent 格式设计。

4. Agent RL 数据格式
   - 如果仓库提供 `agent_rl.jsonl` 等样例，可用作 Opus 轨迹数据转换模板。

对我们项目的定位：

- MiniMind 不适合作为最终 Coder 底座。
- 适合作为白盒训练框架、数据格式样例、Thinker-Talker/MoE 原型参考。

### 3.2 MiniMind-O / Thinker-Talker

论文链接：`https://arxiv.org/pdf/2605.03937`

待核验项：

- 论文确切标题、模型结构、Thinker-Talker 实现细节、中间层桥接方式、训练数据和实验结论。

讨论中提炼出的可借鉴点：

1. Thinker 负责语义理解与规划。
2. Talker 负责低层序列生成或特定模态输出。
3. Talker 可以读取 Thinker 中间层 hidden states，而不是只读最终文本输出。
4. 对 Coder Agent 可类比为：
   - Thinker：负责代码理解、任务拆解、工具选择、patch 规划。
   - Talker：负责 JSON/XML 工具调用、FIM 代码插入、Markdown/patch 格式闭合。

为什么对我们重要：

- 小模型最容易在长上下文下格式崩溃。
- 如果将格式输出作为独立轻量模块，可以减轻主干模型负担。
- 这比单纯依赖 vLLM guided decoding 更“模型原生”，更有研究价值。

### 3.3 Pico / PicoLM

链接：`https://www.picolm.io/`

待核验项：

- 具体模型、论文、训练方法、端侧部署能力、开源程度。

可借鉴点：

- 极小模型适合特定任务，不适合追求通用智能。
- 如果目标是 Claude Code 平替，Pico 类路线可用于：
  - intent classifier；
  - tool router；
  - patch verifier；
  -格式修复器；
  - 轻量 Talker，而不是主 Thinker。

### 3.4 Qwen2.5-Coder

链接：`https://github.com/QwenLM/Qwen2.5-Coder`

待核验项：

- 当前最新模型、license、上下文长度、FIM token、训练模板、vLLM 支持情况。

可借鉴点：

- 最适合作为第一阶段 Coder Base。
- 7B 是 8×4090 可承受的高性价比目标。
- 14B/32B 可作为后续 QLoRA 或推理评测对象。

建议底座优先级：

1. Qwen2.5-Coder-7B-Base：第一阶段主线。
2. Qwen2.5-Coder-1.5B-Base：数据和网关快速验证。
3. Qwen2.5-Coder-14B-Base：如果 7B baseline 成功，再做 QLoRA/LoRA。

### 3.5 Qwopus3.6-27B-v2

链接：`https://huggingface.co/Jackrong/Qwopus3.6-27B-v2`

待核验项：

- 模型真实来源、训练方法、是否公开数据、许可证、是否可商用、是否存在 contamination 或数据合规风险。

讨论中提炼出的启发：

1. Qwen + Claude/Opus 蒸馏是一条有人尝试过的路线。
2. 关键不是普通 QA，而是深度轨迹/trace inversion。
3. 对 Agent Coder 来说，高温度可能减少空 patch /死循环，但这需要实测。
4. 27B 对 8×4090 全参训练不现实，但可以参考：
   - 数据清洗方式；
   - prompt template；
   - 训练日志；
   - 失败模式；
   - 评测集。

对我们项目的定位：

- 不直接依赖其权重。
- 把它作为“Qwen + Opus 蒸馏”路线的外部样本和对照组。

---

## 4. 为什么普通 Coder SLM 进不了 Claude Code / Codex 工作流

### 4.1 Tool Calling 格式失败

Agent 系统要求模型严格输出工具调用。常见失败：

- JSON 漏括号；
- key 名错误；
- 多余自然语言；
- 工具名幻觉；
- 参数类型错误；
- Markdown code fence 不闭合；
- XML 标签嵌套错误。

解决思路：

1. 数据层：大量工具调用正负样本。
2. 训练层：格式解析奖励、DPO/GRPO。
3. 架构层：Talker / 格式专家。
4. 推理层：guided decoding / schema-constrained decoding。

### 4.2 FIM 能力不足

代码智能体不仅续写，还要插入、替换、重构。

需要训练格式：

```text
<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}
```

数据来源：

- 从已有代码文件随机切中间 span；
- 从真实 patch 中抽取修改区域；
- 从 Opus 轨迹中抽取“插入/替换代码块”。

### 4.3 长上下文仓库理解

Claude Code 类请求往往包含：

- system prompt；
- tool descriptions；
- repository file tree；
- 多个文件片段；
- 历史工具结果；
- 用户指令；
- 已尝试 patch 和错误日志。

需要模型在 16K-64K 上仍稳定识别关键函数和约束。

训练建议：

- 第一阶段 cutoff_len 8K/16K。
- 第二阶段扩到 32K。
- 长上下文样本中加入 needle retrieval、跨文件调用链、错误日志定位。

### 4.4 Agent 死循环和空 patch

失败表现：

- 重复输出同一个 plan；
- 生成空 diff；
- 一直调用同一个 read/search 工具；
- 低温下输出过度确定但无效的模板。

解决思路：

- 数据中加入失败轨迹和纠正轨迹。
- 训练 reward 惩罚空 patch、重复工具调用、无进展操作。
- 推理时根据任务类型调 temperature，不要所有代码任务都固定低温。

---

## 5. 当前硬件下的实操路线

### 5.1 硬件分工

8 × RTX 4090：

- Qwen2.5-Coder-7B 全参 SFT / LoRA / QLoRA；
- 16K-32K 长上下文训练实验；
- vLLM 推理评测；
- 后续 GRPO / DPO。

4 × RTX 2080 Ti：

- MiniMind / 1.5B 小模型快速实验；
- 数据格式 dry-run；
- tokenizer/template 检查；
- API 网关联调；
- 小规模 overfit sanity check。

### 5.2 第一阶段：数据盘点与格式统一

目标：把 Opus 蒸馏数据整理成可训练、可评测、可复现的数据集。

需要分类：

1. `tool_trajectory`
   - 多轮工具调用；
   - 包含 observation；
   - 有明确最终结果。

2. `repo_edit`
   - 多文件修改；
   - patch 或代码块；
   - 最好有测试结果。

3. `debug_fix`
   - 错误日志；
   - 定位；
   - 修改；
   - 再验证。

4. `fim`
   - prefix/suffix/middle。

5. `format_only`
   - JSON/XML/Markdown/patch 格式训练。

6. `negative_or_repair`
   - 错误工具调用；
   - 格式错误；
   - 空 patch；
   - 模型自我修复。

建议统一成 JSONL：

```json
{
  "id": "sample-000001",
  "category": "tool_trajectory",
  "source": "opus_distill",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "...", "tool_calls": []},
    {"role": "tool", "name": "read_file", "content": "..."}
  ],
  "metadata": {
    "language": "python",
    "repo_task": true,
    "has_tests": true,
    "context_tokens": 12000
  }
}
```

### 5.3 第二阶段：小模型 sanity check

目标：在 2080 Ti 或单张 4090 上先确认数据和模板没问题。

候选模型：

- Qwen2.5-Coder-1.5B-Base；
- MiniMind-3；
- Qwen2.5-Coder-0.5B/3B（如可用）。

检查项：

- tokenizer 不报错；
- ChatML 模板正确；
- tool call 样本能被还原；
- FIM token 正确；
- 小数据集 overfit 成功；
- 训练 loss 正常下降；
- 推理不会立即格式崩溃。

### 5.4 第三阶段：7B baseline SFT

推荐底座：

```text
Qwen/Qwen2.5-Coder-7B-Base
```

训练策略选择：

1. LoRA / QLoRA：
   - 优点：快、省显存、适合第一轮。
   - 缺点：能力上限有限。

2. 全参 SFT + ZeRO-3：
   - 优点：对齐更充分。
   - 缺点：显存、吞吐、稳定性压力大。

建议顺序：

1. 1.5B LoRA 快速验证。
2. 7B LoRA / QLoRA 得到第一个可用模型。
3. 7B 全参 SFT 或部分层解冻 SFT。
4. 7B 长上下文续训。

示例 DeepSpeed 配置：

```json
{
  "bf16": { "enabled": true },
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    },
    "offload_param": {
      "device": "none"
    },
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1000000000,
    "reduce_bucket_size": "auto",
    "stage3_prefetch_bucket_size": "auto",
    "stage3_param_persistence_threshold": "auto"
  }
}
```

示例训练命令（需按实际框架调整）：

```bash
deepspeed --num_gpus 8 src/train.py \
  --stage sft \
  --do_train \
  --model_name_or_path Qwen/Qwen2.5-Coder-7B-Base \
  --dataset processed_opus_agent_data \
  --template qwen \
  --finetuning_type full \
  --output_dir qwen2.5-coder-7b-opus-agent \
  --overwrite_output_dir \
  --cutoff_len 16384 \
  --preprocessing_num_workers 16 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --lr_scheduler_type cosine \
  --logging_steps 10 \
  --warmup_ratio 0.03 \
  --learning_rate 1e-5 \
  --num_train_epochs 2 \
  --flash_attn fa2 \
  --deepspeed ds_z3_offload_config.json \
  --bf16 true
```

注意：

- Gemini 给出的 batch size=2、lr=2e-5 可作为参考，但 16K 上下文下未必稳。
- 建议先从 per_device_train_batch_size=1、lr=1e-5 开始。
- 4090 bf16 支持较好，但具体依赖 PyTorch/CUDA/FlashAttention 版本。

### 5.5 第四阶段：Agent 评测闭环

不要只看 HumanEval / MBPP。

必须建立自己的 Agent Coder eval：

1. 格式类
   - JSON parse rate；
   - XML/tag closure rate；
   - Markdown code fence closure；
   - tool name accuracy；
   - argument schema accuracy。

2. 仓库任务类
   - 单文件 bug fix；
   - 多文件接口变更；
   - 测试失败修复；
   - README/API 文档同步；
   - refactor 不破坏测试。

3. 行为类
   - 是否空 patch；
   - 是否重复工具调用；
   - 是否无效搜索；
   - 是否能在 N 步内完成任务。

4. 长上下文类
   - 16K/32K needle；
   - 多文件依赖定位；
   - 文件树和源码联合推理。

---

## 6. Claude Code / Codex 接入思路

### 6.1 推理服务

可选：

- vLLM OpenAI-compatible server；
- SGLang；
- llama.cpp（量化/端侧）；
- 自定义 FastAPI gateway。

示例 vLLM：

```bash
python -m vllm.entrypoints.openai.api_server \
  --model qwen2.5-coder-7b-opus-agent \
  --served-model-name local-coder-sonnet \
  --port 8000 \
  --max-model-len 16384
```

### 6.2 网关职责

1. Anthropic/OpenAI 请求格式转换。
2. system prompt 压缩和改写。
3. tool schema 转换为模型训练过的格式。
4. 输出解析和错误修复。
5. guided decoding / JSON schema 约束。
6. temperature/top_p 根据任务类型动态调整。
7. 记录失败轨迹，回流训练集。

### 6.3 温度策略

初始建议：

- 严格 JSON/tool call：temperature 0.1-0.3，或 schema guided decoding。
- 代码 patch：temperature 0.2-0.6。
- 复杂规划/多轮 Agent：temperature 0.6-1.0 需实测。

注意：

- “高温减少空 patch”是讨论中从 Qwopus 相关信息提炼出的假设，需要本项目实测。
- 不能无条件对所有任务设为 1.0。

---

## 7. Thinker-Talker + MoE 架构设想

### 7.1 核心动机

单个 7B dense 模型同时承担以下任务会互相干扰：

- 长上下文理解；
- 代码逻辑推理；
- 工具选择；
- JSON/XML 格式闭合；
- FIM 代码插入；
- Markdown/patch 输出。

小模型容量有限，最容易在“思考”和“格式”之间竞争注意力。

Thinker-Talker 的想法：

- Thinker 负责想清楚。
- Talker 负责说正确。

### 7.2 Coder 场景定义

```text
输入上下文
  │
  ▼
Thinker: Coder backbone / MoE
  - 仓库理解
  - 任务拆解
  - 工具选择
  - 代码修改计划
  - 复杂逻辑推理
  │
  │ middle hidden states
  ▼
Talker: lightweight format/code generator / MoE
  - JSON tool call
  - XML/Markdown closure
  - FIM middle generation
  - patch formatting
  - final concise answer
```

### 7.3 Thinker MoE

底座：Qwen2.5-Coder-7B-Base。

Upcycling 方案：

- 复制 FFN/MLP 层为多个 expert。
- 初始 expert 权重相同或加轻微扰动。
- 添加 router。
- 可按语言/任务类型训练专家分化：
  - Python expert；
  - JS/TS expert；
  - Go/Rust/C++ expert；
  - Bash/Git/System expert；
  - General reasoning expert。

优点：

- 激活参数接近 7B。
- 总容量提高到 14B-24B。
- 更适合专项能力扩展。

风险：

- 从 dense upcycle 到 MoE 训练不稳定。
- 需要负载均衡 loss。
- 需要足够多样的数据让专家分化。
- 8×4090 上训练 MoE 复杂度较高。

### 7.4 Talker 模块

职责：格式表达和局部代码输出。

输入：Thinker 某一层或多层 hidden states。

候选桥接层：

- 中后层，例如 24/32 层模型的第 20-28 层。
- 可实验：last layer vs middle layer vs 多层加权融合。

结构候选：

1. 轻量 Transformer 4-8 层。
2. 小型 MoE block。
3. adapter + LM head。
4. task-specific heads：
   - ToolCallHead；
   - FIMHead；
   - PatchHead。

训练目标：

- 对 tool call 样本，Talker 只学习结构化输出。
- 对 FIM 样本，Talker 只学习 middle span。
- 对 final answer，Talker 学习简洁总结。

### 7.5 联合训练策略

第一阶段：冻结 Thinker，只训练 Talker。

- 使用已有 Qwen2.5-Coder hidden states。
- 让 Talker 学格式和 FIM。
- 验证中间层桥接是否有效。

第二阶段：解冻 Thinker 后几层 + Talker。

- 对齐任务语义和输出格式。
- 控制学习率，避免破坏底座。

第三阶段：Thinker MoE upcycling。

- 先做少数层 MoE 化。
- 优先 MoE 化高层 MLP。
- 添加 router loss。

第四阶段：Agent RL。

- JSON parse 成功给奖励。
- patch apply 成功给奖励。
- tests pass 给奖励。
- 空 patch / 重复工具 / schema 错误给惩罚。

### 7.6 最小原型建议

不要一开始做完整 ATT-MoE。

建议顺序：

1. Baseline：Qwen2.5-Coder-7B + Opus SFT。
2. Talker-only：冻结 Qwen，接一个轻量格式 Talker。
3. Talker + FIM：验证 FIM 插入质量。
4. Partial MoE：只将最后 4-8 层 MLP MoE 化。
5. Full Agentic Thinker-Talker MoE。

---

## 8. 数据合规与安全注意事项

使用开源 Claude/Opus 蒸馏数据前必须核验：

1. 数据来源是否合法。
2. 是否允许训练衍生模型。
3. 是否包含私有代码、密钥、个人信息。
4. 是否违反平台 ToS。
5. 是否可发布权重或只能内部研究。

训练前清洗：

- secret scanning；
- PII scanning；
- license metadata；
- repo provenance；
- duplicate / benchmark contamination 检查。

---

## 9. 近期行动清单

### 9.1 第 0 步：核验资料

- [ ] 打开并记录 MiniMind 仓库结构、license、训练脚本。
- [ ] 核验 MiniMind-3 Hugging Face 页面和模型文件。
- [ ] 阅读 arXiv 2605.03937，确认 Thinker-Talker 细节。
- [ ] 核验 Qwopus3.6-27B-v2 的 model card、license、数据说明。
- [ ] 核验 Qwen2.5-Coder 的 FIM token、chat template、license。

### 9.2 第 1 步：数据

- [ ] 获取 Opus 蒸馏数据样例。
- [ ] 写数据 profile 脚本：长度、语言、格式、工具轨迹比例。
- [ ] 分桶：tool/repo_edit/debug/fim/format/negative。
- [ ] 转成统一 JSONL。
- [ ] 做 100 条人工抽检。

### 9.3 第 2 步：小模型验证

- [ ] 用 1.5B 跑 1K 样本 overfit。
- [ ] 检查 tool call 输出。
- [ ] 检查 FIM 输出。
- [ ] 建立 eval harness。

### 9.4 第 3 步：7B baseline

- [ ] 7B LoRA/QLoRA 第一版。
- [ ] vLLM 部署。
- [ ] 接入本地网关。
- [ ] 跑 20-50 个真实 repo 任务。
- [ ] 收集失败轨迹。

### 9.5 第 4 步：格式/RL

- [ ] JSON parse reward。
- [ ] patch apply reward。
- [ ] test pass reward。
- [ ] DPO/GRPO 小规模实验。

### 9.6 第 5 步：Thinker-Talker 原型

- [ ] 冻结 Qwen hidden states。
- [ ] 提取中间层。
- [ ] 训练 4 层 Talker。
- [ ] 比较 final-layer vs middle-layer。
- [ ] 验证 tool-call parse rate 和 FIM exactness。

---

## 10. 推荐的项目目录结构

```text
slm-coder/
  data/
    raw/
    processed/
    eval/
  scripts/
    profile_data.py
    convert_opus_to_chatml.py
    build_fim.py
    scan_secrets.py
  training/
    configs/
    run_1p5b_lora.sh
    run_7b_lora.sh
    run_7b_full_sft.sh
  eval/
    format_eval.py
    repo_task_eval.py
    tool_call_eval.py
  gateway/
    server.py
    prompt_mapper.py
    schema.py
  models/
    thinker_talker/
      model.py
      talker.py
      train_talker.py
  notes/
    papers.md
    experiments.md
```

---

## 11. 关键判断

1. 如果目标是尽快可用：先做 Qwen2.5-Coder-7B + Opus trajectory SFT + 网关 + schema decoding。
2. 如果目标是研究创新：重点做 Thinker-Talker，将格式输出从主模型解耦。
3. 如果目标是能力上限：后续考虑 partial MoE / upcycling / GRPO。
4. 现阶段最大风险不是训练框架，而是数据质量、数据合规和评测闭环。
5. 真正能平替 Sonnet 的不是单个模型权重，而是“模型 + 数据 + 工具协议 + eval + 失败回流”的完整系统。
