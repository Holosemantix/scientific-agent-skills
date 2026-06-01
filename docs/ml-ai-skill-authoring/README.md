# Machine Learning & AI Skill 编写指南

这份 README 面向想在 `scientific-agent-skills` 中新增或改造 Machine Learning & AI 类 skill 的开发者。重点样板是 reinforcement learning 相关的 `stable-baselines3` skill，同时对照阅读了 `pufferlib`、`scikit-learn`、`transformers`、`pytorch-lightning` 等 ML/AI skill 的组织方式。

目标不是复述某个库的完整文档，而是解释一个高质量 skill 应该包含哪些文件、如何组织流程、如何写 user case、如何给 agent 提供可复用代码，以及如何通过结构化材料减少幻觉。

## 阅读范围

仓库主 README 将以下内容归为 Machine Learning & AI 核心 skill：

- Deep learning: `pytorch-lightning`, `transformers`, `stable-baselines3`, `pufferlib`
- Classical ML: `scikit-learn`, `scikit-survival`, `shap`
- Time series: `aeon`, `timesfm-forecasting`
- Bayesian methods: `pymc`
- Optimization: `pymoo`
- Graph ML: `torch-geometric`
- Dimensionality reduction: `umap-learn`
- Statistical modeling: `statsmodels`

此外，`deepchem`、`torchdrug`、`hugging-science` 虽然更偏科学领域或资源发现，但也大量复用了 ML/AI skill 的写法：版本约束、安装说明、任务边界、脚本模板、长参考文档和安全提示。

## 一个 Skill 应该是什么

skill 是 `skills/` 下的一个独立目录，目的是让 agent 在某个专业工具或 workflow 上有稳定、可复用、可验证的执行方式，而不是每次都临时猜 API、猜参数、猜数据格式。

最小结构如下：

```text
skills/
└── skill-name/
    ├── SKILL.md
    ├── references/
    ├── scripts/
    ├── assets/
    ├── examples/
    └── tests/
```

只有 `SKILL.md` 是必需的。其他目录要按需添加：

| 路径 | 作用 | 什么时候需要 |
| --- | --- | --- |
| `SKILL.md` | 主入口。包含触发条件、能力范围、安装方式、核心流程、快速示例、资源索引 | 总是需要 |
| `references/` | 较长的 API 说明、决策表、边界条件、兼容性细节、troubleshooting | `SKILL.md` 变得太长或太细时 |
| `scripts/` | 可执行模板、验证器、训练脚本、数据检查脚本、重复性 workflow | 代码容易写错或经常复用时 |
| `assets/` | 配置模板、样式文件、小型静态资源、示例配置 | 有非代码模板可复用时 |
| `examples/` | 端到端 demo、小数据、预期输出、示例 notebook | 需要展示完整 workflow 时 |
| `tests/` | 对脚本或关键逻辑的测试 | skill 内有非平凡代码时 |

一个好的 ML/AI skill 通常不是把所有内容堆进 `SKILL.md`，而是让 `SKILL.md` 做路由：常见路径直接可用，复杂路径明确告诉 agent 去读哪个 `references/` 或复用哪个 `scripts/`。

## Frontmatter 规范

每个 `SKILL.md` 开头都要有 YAML frontmatter。新建 ML/AI skill 时可以用这个模板：

```markdown
---
name: my-ml-skill
description: Clear third-person description of what the skill does and when an agent should use it.
license: Apache-2.0 license
allowed-tools: Read Write Edit Bash
compatibility: Requires Python 3.10+, package-name 1.2+, and optional GPU dependencies for large models.
metadata:
  version: "1.0"
  skill-author: Your Team
---
```

关键要求：

- `name` 必须和目录名一致。
- `description` 要写清楚使用场景和边界，而不是只说“用于机器学习”。
- `compatibility` 要写 Python 版本、库版本、GPU/系统依赖、是否需要 token、是否需要网络。
- `metadata.version` 在本仓库中是必需的，值要加引号。
- `allowed-tools` 不要过宽，只声明这个 skill 真正需要的能力。

`stable-baselines3` 的 `description` 是一个好例子：它说明适合标准 RL 实验、快速原型、单智能体 Gymnasium 环境，同时明确高性能并行训练、多智能体和自定义向量环境更适合 `pufferlib`。这类边界说明可以减少 agent 选错 skill。

## 样板：`stable-baselines3`

`skills/stable-baselines3/` 是一个结构清晰的 reinforcement learning skill：

```text
skills/stable-baselines3/
├── SKILL.md
├── references/
│   ├── algorithms.md
│   ├── callbacks.md
│   ├── custom_environments.md
│   └── vectorized_envs.md
└── scripts/
    ├── custom_env_template.py
    ├── evaluate_agent.py
    └── train_rl_agent.py
```

### `SKILL.md` 的职责

`SKILL.md` 负责主线流程和路由：

- 说明 SB3 是什么，什么时候用。
- 写清当前上游版本、Python/PyTorch 约束和安装命令。
- 列出相关项目，例如 SB3-Contrib、RL Baselines3 Zoo、SBX。
- 给出训练、环境、自定义环境、向量化环境、callbacks、模型保存、评估的快速模式。
- 对复杂细节给出明确跳转，例如算法选择读 `references/algorithms.md`。
- 对可复用代码给出明确入口，例如训练模板用 `scripts/train_rl_agent.py`。

这正是高质量 skill 的主入口写法：agent 不需要一次性读完整包文档，但在遇到具体问题时知道下一步打开哪个文件。

### `references/algorithms.md`

这是算法选择参考文件，包含：

- PPO、A2C、SAC、TD3、DDPG、DQN、HER、RecurrentPPO 的对比表。
- 每个算法的 strengths、weaknesses、best for 和 hyperparameter guidance。
- 根据 action space、sample efficiency、wall-clock speed、sparse reward、partial observability 选择算法的 decision tree。

借鉴点：如果一个 skill 包含多个模型、算法或后端，必须有“如何选择”的结构化说明。不要让 agent 凭直觉选择算法。

### `references/custom_environments.md`

这个文件通过精确 API 约束减少 Gymnasium/SB3 自定义环境的幻觉：

- `__init__()` 必须定义 `action_space` 和 `observation_space`。
- `reset(seed=None, options=None)` 返回 `(observation, info)`。
- `step(action)` 返回 `(observation, reward, terminated, truncated, info)`。
- image observation 的 dtype 和范围要满足约束。
- dict observation 要配合 `MultiInputPolicy`。
- 训练前必须用 `check_env(env, warn=True)` 验证。

借鉴点：凡是有固定接口签名的 ML/AI skill，都应该把这些签名写成明确约束，并最好提供可运行模板。

### `references/callbacks.md`

这个文件解释训练监控和控制：

- `EvalCallback`
- `CheckpointCallback`
- `LogEveryNTimesteps`
- `StopTrainingOnRewardThreshold`
- `StopTrainingOnNoModelImprovement`
- 自定义 `BaseCallback`

它还写出一个很容易错的细节：在 vectorized env 下，`eval_freq` 和 `save_freq` 是按每个子环境的 step 计数，通常要除以 `n_envs`。

借鉴点：把“容易踩坑但不明显”的行为写进 reference，并给出修正后的代码。

### `references/vectorized_envs.md`

这个文件解释：

- `DummyVecEnv` 和 `SubprocVecEnv` 的使用场景。
- `make_vec_env` 的常见写法。
- VecEnv 和标准 Gymnasium API 的区别。
- VecEnv 自动 reset 后如何读取 `terminal_observation`。
- on-policy 和 off-policy 算法在 vectorized env 下的经验规则。

借鉴点：对于 wrapper、adapter、compatibility layer，要单独写 reference。agent 最容易在这些层面产生错误假设。

### `scripts/train_rl_agent.py`

这是一个训练模板，包含：

- 日志和模型目录创建。
- vectorized training environment。
- 单独的 evaluation environment。
- `EvalCallback`、`CheckpointCallback`、`CallbackList`。
- TensorBoard logging。
- final model 保存和资源关闭。

借鉴点：脚本不应该只是玩具片段，而应该是可以被 agent 改造的稳定 scaffold。它要覆盖真实 workflow 中容易漏掉的部分，比如 evaluation env、checkpoint 和 cleanup。

### `scripts/custom_env_template.py`

这是自定义 Gymnasium 环境模板，包含：

- 完整 `gym.Env` 子类。
- 正确的 `reset()` 和 `step()` 签名。
- observation/action space 示例。
- environment registration。
- `validate_environment()` 调用 SB3 的 `check_env()`。
- 可选 random-action test 和训练入口。

借鉴点：当用户需要实现一个接口，而不是只调用库函数时，必须提供模板脚本。这样 agent 可以改模板，而不是凭记忆生成接口。

### `scripts/evaluate_agent.py`

这是评估模板，包含：

- 加载训练好的模型。
- 创建 evaluation environment。
- 可选加载 `VecNormalize` 统计信息。
- 可选录制视频。
- 输出 mean reward 和 standard deviation。
- 多模型对比 helper。

借鉴点：训练和评估要分开写。很多 ML/AI workflow 训练时和评估时 wrapper、随机性、normalization、artifact 加载方式都不一样。

## Reinforcement Learning Skill 的完整流程

以 `stable-baselines3` 为样板，一个 RL skill 应该表达出完整流程：

1. 定义问题：observation space、action space、reward、termination、truncation、episode limit。
2. 选择库：标准单智能体 Gymnasium 用 `stable-baselines3`；高吞吐、多智能体、大规模 vectorization 用 `pufferlib`。
3. 选择算法：根据 `references/algorithms.md`，不要凭感觉猜。
4. 创建或包装环境。
5. 用 `check_env(env, warn=True)` 验证环境。
6. 从 `scripts/train_rl_agent.py` 开始训练。
7. 添加 evaluation、checkpoint、early stopping callbacks。
8. 保存模型和 normalization statistics。
9. 用 `scripts/evaluate_agent.py` 单独评估。
10. 根据指标迭代 reward、algorithm、hyperparameters 和 vectorization 策略。

这个流程的核心不是“调用 PPO 训练”，而是建立一组验证门槛：环境验证、算法选择、训练监控、模型保存、单独评估。

## 对照：`pufferlib`

`pufferlib` 也是 RL skill，但定位不同：

- `stable-baselines3`：标准算法、快速原型、单智能体、Gymnasium 环境、文档成熟。
- `pufferlib`：高吞吐、vectorized simulation、多智能体、`PufferEnv`、并行训练、性能优化。

`pufferlib` 的结构也是 `SKILL.md` + `references/` + `scripts/`：

```text
skills/pufferlib/
├── SKILL.md
├── references/
│   ├── environments.md
│   ├── integration.md
│   ├── policies.md
│   ├── training.md
│   └── vectorization.md
└── scripts/
    ├── env_template.py
    └── train_template.py
```

借鉴点：当多个 skill 处于相近领域时，要互相说明边界。否则 agent 可能在 SB3、PufferLib、PyTorch Lightning 之间错误切换。

## 其他 ML/AI Skill 的可借鉴模式

### `scikit-learn`

适合作为 classical ML skill 的样板：

- 安装和版本检查清楚。
- 快速示例使用真实 pipeline。
- 强调用 `Pipeline` 和 `ColumnTransformer` 防止 data leakage。
- 把 supervised learning、unsupervised learning、preprocessing、model evaluation、pipelines 分到 `references/`。
- 用脚本覆盖 classification pipeline 和 clustering analysis。

借鉴点：传统 ML skill 一定要写清数据切分、预处理、cross-validation 和 metrics。否则 agent 很容易写出 leakage 的代码。

### `transformers`

适合作为 foundation model skill 的样板：

- 明确 Hugging Face Hub authentication。
- 提醒不要把 token 写入 notebook、repo 或 shell profile。
- 说明 gated/private model。
- 说明 `trust_remote_code=True` 只有在模型卡要求且代码已审查时才使用。
- 把 pipelines、models、generation、training、tokenizers 拆到 `references/`。
- 明确 major version，因为 Transformers API 变化快。

借鉴点：涉及远程模型、私有模型、token、remote code 的 skill，安全和认证说明必须放在主路径里。

### `pytorch-lightning`

适合作为 framework organization skill 的样板：

- 先解释核心抽象：`LightningModule`、`Trainer`、`LightningDataModule`、callbacks、logging、distributed training。
- 用 `scripts/template_lightning_module.py`、`scripts/template_datamodule.py`、`scripts/quick_trainer_setup.py` 提供模板。
- 把 Trainer 参数、callbacks、logging、DDP/FSDP/DeepSpeed 放进 references。

借鉴点：当库的价值是“组织训练工程”时，skill 应该围绕工程抽象和模板组织，而不是只列 API。

### `shap`

适合作为 interpretability skill 的样板：

- 按 model family 选择 explainer。
- 区分 local explanation 和 global explanation。
- 给出 plot 类型和使用场景。
- 写清 fairness、debugging、model comparison 的用途。

借鉴点：解释性 skill 要明确“解释什么”和“如何验证解释是否合理”。

### `timesfm-forecasting`

适合作为 model-specific skill 的样板：

- 有系统检查脚本。
- 有 CSV wrapper 处理常见用户数据。
- 有完整 examples 和 expected outputs。
- 对硬件、模型下载、内存要求更敏感。

借鉴点：如果 workflow 对硬件或模型下载敏感，要先提供 preflight check，而不是直接让 agent 运行大模型。

## 新 ML/AI Skill 应覆盖的 User Case

一个可用的 ML/AI skill 通常至少覆盖这些 user case：

1. 快速开始：安装包、验证版本、运行最小可用示例。
2. 方法选择：给定任务后选择模型、算法、API 或后端。
3. 数据准备：输入 shape、dtype、schema、column、preprocessing 要求。
4. 训练或推理：有真实 workflow，不只是几行伪代码。
5. 验证：如何知道输出格式正确、指标合理、模型 artifact 存在。
6. Troubleshooting：常见错误和优先检查项。
7. Scaling：什么时候用 GPU、distributed training、vectorized env、batching、streaming。
8. 安全和凭证：token、remote code、外部服务、私有数据如何处理。

示例用户请求：

```text
Use stable-baselines3 to train PPO on my custom Gymnasium environment and add checkpointing.
```

```text
Choose an RL algorithm for a continuous-control robot task where simulator calls are expensive.
```

```text
Build a scikit-learn classification pipeline with numeric and categorical columns and avoid leakage during cross-validation.
```

```text
Fine-tune a Hugging Face text classifier, but do not hardcode any Hugging Face token.
```

```text
Create a PyTorch Lightning template with a LightningModule, DataModule, checkpointing, and W&B logging.
```

## 新建 Skill 的推荐流程

### 1. 收紧范围

不要写太泛的 skill，例如 `deep-learning`。优先写具体工具或 workflow，例如：

- `xgboost`
- `ray-train`
- `jax`
- `mlflow`
- `cleanlab`
- `onnx-runtime`

先写清：

- 目标用户是谁。
- skill 支持哪些任务。
- 哪些任务不应该用这个 skill。
- 与现有 skill 的边界在哪里。

### 2. 验证上游事实

在写版本、安装、API 之前，先确认：

- 官方文档或 release notes。
- Python 版本支持。
- GPU/CUDA/系统依赖。
- install extras。
- 认证方式和 token 名称。
- 关键 API 是否有 breaking changes。

不要猜版本号、类名、CLI 参数、硬件要求或返回格式。

### 3. 写 `SKILL.md`

推荐结构：

```markdown
# Skill Title

## Overview
## Installation
## When to Use This Skill
## Core Capabilities
## Quick Workflow
## Examples
## Resources
## Safety, Validation, and Troubleshooting
```

`SKILL.md` 应该服务于 agent 的第一轮决策：是否使用这个 skill、如何开始、下一步读哪个 reference、该复用哪个 script。

### 4. 按能力拆 `references/`

reference 文件要按任务拆，而不是把官方文档复制进去。

普通 supervised ML skill 可以这样拆：

```text
references/
├── model_selection.md
├── data_preparation.md
├── training.md
├── inference.md
├── evaluation.md
└── troubleshooting.md
```

RL skill 可以这样拆：

```text
references/
├── algorithms.md
├── custom_environments.md
├── callbacks.md
└── vectorized_envs.md
```

foundation model skill 可以这样拆：

```text
references/
├── model_loading.md
├── tokenization.md
├── generation.md
├── fine_tuning.md
└── safety_and_auth.md
```

### 5. 给易错流程写 `scripts/`

凡是“容易手写错”的流程，都应该考虑写脚本：

- 自定义环境接口。
- 训练循环。
- 模型评估。
- 数据 schema 检查。
- 预处理 pipeline。
- artifact 验证。
- 小型 smoke test。

脚本应该：

- 参数化。
- 有清楚 docstring。
- 不包含密钥。
- 出错时给出 actionable error。
- 打印输出路径和关键指标。
- 能在小数据上运行。

RL skill 示例：

```text
scripts/
├── train_agent.py
├── evaluate_agent.py
└── custom_env_template.py
```

supervised ML skill 示例：

```text
scripts/
├── train_pipeline.py
├── evaluate_model.py
└── check_input_schema.py
```

### 6. 添加 examples

example 必须完整，至少说明：

- 输入数据格式。
- 运行命令。
- 预期输出。
- 大概运行时间。
- 需要 CPU/GPU/内存。
- 如何判断成功。

不要放需要私有数据、真实 token、内部 URL 或未发布接口的 example。

### 7. 验证

至少运行 skill 格式校验：

```bash
skills-ref validate ./skills/skill-name
```

如果有 Python 脚本：

```bash
python -m py_compile skills/skill-name/scripts/*.py
```

如果 example 足够小，运行一个完整 smoke test。

对新 skill 或大幅改动的 skill，运行安全扫描：

```bash
skill-scanner scan ./skills/skill-name --use-behavioral
```

## 如何防止幻觉

防止幻觉不是最后提醒 agent “不要编造”，而是通过 skill 结构让 agent 更难编造。

### 1. 所有 API 声明都要可追溯

- 写出准确 import path、class name、function name。
- 对版本敏感行为注明版本。
- 在 `Resources` 中写官方文档来源。
- 标注示例是 tested 还是 illustrative。

### 2. 放入可执行验证门槛

例子：

- SB3 custom env: `check_env(env, warn=True)`。
- scikit-learn: preprocessing 必须放进 `Pipeline` 再 cross-validation。
- Transformers: tokenizer 和 model 使用同一个 `model_id`。
- PyTorch Lightning: 大训练前先 `Trainer(fast_dev_run=True)`。
- TimesFM: 下载或运行大模型前先跑 system checker。

### 3. 明确 agent 必须先检查什么

不要让 agent 默认猜：

- 输入 schema。
- feature column 和 target column。
- train/validation/test split。
- observation/action space。
- model license 和 gated access。
- GPU 是否可用。
- token 和 credential 来源。
- artifact 输出路径。

### 4. 用脚本替代脆弱长代码

如果一个 workflow 依赖精确签名、多层 wrapper、多个 callback 或大量参数，不要只写 prose。提供脚本模板，让 agent 修改稳定代码。

### 5. 明确 skill 边界

每个 skill 都要说明什么时候不该用它：

- 高吞吐 multi-agent RL 不优先用 `stable-baselines3`，应考虑 `pufferlib`。
- 普通 tabular ML 不用 `transformers`。
- 大型神经网络训练不优先用 `scikit-learn`，应考虑 `pytorch-lightning`。
- 解释 tree model 时优先考虑 SHAP 的 tree explainer，而不是 model-agnostic 方法。

### 6. 保护 secrets

不要在 skill、script、example、README 中写真实 API key、GitHub token、Hugging Face token 或内部 URL。

只写占位符：

```bash
export HF_TOKEN="..."  # placeholder only; do not commit real tokens
```

脚本里从环境变量读取 secret，缺失时抛出明确错误。

### 7. 要求检查结果

skill 应告诉 agent 成功是什么样：

- model artifact 存在。
- evaluation metrics 已输出。
- validation 通过。
- plot/video/log 已保存。
- output schema 正确。
- checkpoints 和 normalization stats 一起保存。

## 每个新 Skill 的 README 是否必要

大多数 skill 不需要单独 README，因为 `SKILL.md` 就是主入口。只有在一个 skill 有较多 `scripts/`、`examples/`、`assets/` 或内部维护说明时，才建议加 README。

如果要加，结构可以是：

```markdown
# skill-name

## Purpose
## File Map
## Main Workflows
## Example Commands
## Validation
## Security Notes
## Maintenance Notes
```

## 新 ML/AI Skill 的提交前 Checklist

提交前检查：

- 目录名和 frontmatter 的 `name` 一致。
- `description` 写明能力和使用场景。
- `metadata.version` 存在并加引号。
- 安装命令是当前可用的，或明确标注未测试。
- Python、包版本、GPU、系统依赖、凭证要求写清楚。
- 至少有一个真实 workflow 示例。
- 长细节已拆到 `references/`。
- 易错或重复逻辑已拆到 `scripts/`。
- 脚本没有 secrets 或私有路径。
- 写明验证命令。
- 写明与相邻 skill 的边界。
- 有脚本时至少做 `py_compile` 或 smoke test。

## 最小模板

```text
skills/example-ml-skill/
├── SKILL.md
├── references/
│   ├── model_selection.md
│   ├── data_preparation.md
│   ├── training.md
│   └── troubleshooting.md
└── scripts/
    ├── train_model.py
    └── evaluate_model.py
```

`SKILL.md` 负责快速路径和路由，`references/` 负责深层决策，`scripts/` 负责可执行、可复用、可验证的 workflow。

`stable-baselines3` 是本仓库里很好的 RL 写作样板：主入口清楚、reference 按能力拆分、脚本覆盖训练/环境/评估，并且通过 `check_env`、algorithm decision tree、callback 说明和 evaluation 模板降低 agent 产生错误 RL 代码的概率。
