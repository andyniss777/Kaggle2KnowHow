# Kaggle2KnowHow

把 Kaggle 里的优秀建模案例，沉淀成可检索、可复用、可执行的建模 know-how。

这个仓库做两件事：

- 把 Kaggle notebook 变成团队可复用的知识资产
- 让 agent 基于这些知识给出 baseline、playbook 和流程建议

## 这是什么

这是一个面向建模任务的双 Agent 仓库，同时也包含上游知识生产链路。

- `collect / analyze / synthesize`：把 Kaggle 案例变成知识
- `rag/`：保存可检索的方法总结
- `skills/`：保存可执行的稳定方法
- `agents_lib/`：让 agent 在任务里调用这些知识

如果只用一句话理解这个仓库：

它不是只会“跑模型”，而是先把案例经验沉淀下来，再让 agent 去消费这些经验。

## 适合谁

- 想把 Kaggle 案例变成团队知识资产的人
- 想搭一个既能学案例、又能直接给建模建议的 agent 的人
- 想把 `raw -> JSON -> RAG -> skills -> agent` 这条链路做完整的人

## 最短上手

如果你只记一个入口，就用 [cli.py](cli.py)。

```bash
python cli.py collect --competitions porto-seguro-safe-driver-prediction
python cli.py analyze
python cli.py synthesize
python cli.py kaggle recommend -c examples/quickstart_demo/demo_config.yaml
```

这 4 步分别表示：

1. 下载 Kaggle notebook 和脚本到 [raw](raw)
2. 抽取成结构化 JSON 到 [extracted_jsons](extracted_jsons)
3. 汇总成可检索知识到 [rag](rag)
4. 让 KaggleAgent 基于这些知识输出 playbook 和 baseline

## 两条使用路径

### 路径 A：先做知识库，再让 agent 用

这是这个仓库最核心的用法。

```bash
python cli.py collect --competitions home-credit-default-risk amex-default-prediction
python cli.py analyze
python cli.py synthesize
```

适合你已经挑好了几个 Kaggle 比赛，想把它们沉淀成自己的方法库。

### 路径 B：直接让 agent 给建议

```bash
python cli.py kaggle recommend -c examples/quickstart_demo/demo_config.yaml
python cli.py scenario recommend -c examples/quickstart_demo/demo_config.yaml
```

- `kaggle recommend`：从现有 Kaggle 案例里找相似做法，输出 playbook 和 baseline
- `scenario recommend`：按业务场景组装 know-how，输出 scenario package

## 一个具体例子：保险类 Kaggle 项目怎么用

如果你选了几个保险相关的 Kaggle 项目，比如 `porto-seguro-safe-driver-prediction`，推荐这样用：

```bash
python cli.py collect --competitions porto-seguro-safe-driver-prediction
python cli.py analyze
python cli.py synthesize
python cli.py kaggle recommend -c examples/quickstart_demo/demo_config.yaml
```

这条链路的意思是：

- 先把保险比赛沉淀成自己的 tabular 建模方法库
- 再让 KaggleAgent 从这些案例里生成一套可执行 baseline

当前仓库里还没有单独的保险场景注册表，所以保险类任务优先走 KaggleAgent 这条线更直接。

## 核心概念

### RAG 是干什么的

RAG 负责检索知识，不负责做决定。

- `rag/kaggle/`：Kaggle 案例方法论
- `rag/scenarios/`：业务场景 know-how

实现入口在 [core/rag.py](core/rag.py)。

### 场景注册表是干什么的

[agents_lib/scenario_registry.py](agents_lib/scenario_registry.py) 是路由表，不是知识正文。

它负责告诉 agent：

- 这大概是什么场景
- 该检索哪些 RAG 查询词
- 该调用哪些 skills
- 推荐的 workflow、metrics、deliverables 是什么

如果只记一句：

- 场景注册表负责路由
- RAG 负责检索
- skills 负责执行
- agent 负责编排

## 为什么 `collect.py` 只有一个，但 `analyze/synthesize` 还是两套

采集动作本质上是一样的，所以统一成了 [collect.py](collect.py)。

但分析和汇总阶段保留两套，是因为 schema 不一样：

- 通用风控/表格类比赛，关注 EDA、特征工程、CV、调参、集成
- 量化比赛，关注时序、市场范围、频率、执行约束、泄漏防护

所以这里是领域 schema 分叉，不是重复实现。

## 最常用命令

### 重建通用 Kaggle 案例库

```bash
python cli.py collect --competitions home-credit-default-risk amex-default-prediction ieee-fraud-detection
python cli.py analyze
python cli.py synthesize
```

### 重建量化 Kaggle 案例库

```bash
python cli.py collect --profile quant
python cli.py analyze --profile quant
python cli.py synthesize --profile quant
```

### 运行 demo

```bash
python examples/quickstart_demo/generate_demo_data.py
python cli.py kaggle recommend -c examples/quickstart_demo/demo_config.yaml
python cli.py scenario recommend -c examples/quickstart_demo/demo_config.yaml
```

## 从哪开始看代码

- 统一采集入口： [collect.py](collect.py)
- 结构化抽取： [analyze.py](analyze.py) 和 [analyze_quant.py](analyze_quant.py)
- 知识汇总： [synthesize.py](synthesize.py) 和 [synthesize_quant.py](synthesize_quant.py)
- KaggleAgent： [agents_lib/kaggle_agent.py](agents_lib/kaggle_agent.py)
- ScenarioAgent： [agents_lib/scenario_agent.py](agents_lib/scenario_agent.py)
- 场景注册表： [agents_lib/scenario_registry.py](agents_lib/scenario_registry.py)

## 仓库结构

```text
agents_lib/            agent 编排层
core/                  核心运行时与 RAG
skills/                可执行建模技能
rag/                   持久化知识库
raw/                   Kaggle 原始材料
extracted_jsons/       通用结构化分析结果
extracted_jsons_quant/ 量化结构化分析结果
examples/              quickstart demo
collect.py             统一 Kaggle 采集入口
analyze*.py            结构化抽取层
synthesize*.py         知识汇总层
cli.py                 仓库统一总入口
```

## 当前这个发布包含什么

- 核心 agent 模块
- 场景注册表
- RAG 知识库
- Kaggle 抽取脚本
- 已有 raw 和 extracted 知识资产
- demo 工作流
