"""Synthesize quant-finance notebook analyses into RAG documents.

Independent from synthesize.py so that existing credit-risk artifacts are kept as-is.
"""
import json
import os
import time
from collections import Counter
from pathlib import Path

from synthesize_common import load_json_files, write_text

ANTHROPIC_BASE_URL = "https://api.deepseek.com/anthropic"
EXTRACTED_DIR = Path(__file__).parent / "extracted_jsons_quant"
KB_DIR = Path(__file__).parent / "rag" / "kaggle" / "quant_finance"
SKILLS_DIR = KB_DIR / "skills"
SUMMARY_DIR = KB_DIR / "summary"
DECISION_DIR = KB_DIR / "decision_tree"

DIMENSIONS = [
    ("01_problem_taxonomy", "量化交易问题分类"),
    ("02_feature_engineering", "量化交易特征工程"),
    ("03_cv_and_backtest", "验证与回测"),
    ("04_modeling_and_objective", "模型与目标函数"),
    ("05_ensemble_and_execution", "集成与执行层"),
    ("06_pitfalls", "踩坑与反模式"),
]


def load_all_jsons() -> list:
    return load_json_files(EXTRACTED_DIR)


def build_summary(all_jsons: list) -> str:
    parts = [f"共分析 {len(all_jsons)} 个量化交易 Notebook，摘要如下：\n"]
    for index, item in enumerate(all_jsons, 1):
        data_characteristics = item.get("data_characteristics", {}) if isinstance(item, dict) else {}
        validation_strategy = item.get("validation_strategy", {}) if isinstance(item, dict) else {}
        modeling = item.get("modeling", {}) if isinstance(item, dict) else {}
        ensemble = item.get("ensemble", {}) if isinstance(item, dict) else {}
        parts.append(
            f"【方案{index}】比赛:{item.get('competition', '?')} | Notebook:{item.get('kernel_ref', '?')}\n"
            f"  任务:{item.get('task_type', '?')} | 市场范围:{item.get('market_scope', '?')}\n"
            f"  频率:{data_characteristics.get('frequency', '?')} | 数据形态:{data_characteristics.get('data_type', '?')}\n"
            f"  验证:{validation_strategy.get('method', '?')} | 指标对齐:{validation_strategy.get('metric_alignment', '?')}\n"
            f"  模型:{modeling.get('models', [])} | 目标:{modeling.get('objective', '')}\n"
            f"  集成:{ensemble.get('method', '?')} | 执行层:{ensemble.get('execution_layer', '?')}\n"
        )
    return "\n".join(parts)


def call_claude(prompt: str, max_tokens: int = 8000):
    from anthropic import Anthropic

    client = Anthropic(base_url=ANTHROPIC_BASE_URL)
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    for block in response.content:
        if hasattr(block, "text"):
            return block.text
    return None


def group_counter(all_jsons: list, field_getter) -> Counter:
    counter = Counter()
    for item in all_jsons:
        value = field_getter(item)
        if isinstance(value, list):
            for sub_value in value:
                if sub_value:
                    counter[sub_value] += 1
        elif value:
            counter[value] += 1
    return counter


def top_examples(all_jsons: list, predicate, limit: int = 5) -> list:
    examples = []
    for item in all_jsons:
        if predicate(item):
            examples.append(f"- {item.get('competition', '?')} / {item.get('kernel_ref', '?')}")
        if len(examples) >= limit:
            break
    return examples


def render_offline_dimension_doc(filename: str, title: str, all_jsons: list) -> str:
    task_counter = group_counter(all_jsons, lambda item: item.get("task_type"))
    frequency_counter = group_counter(all_jsons, lambda item: item.get("data_characteristics", {}).get("frequency"))
    model_counter = group_counter(all_jsons, lambda item: item.get("modeling", {}).get("models", []))
    validation_counter = group_counter(all_jsons, lambda item: item.get("validation_strategy", {}).get("method"))
    ensemble_counter = group_counter(all_jsons, lambda item: item.get("ensemble", {}).get("method"))

    sections = [
        f"# {title}\n",
        "\n## 离线自动总结说明\n",
        "当前环境缺少远端模型认证，本文档由本地结构化 JSON 自动汇总生成，适合先做知识沉淀与检索，不替代后续人工精修。\n",
        "\n## 高频模式\n",
        "\n### 任务类型\n",
    ]
    for key, count in task_counter.most_common(6):
        sections.append(f"- {key}: {count}\n")

    sections.append("\n### 数据频率\n")
    for key, count in frequency_counter.most_common(6):
        sections.append(f"- {key}: {count}\n")

    sections.append("\n### 主流模型\n")
    for key, count in model_counter.most_common(8):
        sections.append(f"- {key}: {count}\n")

    sections.append("\n### 验证方式\n")
    for key, count in validation_counter.most_common(6):
        sections.append(f"- {key}: {count}\n")

    sections.append("\n### 集成方式\n")
    for key, count in ensemble_counter.most_common(6):
        sections.append(f"- {key}: {count}\n")

    examples_by_file = {
        "01_problem_taxonomy": top_examples(all_jsons, lambda item: True),
        "02_feature_engineering": top_examples(all_jsons, lambda item: bool(item.get("feature_strategies"))),
        "03_cv_and_backtest": top_examples(all_jsons, lambda item: item.get("validation_strategy", {}).get("method") == "time_series_split"),
        "04_modeling_and_objective": top_examples(all_jsons, lambda item: bool(item.get("modeling", {}).get("models"))),
        "05_ensemble_and_execution": top_examples(all_jsons, lambda item: item.get("ensemble", {}).get("method") == "ensemble"),
        "06_pitfalls": top_examples(all_jsons, lambda item: bool(item.get("pitfalls"))),
    }

    sections.append("\n## 代表性方案\n")
    for line in examples_by_file.get(filename, []):
        sections.append(f"{line}\n")

    sections.append("\n## 实战准则\n")
    rules = {
        "01_problem_taxonomy": [
            "先识别输出对象是 action、rank、return 还是 allocation，再决定目标函数与验证框架。",
            "如果比赛存在在线推理 API，优先把问题视为时序增量预测而不是静态 tabular。",
        ],
        "02_feature_engineering": [
            "优先保留 lag、rolling、volatility、imbalance、rank 这类在量化任务中复用度高的特征族。",
            "多资产任务需要同时处理时间维和截面维，单一表格视角通常不够。",
        ],
        "03_cv_and_backtest": [
            "优先使用 time series split、purged split、embargo 等防泄漏验证。",
            "指标必须与比赛评估完全对齐，不能只看通用回归误差。",
        ],
        "04_modeling_and_objective": [
            "树模型仍是高频基线，神经网络更多出现在高维、非线性或在线响应任务。",
            "权重字段出现时必须进入训练和验证，否则离线结果通常失真。",
        ],
        "05_ensemble_and_execution": [
            "量化比赛常见的是 prediction blending，而不是只靠单模型取胜。",
            "执行层要单独考虑 threshold、clipping、rank normalization 和仓位约束。",
        ],
        "06_pitfalls": [
            "最常见错误是时序泄漏、未来函数、CV 与 leaderboard 指标不一致。",
            "当前离线文档来自启发式抽取，复杂代码逻辑仍需补充人工复核。",
        ],
    }
    for line in rules.get(filename, []):
        sections.append(f"- {line}\n")

    sections.append("\n## 速查表\n")
    sections.append("| 维度 | 当前高频结论 |\n")
    sections.append("| --- | --- |\n")
    sections.append(f"| 任务 | {', '.join([f'{k}({v})' for k, v in task_counter.most_common(3)])} |\n")
    sections.append(f"| 模型 | {', '.join([f'{k}({v})' for k, v in model_counter.most_common(3)])} |\n")
    sections.append(f"| 验证 | {', '.join([f'{k}({v})' for k, v in validation_counter.most_common(3)])} |\n")
    return "".join(sections)


def build_dimension_prompt(dimension_title: str, summary: str, n_solutions: int) -> str:
    return f"""你是顶级量化交易建模专家。基于以下 {n_solutions} 个 Kaggle 量化交易方案摘要，归纳【{dimension_title}】的完整方法论。

输入数据：
{summary}

输出要求：
- Markdown 格式
- 每种方法包含：适用条件、不适用条件、具体步骤、量化交易注意事项、出现频次、代码思路
- 末尾附方法速查表
- 频次很低的方法标记为【待验证】
- 必须强调时序、风险约束、后处理、指标对齐"""


def generate_stats(all_jsons: list):
    task_counter = Counter(item.get("task_type", "unknown") for item in all_jsons)
    frequency_counter = Counter(item.get("data_characteristics", {}).get("frequency", "unknown") for item in all_jsons)
    lines = [
        "# 量化交易 Notebook 处理统计\n",
        f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"总方案数：{len(all_jsons)}\n",
        "\n## 任务类型分布\n",
    ]
    for key, count in task_counter.most_common():
        lines.append(f"- {key}: {count}\n")
    lines.append("\n## 频率分布\n")
    for key, count in frequency_counter.most_common():
        lines.append(f"- {key}: {count}\n")
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    write_text(SUMMARY_DIR / "stats_auto.md", "".join(lines))


def main():
    SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    DECISION_DIR.mkdir(parents=True, exist_ok=True)
    all_jsons = load_all_jsons()
    if not all_jsons:
        print("no quant jsons found")
        return

    summary = build_summary(all_jsons)
    write_text(SUMMARY_DIR / "cross_solution_summary_auto.txt", summary)

    has_api_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("DEEPSEEK_API_KEY"))

    for filename, title in DIMENSIONS:
        if has_api_key:
            prompt = build_dimension_prompt(title, summary, len(all_jsons))
            content = call_claude(prompt)
        else:
            content = render_offline_dimension_doc(filename, title, all_jsons)
        if content:
            write_text(SKILLS_DIR / f"{filename}_auto.md", content)

    generate_stats(all_jsons)


if __name__ == "__main__":
    main()