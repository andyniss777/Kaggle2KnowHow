"""Phase 3: Cross-solution synthesis — generate knowledge base documents."""
import argparse
import os
import json
import time
from pathlib import Path
from typing import List

from synthesize_common import extract_first_n_methods, load_json_files, write_text

# DeepSeek Anthropic-compatible endpoint
ANTHROPIC_BASE_URL = "https://api.deepseek.com/anthropic"

EXTRACTED_DIR = Path(__file__).parent / "extracted_jsons"
KB_DIR = Path(__file__).parent / "rag"
SKILLS_DIR = KB_DIR / "kaggle" / "skills"
SUMMARY_DIR = KB_DIR / "kaggle" / "summary"
DECISION_DIR = KB_DIR / "kaggle" / "decision_tree"

DIMENSIONS = [
    ("01_eda_methods", "EDA与数据处理方法"),
    ("02_feature_engineering", "特征工程方法"),
    ("03_cv_strategy", "CV验证方案"),
    ("04_lgb_tuning", "LGB调参方法"),
    ("05_ensemble_methods", "集成方法"),
    ("06_pitfalls", "踩坑与反模式"),
]


def load_all_jsons() -> list:
    """Load all extracted JSON files."""
    return load_json_files(EXTRACTED_DIR)


def build_summary(all_jsons: list) -> str:
    """Compress all JSONs into a concise summary for the synthesis prompt."""

    def safe_get(obj, key, default=None):
        """Safely get a key from a potentially-None dict."""
        if obj is None or not isinstance(obj, dict):
            return default
        val = obj.get(key, default)
        return default if val is None else val

    def safe_len(obj):
        return len(obj) if obj and isinstance(obj, (list, dict)) else 0

    parts = [f"共分析 {len(all_jsons)} 个Notebook，以下为每个方案的摘要：\n"]

    for i, j in enumerate(all_jsons, 1):
        comp = j.get("competition", "?") if j else "?"
        kernel = j.get("kernel_ref", "?") if j else "?"
        dc = j.get("data_characteristics", {}) if j else {}
        cv = j.get("cv_strategy") if j else {}
        lgb = j.get("lgb_params") if j else {}
        xgb = j.get("xgb_params") if j else {}
        ens = j.get("ensemble") if j else {}

        piece = (
            f"【方案{i}】比赛:{comp} | Notebook:{kernel}\n"
            f"  场景:{safe_get(j, 'scenario_tag', '?')}\n"
            f"  数据类型:{safe_get(dc, 'data_type', '?')}"
            f" | 样本量:{safe_get(dc, 'sample_size', '?')}"
            f" | 不平衡:{safe_get(dc, 'imbalance_ratio', '?')}\n"
            f"  CV:{safe_get(cv, 'method', '?')}"
            f" | folds:{safe_get(cv, 'n_folds', '?')}\n"
            f"  LGB参数:{json.dumps(safe_get(lgb, 'final_params', {}), ensure_ascii=False)[:200]}\n"
            f"  XGB参数:{json.dumps(xgb if isinstance(xgb, dict) else {}, ensure_ascii=False)[:200]}\n"
            f"  集成:{safe_get(ens, 'method', '?')} | {str(safe_get(ens, 'key_insight', ''))[:100]}\n"
            f"  特征策略数:{safe_len(j.get('feature_strategies', []))}\n"
            f"  Tricks:{safe_len(j.get('key_tricks', []))} | Pitfalls:{safe_len(j.get('pitfalls', []))}\n"
        )

        # Add top 3 features
        for feat in (j.get('feature_strategies') or [])[:3]:
            piece += (
                f"    - [{safe_get(feat, 'importance', '')}] {safe_get(feat, 'name', '')}: "
                f"{str(safe_get(feat, 'logic', ''))[:80]}\n"
            )

        # Add top tricks
        for trick in (j.get('key_tricks') or [])[:2]:
            piece += (
                f"    - Trick: {safe_get(trick, 'trick', '')} → {str(safe_get(trick, 'description', ''))[:80]}\n"
            )

        # Add pitfalls
        for pit in (j.get('pitfalls') or [])[:1]:
            piece += f"    - Pitfall: {str(safe_get(pit, 'what', ''))[:80]}\n"

        piece += "\n"
        parts.append(piece)

    return "".join(parts)


def build_dimension_prompt(
    dimension_name: str, dimension_title: str, summary: str, n_solutions: int
) -> str:
    """Build the prompt for a specific dimension."""
    return f"""你是一位顶级信贷风控建模专家。基于以下 {n_solutions} 个Kaggle金银牌方案的提取结果，归纳【{dimension_title}】的完整方法论。

输入数据（所有方案的压缩摘要）：
{summary}

输出要求：
- Markdown格式，可直接作为建模知识库文档
- 每种方法包含：
  1. 适用条件 / 2. 不适用条件 / 3. 具体步骤 /
  4. 信贷风控注意事项⚠️ / 5. 出现频次★ / 6. 代码片段
- 末尾附方法速查表（表格）
- 频次<2个方案的标注【待验证】
- 不要泛泛而谈，要可操作
- 尽可能多地从输入方案中提取具体方法

请严格围绕【{dimension_title}】主题进行分析，不要输出无关内容。"""


def call_claude(prompt: str, max_tokens: int = 8000):
    """Call Claude via DeepSeek Anthropic-compatible endpoint."""
    from anthropic import Anthropic

    client = Anthropic(
        base_url=ANTHROPIC_BASE_URL,
    )

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        print(f"  ❌ API call failed: {e}")
        return None

    # Extract text from response (handle ThinkingBlock)
    for block in response.content:
        if hasattr(block, "text"):
            return block.text
    return None


def generate_decision_tree(all_jsons: list):
    """Generate the method selection guide."""
    prompt = f"""你是一位顶级信贷风控建模专家。基于以下 {len(all_jsons)} 个Kaggle比赛方案的分析结果，生成一份【方法选择指南】。

这些方案来自多个信贷风控比赛（Home Credit Default Risk, AMEX Default Prediction等），涵盖不同的数据场景。

输入数据（所有方案的压缩摘要）：
{build_summary(all_jsons)}

输出要求：
- Markdown格式
- 以决策树的形式，根据不同的数据场景（如：单表vs多表、大样本vs小样本、是否时序、不平衡程度等）推荐对应的方法组合
- 包含：EDA方法选择、特征工程策略选择、CV方案选择、模型选择、调参策略
- 每种选择给出理由和注意事项
- 要可操作，每个分支给出明确结论"""

    content = call_claude(prompt, max_tokens=8000)
    if content:
        path = DECISION_DIR / "method_selection_guide.md"
        write_text(path, content)
        print(f"  ✅ Generated method_selection_guide.md")
    else:
        print(f"  ❌ Failed to generate method_selection_guide.md")


def generate_stats(all_jsons: list):
    """Generate processing statistics report."""
    competitions = {}
    for j in all_jsons:
        comp = j.get("competition", "unknown")
        if comp not in competitions:
            competitions[comp] = {"count": 0, "kernels": []}
        competitions[comp]["count"] += 1
        competitions[comp]["kernels"].append(j.get("kernel_ref", "?"))

    lines = [
        "# 处理统计报告\n",
        f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"总方案数：{len(all_jsons)}\n",
        "---\n",
        "## 各比赛处理情况\n",
    ]

    for comp, info in sorted(competitions.items()):
        lines.append(f"### {comp}\n")
        lines.append(f"- Notebook数：{info['count']}\n")
        lines.append("- 来源：\n")
        for k in info["kernels"]:
            lines.append(f"  - {k}\n")
        lines.append("\n")

    lines.append("## 方案维度统计\n")

    def safe_cv_method(j):
        cv = j.get("cv_strategy")
        return cv.get("method", "?") if isinstance(cv, dict) else "?"

    def safe_ensemble_method(j):
        e = j.get("ensemble")
        return e.get("method", "?") if isinstance(e, dict) else "?"

    def safe_data_type(j):
        dc = j.get("data_characteristics")
        return dc.get("data_type", "?") if isinstance(dc, dict) else "?"

    dims = {
        "CV方法": [safe_cv_method(j) for j in all_jsons],
        "集成方法": [safe_ensemble_method(j) for j in all_jsons],
        "数据场景": [safe_data_type(j) for j in all_jsons],
    }
    for dim, values in dims.items():
        from collections import Counter
        counter = Counter(values)
        lines.append(f"- {dim}分布：\n")
        for val, cnt in counter.most_common():
            lines.append(f"  - {val}: {cnt}次\n")
        lines.append("\n")

    path = SUMMARY_DIR / "stats.md"
    write_text(path, "".join(lines))
    print(f"  ✅ Generated stats.md")


def run_credit_synthesis():
    # Create directories
    SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    DECISION_DIR.mkdir(parents=True, exist_ok=True)

    # Load all JSONs
    print("Loading extracted JSONs...")
    all_jsons = load_all_jsons()
    print(f"  Loaded {len(all_jsons)} analysis results")

    if not all_jsons:
        print("  ❌ No JSON files found!")
        return

    # Build summary
    print("Building cross-solution summary...")
    summary = build_summary(all_jsons)
    summary_path = SUMMARY_DIR / "cross_solution_summary.txt"
    write_text(summary_path, summary)
    print(f"  Summary written ({len(summary)} chars)")

    # Generate each dimension
    generated_files = []
    for filename, title in DIMENSIONS:
        print(f"\n{'='*60}")
        print(f"📝  Generating: {title} ({filename})")
        print(f"{'='*60}")

        prompt = build_dimension_prompt(filename, title, summary, len(all_jsons))
        content = call_claude(prompt, max_tokens=8000)

        if content:
            filepath = SKILLS_DIR / f"{filename}.md"
            write_text(filepath, content)
            generated_files.append(filepath)

            # Extract first 5 methods for user review
            top_methods = extract_first_n_methods(content, 5)
            print(f"  ✅ Generated ({len(content)} chars)")
            print(f"\n  📋 Top methods in this document:")
            for i, m in enumerate(top_methods, 1):
                print(f"    {i}. {m}")
            print(f"\n  ⏸️  Pausing for your review...")
            print(f"  (File: skills/{filename}.md)")
        else:
            print(f"  ❌ Failed to generate {filename}")

        # Small delay between dimensions
        if filename != DIMENSIONS[-1][0]:
            time.sleep(1)

    # Generate auxiliary documents
    print(f"\n{'='*60}")
    print("📊  Generating auxiliary documents")
    print(f"{'='*60}")
    generate_decision_tree(all_jsons)
    generate_stats(all_jsons)

    # Final summary
    print(f"\n{'='*60}")
    print("🎉  Knowledge Base Generation Complete!")
    print(f"{'='*60}")
    print(f"  Skills documents: {len(generated_files)}/6 generated")
    for fp in generated_files:
        print(f"    ✅ {fp.relative_to(KB_DIR)}")
    print(f"  Summary: summary/cross_solution_summary.txt")
    print(f"  Stats: summary/stats.md")
    print(f"  Decision guide: decision_tree/method_selection_guide.md")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Synthesize extracted Kaggle JSON into RAG documents.")
    parser.add_argument("--profile", choices=["credit", "quant"], default="credit")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.profile == "quant":
        from synthesize_quant import main as quant_main

        return quant_main()
    return run_credit_synthesis()


if __name__ == "__main__":
    raise SystemExit(main())
