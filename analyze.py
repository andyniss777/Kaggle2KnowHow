"""Phase 2: Analyze collected notebooks with Claude API."""
import argparse
import json
import time
from pathlib import Path

from analyze_common import append_text_line, collect_notebook_files, extract_notebook_content, load_existing_json, save_json

RAW_DIR = Path(__file__).parent / "raw"
OUTPUT_DIR = Path(__file__).parent / "extracted_jsons"
FAILED_LOG = OUTPUT_DIR / "failed.log"

# Max chars from each notebook to send to Claude
MAX_CONTENT_CHARS = 8000
DELAY_BETWEEN_CALLS = 2  # seconds
def build_prompt(content: str, competition: str, kernel_ref: str) -> str:
    """Build the analysis prompt for Claude."""
    # Truncate if too long
    if len(content) > MAX_CONTENT_CHARS:
        content = content[:MAX_CONTENT_CHARS] + "\n\n... [truncated]"

    return f"""你是顶级信贷风控建模专家。分析以下Kaggle比赛Notebook，严格按JSON格式提取建模知识，不要输出任何其他内容。

比赛：{competition}
Notebook：{kernel_ref}

Notebook内容：
{content}

输出JSON格式：
{{
  "competition": "{competition}",
  "kernel_ref": "{kernel_ref}",
  "scenario_tag": "一句话描述场景特征",
  "data_characteristics": {{
    "data_type": "单表/多表/时序",
    "sample_size": "大/中/小",
    "imbalance_ratio": "正负样本比例描述",
    "feature_count": "原始特征数量描述"
  }},
  "feature_strategies": [
    {{
      "name": "特征名称",
      "logic": "构造逻辑（可复现）",
      "why_it_works": "业务直觉",
      "importance": "high/medium/low",
      "code_snippet": "核心代码"
    }}
  ],
  "cv_strategy": {{
    "method": "验证方式",
    "split_logic": "切分逻辑",
    "leakage_prevention": "防穿越措施",
    "n_folds": 5
  }},
  "lgb_params": {{
    "final_params": {{}},
    "tuning_order": [],
    "most_sensitive_params": []
  }},
  "xgb_params": {{}},
  "ensemble": {{
    "models": [],
    "method": "",
    "key_insight": ""
  }},
  "key_tricks": [
    {{
      "trick": "名称",
      "description": "具体做法",
      "gain": "提升幅度",
      "essence": "本质是什么"
    }}
  ],
  "pitfalls": [
    {{
      "what": "踩了什么坑",
      "why": "原因",
      "how_to_avoid": "如何避免"
    }}
  ],
  "applicable_when": [],
  "not_applicable_when": []
}}"""


def analyze_notebook(filepath: Path, client):
    """Analyze a single notebook with Claude API."""
    # Determine competition from parent directory name
    competition = filepath.parent.name
    kernel_ref = filepath.stem

    # Check if already analyzed
    output_path = OUTPUT_DIR / f"{competition}__{kernel_ref}.json"
    if output_path.exists():
        print(f"  ⏭️  Already analyzed: {kernel_ref}")
        return load_existing_json(output_path)

    # Extract content
    content = extract_notebook_content(filepath)
    if not content:
        print(f"  ⚠️  Empty content: {kernel_ref}")
        return None

    # Build prompt and call Claude
    prompt = build_prompt(content, competition, kernel_ref)

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4000,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        print(f"  ❌ API error: {e}")
        return None

    # Parse response (handle ThinkingBlock vs TextBlock)
    raw_text = ""
    for block in response.content:
        if hasattr(block, "text"):
            raw_text = block.text
            break
    if not raw_text:
        print(f"  ❌ No text in response (only thinking blocks)")
        return None
    # Try to extract JSON from response
    try:
        # Find JSON boundaries
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start >= 0 and end > start:
            json_str = raw_text[start:end+1]
            result = json.loads(json_str)
        else:
            result = json.loads(raw_text)
    except json.JSONDecodeError:
        print(f"  ❌ Failed to parse JSON response from Claude")
        print(f"  Response preview: {raw_text[:200]}")
        return None

    # Save result
    save_json(output_path, result)

    return result


def run_credit_analysis():
    from anthropic import Anthropic

    client = Anthropic()

    # Collect all notebook files
    notebook_files = collect_notebook_files(RAW_DIR)

    print(f"Found {len(notebook_files)} notebooks to analyze\n")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Clear failed log
    if FAILED_LOG.exists():
        FAILED_LOG.unlink()

    # Analyze each notebook
    results = []
    failures = []
    for i, filepath in enumerate(sorted(notebook_files), 1):
        kernel_name = f"{filepath.parent.name}/{filepath.name}"
        print(f"[{i}/{len(notebook_files)}] Analyzing: {kernel_name}")

        result = analyze_notebook(filepath, client)
        if result:
            results.append(result)
            print(f"  ✅ Done")
        else:
            failures.append(kernel_name)
            append_text_line(FAILED_LOG, kernel_name)
            print(f"  ❌ Failed")

        # Rate limiting
        time.sleep(DELAY_BETWEEN_CALLS)

    # Summary
    print(f"\n{'='*60}")
    print("📊  Analysis Summary")
    print(f"{'='*60}")
    print(f"  Total: {len(notebook_files)}")
    print(f"  Success: {len(results)}")
    print(f"  Failed: {len(failures)}")
    if failures:
        print(f"  Failed list saved to: {FAILED_LOG}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Analyze collected Kaggle notebooks into structured JSON.")
    parser.add_argument("--profile", choices=["credit", "quant"], default="credit")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.profile == "quant":
        from analyze_quant import main as quant_main

        return quant_main()
    return run_credit_analysis()


if __name__ == "__main__":
    raise SystemExit(main())
