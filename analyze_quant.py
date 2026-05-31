"""Analyze collected quant-finance notebooks into structured JSON.

Independent from analyze.py to avoid touching existing credit-risk workflow.
"""
import json
import os
import re
import time
from pathlib import Path

from analyze_common import append_text_line, collect_notebook_files, extract_notebook_content, load_existing_json, save_json

ANTHROPIC_BASE_URL = "https://api.deepseek.com/anthropic"
RAW_DIR = Path(__file__).parent / "raw" / "quant_finance"
OUTPUT_DIR = Path(__file__).parent / "extracted_jsons_quant"
FAILED_LOG = OUTPUT_DIR / "failed.log"
FAILED_DETAIL_LOG = OUTPUT_DIR / "failed_detail.log"
MAX_CONTENT_CHARS = 10000
DELAY_BETWEEN_CALLS = 2

TASK_TYPE_HINTS = {
    "allocation": ["allocation", "leverage", "sharpe", "exposure", "position"],
    "ranking": ["rank", "ranking", "portfolio", "pearson", "spearman"],
    "volatility": ["volatility", "rmspe", "realized volatility"],
    "news": ["news", "sentiment", "headline", "thomson reuters"],
    "action": ["action", "utility", "trade", "trading opportunity"],
    "regression": ["target", "responder", "return", "forecast", "mae", "r2"],
}

MODEL_HINTS = [
    ("lightgbm", "LightGBM"),
    ("lgbm", "LightGBM"),
    ("xgboost", "XGBoost"),
    ("xgb", "XGBoost"),
    ("catboost", "CatBoost"),
    ("tabnet", "TabNet"),
    ("lstm", "LSTM"),
    ("keras", "KerasNN"),
    ("pytorch", "PyTorchNN"),
    ("transformer", "Transformer"),
    ("ridge", "Ridge"),
]


def detect_task_type(text: str) -> str:
    lowered = text.lower()
    for task_type, keywords in TASK_TYPE_HINTS.items():
        if any(keyword in lowered for keyword in keywords):
            return task_type
    return "regression"


def detect_market_scope(competition: str, text: str) -> str:
    lowered = f"{competition} {text}".lower()
    if "news" in lowered:
        return "news_multimodal"
    if any(keyword in lowered for keyword in ["cross section", "rank", "portfolio", "jpx", "ubiquant"]):
        return "cross_section"
    if any(keyword in lowered for keyword in ["crypto", "multi asset", "asset_id", "14 assets"]):
        return "multi_asset"
    return "single_asset"


def detect_frequency(competition: str, text: str) -> str:
    lowered = f"{competition} {text}".lower()
    if any(keyword in lowered for keyword in ["tick", "order book", "auction", "high-frequency", "timestamp"]):
        return "minute"
    if any(keyword in lowered for keyword in ["daily", "s&p 500", "jpx", "market timing"]):
        return "daily"
    return "mixed"


def detect_data_type(competition: str, text: str) -> str:
    lowered = f"{competition} {text}".lower()
    if "news" in lowered:
        return "news_panel"
    if any(keyword in lowered for keyword in ["order book", "auction", "book", "trade"]):
        return "order_book"
    if any(keyword in lowered for keyword in ["financials", "options", "prices", "secondary_prices"]):
        return "multi_table"
    return "tabular"


def detect_models(text: str) -> list:
    lowered = text.lower()
    found = []
    for keyword, label in MODEL_HINTS:
        if keyword in lowered and label not in found:
            found.append(label)
    return found or ["LightGBM"]


def extract_code_snippet(text: str, keyword: str) -> str:
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if keyword in line.lower():
            return "\n".join(lines[idx:idx + 6])[:600]
    return ""


def build_heuristic_result(filepath: Path, competition: str, kernel_ref: str, content: str) -> dict:
    lowered = content.lower()
    task_type = detect_task_type(content)
    models = detect_models(content)
    feature_names = []
    for keyword in ["lag", "rolling", "volatility", "imbalance", "rank", "feature", "news", "target", "weight"]:
        if keyword in lowered and keyword not in feature_names:
            feature_names.append(keyword)

    validation_method = "time_series_split" if any(k in lowered for k in ["cv", "time series", "purged", "embargo", "fold"]) else "holdout"
    ensemble_method = "ensemble" if "ensemble" in lowered or len(models) > 1 else "single_model"

    return {
        "competition": competition,
        "kernel_ref": kernel_ref,
        "task_type": task_type,
        "market_scope": detect_market_scope(competition, content),
        "data_characteristics": {
            "frequency": detect_frequency(competition, content),
            "data_type": detect_data_type(competition, content),
            "online_constraint": "time_series_api" if "api" in lowered or "env.predict" in lowered else "code_competition",
            "sample_weight_used": "weight" in lowered or "sample_weight" in lowered,
        },
        "feature_strategies": [
            {
                "name": name,
                "logic": f"Notebook 中明确出现 {name} 相关特征或处理逻辑。",
                "why_it_works": "该类特征直接对应量化交易中的时序、截面或微观结构信号。",
                "scope": "time_series" if name in {"lag", "rolling", "volatility", "target", "weight"} else "cross_section",
                "code_snippet": extract_code_snippet(content, name),
            }
            for name in feature_names[:5]
        ],
        "validation_strategy": {
            "method": validation_method,
            "split_logic": "从 notebook 文本中检测到时序/折数关键词，推断为时间序列或分折验证。",
            "leakage_prevention": "优先保留 purged/embargo/time split 等做法；未检测到时标记为需人工复核。",
            "metric_alignment": "依据比赛与 notebook 提及的 utility/sharpe/pearson/mae/r2 等指标做对齐。",
        },
        "modeling": {
            "models": models,
            "objective": f"基于 {task_type} 任务的 notebook 启发式推断目标。",
            "sample_weight_handling": "检测到 weight 相关字段" if ("weight" in lowered or "sample_weight" in lowered) else "未明显检测到 sample weight 处理",
            "post_processing": [
                item for item in [
                    "rank normalization" if "rank" in lowered else "",
                    "thresholding" if "threshold" in lowered or "action" in lowered else "",
                    "clipping" if "clip" in lowered else "",
                    "ensemble blending" if "ensemble" in lowered else "",
                ] if item
            ],
        },
        "ensemble": {
            "method": ensemble_method,
            "why": "Notebook 文本中出现 ensemble/blend 或多模型关键词。" if ensemble_method == "ensemble" else "未检测到明显集成线索。",
            "execution_layer": "prediction blending" if ensemble_method == "ensemble" else "single model inference",
        },
        "execution_constraints": [
            "time_series_api" if "env.predict" in lowered else "notebook_runtime_limit",
            "internet_disabled" if "internet access disabled" in lowered else "competition_runtime_limit",
        ],
        "key_tricks": [
            {
                "trick": "heuristic_keyword_summary",
                "description": "从 notebook 文本中提取高频建模关键词并转成结构化摘要。",
                "gain": "在无 API key 环境下仍可继续构建基础知识库。",
                "essence": "先保留可验证的显式信息，再由后续汇总阶段做共性抽象。",
            }
        ],
        "pitfalls": [
            {
                "what": "当前结果来自本地启发式抽取而非 LLM 深度理解。",
                "why": "环境中缺少 API 认证，无法调用远端模型做语义提炼。",
                "how_to_avoid": "补齐 API key 后重跑 analyze_quant.py 获得更高质量抽取。",
            }
        ],
        "applicable_when": [
            "需要离线先构建基础结构化知识库",
            "需要快速统计 notebook 中显式出现的模型/验证/特征关键词",
        ],
        "not_applicable_when": [
            "需要精细归纳复杂代码隐含逻辑",
            "需要高质量自然语言提炼和方法抽象",
        ],
        "extraction_mode": "heuristic",
    }


def build_prompt(content: str, competition: str, kernel_ref: str) -> str:
    if len(content) > MAX_CONTENT_CHARS:
        content = content[:MAX_CONTENT_CHARS] + "\n\n... [truncated]"

    return f"""你是顶级量化交易建模专家。分析以下 Kaggle Notebook，严格按 JSON 输出结构化建模知识，不要输出其他内容。

比赛：{competition}
Notebook：{kernel_ref}

Notebook 内容：
{content}

输出 JSON 格式：
{{
  "competition": "{competition}",
  "kernel_ref": "{kernel_ref}",
  "task_type": "action/regression/ranking/allocation/volatility/news",
  "market_scope": "single_asset/multi_asset/cross_section/news_multimodal",
  "data_characteristics": {{
    "frequency": "tick/second/minute/daily/mixed",
    "data_type": "tabular/order_book/multi_table/news_panel",
    "online_constraint": "time_series_api/code_competition/offline_only",
    "sample_weight_used": true
  }},
  "feature_strategies": [
    {{
      "name": "特征名称",
      "logic": "构造逻辑",
      "why_it_works": "为什么可能有效",
      "scope": "time_series/cross_section/microstructure/news/cross_asset",
      "code_snippet": "核心代码"
    }}
  ],
  "validation_strategy": {{
    "method": "验证方式",
    "split_logic": "切分逻辑",
    "leakage_prevention": "防泄漏方法",
    "metric_alignment": "如何对齐比赛指标"
  }},
  "modeling": {{
    "models": [],
    "objective": "",
    "sample_weight_handling": "",
    "post_processing": []
  }},
  "ensemble": {{
    "method": "",
    "why": "",
    "execution_layer": ""
  }},
  "execution_constraints": [""],
  "key_tricks": [
    {{
      "trick": "名称",
      "description": "具体做法",
      "gain": "收益或作用",
      "essence": "本质"
    }}
  ],
  "pitfalls": [
    {{
      "what": "踩坑点",
      "why": "原因",
      "how_to_avoid": "避免方法"
    }}
  ],
  "applicable_when": [],
  "not_applicable_when": []
}}"""


def append_failure_detail(kernel_name: str, reason: str):
    append_text_line(FAILED_DETAIL_LOG, f"[{kernel_name}] {reason}")


def analyze_notebook(filepath: Path, client):
    competition = filepath.parent.name
    kernel_ref = filepath.stem
    kernel_name = f"{competition}/{filepath.name}"
    output_path = OUTPUT_DIR / f"{competition}__{kernel_ref}.json"
    if output_path.exists():
        return load_existing_json(output_path)

    content = extract_notebook_content(filepath)
    if not content:
        return None

    def save_result(result: dict):
        save_json(output_path, result)
        return result

    has_api_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("DEEPSEEK_API_KEY"))
    if not has_api_key:
        return save_result(build_heuristic_result(filepath, competition, kernel_ref, content))

    prompt = build_prompt(content, competition, kernel_ref)
    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=5000,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:
        append_failure_detail(kernel_name, f"api_error: {exc}")
        return save_result(build_heuristic_result(filepath, competition, kernel_ref, content))

    raw_text = ""
    for block in response.content:
        if hasattr(block, "text"):
            raw_text = block.text
            break
    if not raw_text:
        append_failure_detail(kernel_name, "empty_text_response")
        return save_result(build_heuristic_result(filepath, competition, kernel_ref, content))

    try:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        parsed = json.loads(raw_text[start:end + 1] if start >= 0 and end > start else raw_text)
    except json.JSONDecodeError:
        append_failure_detail(kernel_name, f"json_parse_error: {raw_text[:400].replace(chr(10), ' ')}")
        return save_result(build_heuristic_result(filepath, competition, kernel_ref, content))

    parsed.setdefault("extraction_mode", "llm")
    return save_result(parsed)


def main():
    from anthropic import Anthropic

    client = Anthropic(base_url=ANTHROPIC_BASE_URL)
    notebook_files = collect_notebook_files(RAW_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if FAILED_LOG.exists():
        FAILED_LOG.unlink()
    if FAILED_DETAIL_LOG.exists():
        FAILED_DETAIL_LOG.unlink()

    for index, filepath in enumerate(sorted(notebook_files), 1):
        print(f"[{index}/{len(notebook_files)}] analyzing {filepath.parent.name}/{filepath.name}")
        result = analyze_notebook(filepath, client)
        if result is None:
            append_text_line(FAILED_LOG, f"{filepath.parent.name}/{filepath.name}")
        time.sleep(DELAY_BETWEEN_CALLS)


if __name__ == "__main__":
    main()