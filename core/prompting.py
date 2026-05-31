"""Prompt 资产加载与渲染。

负责：
1. 读取 system prompt 文件
2. 读取统一 context template 与阶段 template
3. 深合并运行时上下文
4. 输出可直接发给模型的 payload
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "agents" / "prompts"
STAGE_TEMPLATES_DIR = PROMPTS_DIR / "stage_templates"

SYSTEM_PROMPT_FILES = {
    "scenario": PROMPTS_DIR / "scenario_system.md",
    "kaggle": PROMPTS_DIR / "kaggle_system.md",
    "hybrid": PROMPTS_DIR / "hybrid_system.md",
}


def _read_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Prompt 文件不存在: {path}")
    return path.read_text(encoding="utf-8").strip()


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Prompt 模板不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML 模板必须是 dict: {path}")
    return data


def _deep_merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _ensure_prompt_contract(context: dict) -> dict:
    """保证 context prompt 具备统一骨架，避免上层只传局部字段时结构缺失。"""
    normalized = deepcopy(context)

    normalized.setdefault("task", {})
    normalized["task"].setdefault("task_id", "")
    normalized["task"].setdefault("success_criteria", [])

    normalized.setdefault("rag_context", {})
    normalized["rag_context"].setdefault("retrieval_goal", "")
    normalized["rag_context"].setdefault("query", "")
    normalized["rag_context"].setdefault("categories", [])
    normalized["rag_context"].setdefault("top_knowledge", [])
    normalized["rag_context"].setdefault("caveats", [])
    normalized["rag_context"].setdefault("ignored_conflicts", [])

    normalized.setdefault("conversation_summary", {})
    normalized["conversation_summary"].setdefault("completed_steps", [])
    normalized["conversation_summary"].setdefault("confirmed_decisions", [])
    normalized["conversation_summary"].setdefault("rejected_options", [])
    normalized["conversation_summary"].setdefault("pending_questions", [])
    normalized["conversation_summary"].setdefault("user_preferences_in_this_run", [])
    normalized["conversation_summary"].setdefault("important_changes_since_start", [])

    if normalized["rag_context"].get("top_knowledge"):
        enriched = []
        for item in normalized["rag_context"]["top_knowledge"]:
            if not isinstance(item, dict):
                enriched.append({
                    "title": str(item),
                    "source": "",
                    "key_takeaway": "",
                    "relevance_to_current_stage": "",
                })
                continue
            enriched.append({
                "title": item.get("title", ""),
                "source": item.get("source", ""),
                "key_takeaway": item.get("key_takeaway", ""),
                "relevance_to_current_stage": item.get("relevance_to_current_stage", ""),
            })
        normalized["rag_context"]["top_knowledge"] = enriched

    return normalized


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _to_builtin(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_builtin(v) for v in value]
    if isinstance(value, tuple):
        return [_to_builtin(v) for v in value]

    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            return item_method()
        except Exception:
            return value
    return value


def load_system_prompt(agent_type: str) -> str:
    if agent_type not in SYSTEM_PROMPT_FILES:
        raise ValueError(f"不支持的 agent_type: {agent_type}")
    return _read_text(SYSTEM_PROMPT_FILES[agent_type])


def load_context_template(stage_name: Optional[str] = None) -> dict:
    base = _read_yaml(PROMPTS_DIR / "context_template.yaml")
    if not stage_name:
        return base
    stage_path = STAGE_TEMPLATES_DIR / f"{stage_name}_context.yaml"
    if not stage_path.exists():
        return base
    stage = _read_yaml(stage_path)
    return _deep_merge(base, stage)


def build_context(stage_name: Optional[str] = None,
                  runtime_context: Optional[dict] = None) -> dict:
    template = load_context_template(stage_name=stage_name)
    merged = _deep_merge(template, runtime_context or {})
    return _ensure_prompt_contract(merged)


def render_context_yaml(stage_name: Optional[str] = None,
                        runtime_context: Optional[dict] = None) -> str:
    merged = build_context(stage_name=stage_name, runtime_context=runtime_context)
    merged = _to_builtin(merged)
    return yaml.safe_dump(merged, allow_unicode=True, sort_keys=False)


def build_prompt_payload(agent_type: str,
                         stage_name: Optional[str] = None,
                         runtime_context: Optional[dict] = None) -> dict:
    return {
        "system_prompt": load_system_prompt(agent_type),
        "context_prompt": render_context_yaml(
            stage_name=stage_name,
            runtime_context=runtime_context,
        ),
        "metadata": {
            "agent_type": agent_type,
            "stage_name": stage_name or "default",
        },
    }