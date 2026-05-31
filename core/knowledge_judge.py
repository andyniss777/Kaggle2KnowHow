"""Knowledge Judge — 自动判断本次运行是否应生成知识候选。"""

from __future__ import annotations

from typing import Any, Dict, List

from infra.rag_feedback import summarize_changes, stage_knowledge


def build_knowledge_candidates(run_summary: Dict[str, Any], report: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
    """根据运行摘要和报告生成知识候选。"""
    meta = run_summary.get("meta", {}) or {}
    scenario_rec = meta.get("scenario_recommendation", {}) or {}
    recommended = scenario_rec.get("recommended_scenario")
    dispatched = bool(meta.get("scenario_dispatched", False))
    final_scenario = meta.get("scenario_final")
    dispatch_mode = meta.get("scenario_execution_mode", "recommend_only")
    dispatch_error = meta.get("scenario_dispatch_error")
    guardrails = run_summary.get("guardrails", []) or []

    candidates: List[Dict[str, Any]] = []

    if recommended and dispatched and final_scenario:
        candidates.append({
            "task_id": f"scenario_{final_scenario}_validated",
            "category": "scenario",
            "scenario_id": final_scenario,
            "reason": f"场景 {final_scenario} 被成功推荐并完成接管执行，可沉淀为场景有效性证据",
            "changed_files": [],
            "key_points": [
                f"推荐场景: {recommended}",
                f"最终执行场景: {final_scenario}",
                f"执行模式: {dispatch_mode}",
                "该场景的 entry_conditions 与 workflow 在本次运行中成功命中",
            ],
            "modules": ["scenario_router", final_scenario],
            "filename": f"scenario_{final_scenario}_validated.md",
        })

    if recommended and dispatch_mode == "dispatch" and not dispatched:
        key_points = [
            f"推荐场景: {recommended}",
            "开启了 dispatch，但本次未成功接管执行",
        ]
        if dispatch_error:
            key_points.append(f"失败原因: {dispatch_error}")
        candidates.append({
            "task_id": f"scenario_{recommended}_dispatch_followup",
            "category": "scenario",
            "scenario_id": recommended,
            "reason": f"场景 {recommended} 推荐后未成功接管，需复查 workflow 或入口条件",
            "changed_files": [],
            "key_points": key_points,
            "modules": ["scenario_router", recommended],
            "filename": f"scenario_{recommended}_dispatch_followup.md",
        })

    guardrail_points = [
        f"{item.get('level')}:{item.get('check')} -> {item.get('message')}"
        for item in guardrails if item.get("level") in {"warn", "block"}
    ]
    guardrail_scenario = final_scenario or recommended
    if guardrail_points and guardrail_scenario:
        candidates.append({
            "task_id": "guardrail_feedback",
            "category": "scenario",
            "scenario_id": guardrail_scenario,
            "reason": "本次运行出现 guardrail 警告/阻断，适合作为通用经验候选",
            "changed_files": [],
            "key_points": guardrail_points[:10],
            "modules": ["guardrails"],
            "filename": "guardrail_feedback.md",
        })

    return candidates


def stage_candidates(run_summary: Dict[str, Any], report: Dict[str, Any] | None = None) -> List[str]:
    """生成并暂存知识候选，返回候选文件路径列表。"""
    paths: List[str] = []
    for candidate in build_knowledge_candidates(run_summary, report=report):
        summary = summarize_changes(
            task_id=candidate["task_id"],
            changed_files=candidate.get("changed_files", []),
            reason=candidate["reason"],
            key_points=candidate.get("key_points", []),
            modules=candidate.get("modules", []),
        )
        path = stage_knowledge(
            summary,
            category=candidate.get("category", "scenario"),
            filename=candidate.get("filename"),
            scenario_id=candidate.get("scenario_id"),
        )
        paths.append(path)
    return paths