"""RAG 反馈闭环 — 变更总结与知识入库

用法:
    from infra.rag_feedback import summarize_changes, write_knowledge

    # 任务收尾时调用
    summary = summarize_changes(
        task_id="psi_refactor",
        changed_files=["skills/common/psi.py"],
        reason="PSI 计算逻辑对齐 reference/psi.py",
        key_points=[
            "替换 min_samples 为 month_min_count 参数",
            "客群改为 top 15 而非全部",
            ...
        ],
    )

    # 审阅确认后写库
    write_knowledge(summary, category="common", filename="psi_calc.md")
"""

import os
import json
import shutil
from datetime import datetime

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RAG_DIR = os.path.join(_PROJECT_ROOT, "rag")
_REVIEW_QUEUE_DIR = os.path.join(_PROJECT_ROOT, "rag_review_queue")


def _format_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def summarize_changes(
    task_id: str,
    changed_files: list,
    reason: str,
    key_points: list,
    modules: list = None,
) -> dict:
    """生成变更总结并打印审阅，返回 summary dict

    Args:
        task_id: 任务标识
        changed_files: 新增/修改的文件列表
        reason: 为什么做这个改动
        key_points: 核心技术要点
        modules: 涉及的功能模块

    Returns:
        summary dict，传给 write_knowledge 写库
    """
    summary = {
        "task_id": task_id,
        "timestamp": _format_ts(),
        "reason": reason,
        "changed_files": changed_files,
        "key_points": key_points,
        "modules": modules or [],
    }

    _print_review(summary)
    return summary


def _print_review(summary: dict):
    """打印审阅摘要"""
    sep = "=" * 56
    print()
    print(sep)
    print("  RAG 变更总结 — 请审阅")
    print(sep)
    print(f"  Task:     {summary['task_id']}")
    print(f"  时间:     {summary['timestamp']}")
    print(f"  原因:     {summary['reason']}")
    print()

    if summary["changed_files"]:
        print("  涉及文件:")
        for f in summary["changed_files"]:
            print(f"    • {f}")
        print()

    if summary.get("modules"):
        print("  功能模块:")
        for m in summary["modules"]:
            print(f"    • {m}")
        print()

    print("  核心要点:")
    for i, p in enumerate(summary["key_points"], 1):
        print(f"    {i}. {p}")
    print()

    print(f"  确认写入: write_knowledge(summary, category='...', filename='...')")
    print(sep)
    print()


def _target_dir(base_dir: str, category: str, scenario_id: str = None) -> str:
    if category == "kaggle":
        return os.path.join(base_dir, "kaggle")
    if category == "scenario":
        if not scenario_id:
            raise ValueError("scenario 类知识必须提供 scenario_id")
        return os.path.join(base_dir, "scenarios", scenario_id)
    return os.path.join(base_dir, category)


def write_knowledge(summary: dict, category: str, filename: str = None,
                    confirmed: bool = False, scenario_id: str = None):
    """审阅确认后将总结写入 rag。

    Args:
        summary: summarize_changes 返回的 dict
        category: 子目录名，如 kaggle / scenarios/few_features
        filename: 文件名（不含路径），如 psi_calc.md。
                  不传则由 task_id 自动生成
    """
    if not confirmed:
        raise ValueError("write_knowledge 需要 confirmed=True，未确认知识不得直接进入 RAG")

    if not filename:
        filename = f"{summary['task_id']}.md"

    target_dir = _target_dir(_RAG_DIR, category, scenario_id=scenario_id)
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, filename)

    content = _format_markdown(summary, category)

    with open(target_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"[rag_feedback] 已写入: {target_path}")
    print()

    # 打印预览
    print("=" * 56)
    print("  写入内容预览")
    print("=" * 56)
    print(content)


def stage_knowledge(summary: dict, category: str, filename: str = None,
                    scenario_id: str = None):
    """将知识候选写入 review queue，等待确认。"""
    if not filename:
        filename = f"{summary['task_id']}.md"

    target_dir = _target_dir(_REVIEW_QUEUE_DIR, category, scenario_id=scenario_id)
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, filename)
    content = _format_markdown(summary, category)
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[rag_feedback] 候选知识已暂存: {target_path}")
    return target_path


def list_pending_knowledge(category: str = None) -> list:
    """列出 review queue 中待确认的知识文件。"""
    if category == "scenario":
        root = os.path.join(_REVIEW_QUEUE_DIR, "scenarios")
    elif category == "kaggle":
        root = os.path.join(_REVIEW_QUEUE_DIR, "kaggle")
    else:
        root = _REVIEW_QUEUE_DIR
    results = []
    if not os.path.exists(root):
        return results
    for dirpath, _, filenames in os.walk(root):
        for fname in sorted(filenames):
            if fname.endswith('.md'):
                results.append(os.path.join(dirpath, fname))
    return results


def approve_pending_knowledge(pending_path: str, category: str = None,
                              filename: str = None, rebuild_index: bool = True) -> str:
    """将 review queue 中的候选知识确认入库到 rag。"""
    if not os.path.exists(pending_path):
        raise FileNotFoundError(f"待确认文件不存在: {pending_path}")

    rel_parts = os.path.relpath(pending_path, _REVIEW_QUEUE_DIR).split(os.sep)
    inferred_category = None
    inferred_scenario_id = None
    if rel_parts and rel_parts[0] == "scenarios":
        inferred_category = "scenario"
        inferred_scenario_id = rel_parts[1] if len(rel_parts) > 2 else None
    elif rel_parts:
        inferred_category = rel_parts[0]
    final_category = category or inferred_category
    if not final_category:
        raise ValueError("无法推断 category，请显式传入")

    final_filename = filename or os.path.basename(pending_path)
    target_dir = _target_dir(_RAG_DIR, final_category, scenario_id=inferred_scenario_id)
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, final_filename)
    shutil.copy2(pending_path, target_path)

    if rebuild_index:
        from core.rag import KnowledgeBase
        KnowledgeBase().build_index(force=True)

    return target_path


def _format_markdown(summary: dict, category: str) -> str:
    """将 summary 格式化为 rag markdown"""
    lines = []

    # 标题
    title = summary.get("title") or _title_from_task(summary["task_id"])
    lines.append(f"# {title}")
    lines.append("")

    # 来源
    modules_str = ", ".join(summary.get("modules", []))
    source_parts = [f"Task: {summary['task_id']}"]
    if modules_str:
        source_parts.append(modules_str)
    lines.append(f"> 来源: {' | '.join(source_parts)}")
    lines.append("")

    # 原因
    lines.append("## 背景")
    lines.append("")
    lines.append(summary["reason"])
    lines.append("")

    # 涉及文件
    if summary["changed_files"]:
        lines.append("## 涉及文件")
        lines.append("")
        for f in summary["changed_files"]:
            lines.append(f"- `{f}`")
        lines.append("")

    # 核心要点
    lines.append("## 核心要点")
    lines.append("")
    for p in summary["key_points"]:
        lines.append(f"- {p}")
    lines.append("")

    # metadata
    lines.append("---")
    lines.append("")
    lines.append(f"_记录时间: {summary['timestamp']}_")

    return "\n".join(lines) + "\n"


def _title_from_task(task_id: str) -> str:
    """task_id 转中文标题: psi_refactor → Psi Refactor"""
    return task_id.replace("_", " ").title()
