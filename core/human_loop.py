"""Human-in-the-Loop — 关键步骤暂停，展示结果给人确认后再执行。

支持：
1. 常规步骤确认
2. 场景 pipeline 的步骤级决策（继续 / 重跑 / 修改后重跑 / 沉淀 / 退出）
3. 手动提交知识候选到 review queue
"""
import sys
from dataclasses import dataclass
from typing import Optional, List, Any, Callable
from .logger import logger


class StepInterrupted(Exception):
    """用户选择中断流程"""
    pass


@dataclass
class StepDecision:
    action: str
    reason: str = ""
    save_requested: bool = False


def _append_ctx_meta(ctx, key: str, value):
    if not ctx:
        return
    current = ctx._meta.get(key, [])
    if not isinstance(current, list):
        current = [current]
    current.append(value)
    ctx.set_meta(key, current)


def _record_human_loop(agent: Any, step_name: str, decision: StepDecision):
    ctx = getattr(agent, "ctx", None) if agent else None
    if not ctx:
        return
    ctx.set_meta("last_user_decision", decision.action)
    _append_ctx_meta(ctx, "completed_steps", step_name)
    _append_ctx_meta(ctx, "confirmed_decisions", {
        "step": step_name,
        "action": decision.action,
        "reason": decision.reason,
    })
    if decision.action == "rerun" and decision.reason:
        _append_ctx_meta(ctx, "important_changes_since_start", {
            "step": step_name,
            "change_reason": decision.reason,
        })


def confirm(step_name: str, summary: str, detail_path: Optional[str] = None,
            auto_yes: bool = False, agent: Any = None) -> StepDecision:
    """暂停并等待用户确认

    支持命令:
      y/yes → 继续
      n/no  → 中断
      r/report → 重看报告
    s/save/沉淀 → 将当前步骤知识保存到 review queue（需 agent 实例）
      q/quit → 退出程序

    Args:
        step_name: 步骤名称
        summary: 展示给用户的摘要信息
        detail_path: 详细结果文件路径（供用户审查）
        auto_yes: 如果为 True，跳过确认自动继续
        agent: 可选，传入 ModelingAgent 实例以支持 's' 命令保存知识

    Raises:
        StepInterrupted: 如果用户选择中断
    """
    save_cb = None
    if agent and hasattr(agent, '_save_knowledge'):
        save_cb = agent._save_knowledge

    decision = workflow_step_gate(
        step_name=step_name,
        summary=summary,
        detail_path=detail_path,
        auto_yes=auto_yes,
        save_knowledge=save_cb,
        allow_rerun=True,
        allow_edit=True,
        allow_view_report=True,
    )
    _record_human_loop(agent, step_name, decision)
    return decision


def step_summary(step_name: str, ctx, artifacts: Optional[List[str]] = None,
                 auto_yes: bool = False, agent: Any = None) -> StepDecision:
    """步骤完成后的标准 human-in-the-loop 流程

    1. 打印已生成的 artifacts
    2. 等待用户确认（支持沉淀知识）

    Args:
        step_name: 步骤名称
        ctx: RunContext 实例
        artifacts: 步骤产出的 artifact 名称列表
        auto_yes: 自动确认
        agent: 可选，传入 agent 实例以支持知识沉淀
    """
    lines = [f"  步骤 '{step_name}' 已完成，产出:"]
    if artifacts:
        for name in artifacts:
            path = ctx.get_artifact(name) if ctx else None
            if path:
                lines.append(f"    - {name}: {path}")
    summary = "\n".join(lines)
    detail_path = None
    if artifacts:
        for name in artifacts:
            path = ctx.get_artifact(name) if ctx else None
            if path:
                detail_path = path
                break
    return confirm(step_name, summary, detail_path=detail_path,
                   auto_yes=auto_yes, agent=agent)


def workflow_step_gate(step_name: str, summary: str,
                       detail_path: Optional[str] = None,
                       auto_yes: bool = False,
                       save_knowledge: Optional[Callable[[str, str], Any]] = None,
                       allow_rerun: bool = True,
                       allow_edit: bool = True,
                       allow_view_report: bool = False) -> StepDecision:
    """场景 pipeline 步骤级决策。

    支持命令：
      y/yes/enter → 继续下一步
            r/rerun     → 直接重跑当前步骤
            e/edit      → 用户先修改配置/代码，再重跑当前步骤
      s/save      → 将当前步骤经验提交到知识候选，然后回到决策
            v/view      → 查看详细结果
      q/quit/n/no → 终止流程
    """
    if auto_yes:
        logger.info(f"[Auto] pipeline 步骤 '{step_name}' 自动进入下一步")
        return StepDecision(action="continue")

    print("\n" + "=" * 60)
    print(f"  【步骤确认】{step_name}")
    print("=" * 60)
    print(summary)
    if detail_path:
        print(f"  📂 详细结果: {detail_path}")
    if save_knowledge:
        print("  💡 输入 s 可将本步经验提交到待确认知识队列")
    print("-" * 60)

    action_parts = ["y=继续"]
    if allow_rerun:
        action_parts.append("r=重跑")
    if allow_edit:
        action_parts.append("e=修改后重跑")
    if save_knowledge:
        action_parts.append("s=沉淀")
    if allow_view_report:
        action_parts.append("v=查看结果")
    action_parts.append("q=退出")
    prompt = f"  下一步动作？({' '.join(action_parts)}): "
    while True:
        choice = input(prompt).strip().lower()
        if choice in ("", "y", "yes"):
            return StepDecision(action="continue")
        if allow_rerun and choice in ("r", "rerun"):
            return StepDecision(action="rerun", reason="用户要求直接重跑当前步骤")
        if allow_edit and choice in ("e", "edit"):
            reason = input("  本次要修改什么，为什么要重跑: ").strip()
            if save_knowledge:
                save_choice = input("  这次修改是否值得沉淀为知识候选？(y/n): ").strip().lower()
                if save_choice in ("y", "yes"):
                    title = input("  知识标题: ").strip() or f"步骤经验: {step_name}"
                    content = reason or summary
                    try:
                        save_knowledge(title, content)
                    except Exception as e:
                        print(f"  知识沉淀失败: {e}")
            print("  请先修改相关配置/代码，修改完成后回车重跑当前步骤。")
            input("  按 Enter 继续重跑当前步骤... ")
            return StepDecision(action="rerun", reason=reason)
        if choice in ("s", "save", "沉淀"):
            if not save_knowledge:
                print("  当前步骤不支持知识沉淀")
                continue
            title = input("  知识标题: ").strip() or f"步骤经验: {step_name}"
            print("  输入正文（空行结束）:")
            content_lines = []
            while True:
                line = input()
                if not line:
                    break
                content_lines.append(line)
            content = "\n".join(content_lines) if content_lines else summary
            try:
                save_knowledge(title, content)
                print("  ✅ 已提交到知识候选队列")
            except Exception as e:
                print(f"  知识沉淀失败: {e}")
            continue
        if allow_view_report and choice in ("v", "view", "report"):
            if detail_path:
                try:
                    with open(detail_path, "r", encoding="utf-8") as f:
                        print(f.read()[:2000])
                except Exception as e:
                    print(f"  无法读取报告: {e}")
            else:
                print("  当前没有可展示的详细结果")
            continue
        if choice in ("q", "quit", "n", "no"):
            raise StepInterrupted(f"用户在步骤 '{step_name}' 后终止流程")
        valid = ["y"]
        if allow_rerun:
            valid.append("r")
        if allow_edit:
            valid.append("e")
        if save_knowledge:
            valid.append("s")
        if allow_view_report:
            valid.append("v")
        valid.append("q")
        print(f"  请输入 {'/'.join(valid)}")
