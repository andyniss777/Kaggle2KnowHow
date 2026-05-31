"""多特征建模全流程编排脚本

按 s1 → s2 → s3 → s4 → s5 → s6 顺序依次执行。
每个步骤的 main() 通过 subprocess 独立运行，输出实时打印。

启动时要求用户输入项目名，所有结果保存到 report/{项目名}/ 下。

依赖关系（上一步产出 = 下一步输入）:
  s1 → df_iv.csv                      ← 被 s3 消费
  s2 → psi_detail.csv                  ← 被 s3/s4/s5 消费（筛选高 PSI 特征）
  s3 → 策略对比结果                     ← 确定最优策略（尝试3_去高PSI）
  s4 → 总体 vs 分客群对比               ← 确定总体建模方案
  s5 → tuning_step1_feature_importance  ← 被 s6 消费（gain 筛选特征）
  s6 → 最佳参数 + 最佳模型              ← 调参输出

用法:
    cd /Users/jinan/Desktop/mine/AI/risk_model_agent
    python3 -u skills/scenarios/many_features/run_pipeline.py
"""

import os
import subprocess
import sys
import time
import json
import pandas as pd
from pathlib import Path

ROOT = HERE = Path(__file__).parent
PROJECT_ROOT = HERE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.human_loop import workflow_step_gate, StepInterrupted
from core.rag import KnowledgeBase

# 当前脚本所在目录
HERE = Path(__file__).parent

STEPS = [
    # (文件名, 描述, 是否可独立运行, 依赖的上游产出)
    ("s1_iv_filter.py",  "① IV 计算与筛选",         True,
     "保存 df_iv.csv（IV 汇总 + 明细）"),
    ("s2_psi_filter.py", "② PSI 计算与筛选",        True,
     "保存 psi_detail.csv（全量 pairwise PSI 明细）"),
    ("s3_model_try.py",  "③ 策略对比",            True,
     "s1→df_iv.csv + s2→psi_detail.csv"),
    ("s4_best_model_compare.py", "④ 总体 vs 分客群", True,
     "s2→psi_detail.csv"),
    ("s5_tuning.py",     "⑤ 调参（过拟合提取 gain）", True,
     "s2→psi_detail.csv"),
    ("s6_bayes_tuning.py", "⑥ 贝叶斯参数精调",        True,
     "s5→tuning_step1_feature_importance_1000round.csv"),
]


def run_step(label: str, script: str, project_name: str):
    """通过 subprocess 执行一个可运行步骤，注入 PROJECT_NAME 环境变量，输出到独立日志"""
    script_path = HERE / script
    if not script_path.exists():
        print(f"  [跳过] {script} 不存在: {script_path}")
        return True

    # ── 独立日志文件 ──
    log_name = script_path.stem + ".log"
    log_dir = Path("report") / project_name
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_name

    print(f"\n{'='*60}")
    print(f"  [{label}] 开始 — {script_path.name}")
    print(f"  📄 日志: {log_path}")
    print(f"{'='*60}")

    env = os.environ.copy()
    env['PROJECT_NAME'] = project_name
    # 确保子进程能找到 skills/ core/ 等模块
    root = str(PROJECT_ROOT)
    old_pp = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = f"{root}{os.pathsep}{old_pp}" if old_pp else root

    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log_f:
        log_f.write(f"=== {label} ===\n")
        log_f.write(f"  脚本: {script_path}\n")
        log_f.write(f"  开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_f.write(f"{'='*60}\n\n")
        log_f.flush()

        proc = subprocess.run(
            [sys.executable, "-u", str(script_path)],
            stdout=log_f, stderr=subprocess.STDOUT,
            env=env,
        )
    elapsed = time.time() - t0

    # 追加运行结果到日志末尾
    with open(log_path, "a", encoding="utf-8") as log_f:
        log_f.write(f"\n{'='*60}\n")
        status = "完成" if proc.returncode == 0 else f"失败(exit={proc.returncode})"
        log_f.write(f"  状态: {status} | 耗时: {elapsed:.0f}s\n")
        log_f.write(f"{'='*60}\n")

    if proc.returncode != 0:
        print(f"\n  [失败] {label} 退出码={proc.returncode}, 耗时={elapsed:.0f}s")
        print(f"  📄 查看日志: {log_path}")
        return False

    print(f"\n  [完成] {label} 耗时={elapsed:.0f}s")
    return True


def build_step_detail(project_name: str, step_file: str) -> tuple[str, str | None]:
    report_dir = Path("report") / project_name
    artifact_map = {
        "s1_iv_filter.py": [report_dir / "df_iv.csv"],
        "s2_psi_filter.py": [report_dir / "psi_detail.csv", report_dir / "psi_high_risk.csv"],
        "s3_model_try.py": list(report_dir.glob("*model_try*")) + list(report_dir.glob("*metric*.csv")),
        "s4_best_model_compare.py": list(report_dir.glob("*best_model_compare*")),
        "s5_tuning.py": list(report_dir.glob("*tuning_step1*")),
        "s6_bayes_tuning.py": list(report_dir.glob("*bayes*")) + list(report_dir.glob("*best*model*")),
    }
    artifacts = artifact_map.get(step_file, [])
    existing = [str(p) for p in artifacts if Path(p).exists()]
    summary_lines = [f"  步骤产物({len(existing)}):"]
    for path in existing[:8]:
        summary_lines.append(f"    - {path}")
    if len(existing) > 8:
        summary_lines.append(f"    - ... 以及 {len(existing) - 8} 个其他文件")
    detail_path = existing[0] if existing else None
    return "\n".join(summary_lines), detail_path


def save_step_knowledge(project_name: str, step_label: str, title: str, content: str):
    kb = KnowledgeBase()
    scenario_id = "many_features"
    full_content = (
        f"## 场景\n\n- scenario_id: {scenario_id}\n- project: {project_name}\n- step: {step_label}\n\n"
        f"## 经验\n\n{content}\n"
    )
    return kb.add_document(
        title=title,
        content=full_content,
        category="scenario",
        source_tag="auto_learned",
        confirmed=False,
        scenario_id=scenario_id,
    )


def main():
    auto_yes = "--yes" in sys.argv
    start_from = None
    project_arg = None
    skip_next = False
    for i, arg in enumerate(sys.argv[1:], 1):
        if skip_next:
            skip_next = False
            continue
        if arg in ("--start-from", "--from"):
            if i + 1 < len(sys.argv):
                start_from = sys.argv[i + 1]
                skip_next = True
            continue
        if arg.startswith("--"):
            continue
        project_arg = arg

    print("=" * 60)
    print("  多特征建模全流程")
    print("=" * 60)

    # ── Human-in-loop: 让用户指定项目名 ──
    if project_arg:
        project_name = project_arg
        print(f"  ✅ 项目名 (from argv): {project_name}")
    else:
        print("\n  【项目命名】所有建模结果将保存到 report/{项目名}/ 下")
        print("  如果留空则使用默认名 'default'")
        project_name = input("  请输入项目名: ").strip()
        if not project_name:
            project_name = "default"
    print(f"  📂 输出目录: report/{project_name}/")

    # ── 数据路径 ──
    default_data = "reference/多个特征建模数据/merge_data_test"
    print(f"\n  【数据路径】模型训练数据路径")
    if auto_yes:
        data_path = default_data
        print(f"  ✅ (auto) {data_path}")
    else:
        inp = input(f"  数据路径 (默认: {default_data}): ").strip()
        data_path = inp or default_data
    # 设为环境变量，子进程继承
    os.environ['DATA_PATH'] = data_path

    # ── 特征列 ──
    report_dir = Path("report") / project_name
    report_dir.mkdir(parents=True, exist_ok=True)
    fea_json = report_dir / "feature_columns.json"
    print(f"\n  【特征列】选择参与建模的特征")
    print(f"  选项: 1) 输入前缀匹配 (如 R340)  2) 输入逗号分隔列名  3) 跳过用已有 JSON")
    if auto_yes:
        fea_pattern = "R340"
        print(f"  ✅ (auto) 按前缀 R340 匹配")
        df = pd.read_parquet(data_path)
        feas = [c for c in df.columns if c.startswith(fea_pattern)]
        with open(fea_json, "w") as f:
            json.dump(feas, f)
        print(f"  已保存 {len(feas)} 个特征到 {fea_json}")
    else:
        if fea_json.exists():
            use_existing = input(f"  已有特征列文件 ({fea_json})，直接使用？(y/n): ").strip().lower()
            if use_existing == 'y':
                with open(fea_json, "r") as f:
                    feas = json.load(f)
                print(f"  ✅ 已有特征列，{len(feas)} 个特征")
            else:
                fea_json.unlink()
                fea_pattern = input("  输入特征前缀 (如 R340): ").strip()
                df = pd.read_parquet(data_path)
                feas = [c for c in df.columns if c.startswith(fea_pattern)]
                with open(fea_json, "w") as f:
                    json.dump(feas, f)
                print(f"  按前缀 {fea_pattern} 匹配到 {len(feas)} 个特征，已保存")
        else:
            fea_pattern = input("  输入特征前缀 (如 R340): ").strip()
            df = pd.read_parquet(data_path)
            feas = [c for c in df.columns if c.startswith(fea_pattern)]
            with open(fea_json, "w") as f:
                json.dump(feas, f)
            print(f"  按前缀 {fea_pattern} 匹配到 {len(feas)} 个特征，已保存")

    try:
        started = False
        for i, (name, desc, runnable, dep) in enumerate(STEPS, 1):
            # --start-from 跳过前面的步骤
            if start_from and not started:
                step_key = name.replace(".py", "")
                if step_key != start_from and desc.split()[0].strip("①①②③④⑤⑥") != start_from:
                    continue
                started = True

            print(f"\n  步骤 {i}: {name} — {desc}")
            if dep:
                print(f"    依赖: {dep}")
            if not runnable:
                print(f"    [工具模块] 无需单独执行，由后续步骤按需调用")
                continue

            while True:
                ok = run_step(desc, name, project_name)
                if not ok:
                    print(f"\n  [中断] 步骤 {i} ({desc}) 失败，流水线终止")
                    sys.exit(1)

                summary, detail_path = build_step_detail(project_name, name)
                decision = workflow_step_gate(
                    step_name=desc,
                    summary=summary,
                    detail_path=detail_path,
                    auto_yes=auto_yes,
                    save_knowledge=lambda title, content, d=desc: save_step_knowledge(
                        project_name, d, title, content),
                )
                if decision.action == "continue":
                    break
                if decision.action == "rerun":
                    print(f"\n  [重跑] {desc}，原因: {decision.reason or '用户要求重跑'}")
                    continue
    except StepInterrupted as e:
        print(f"\n  [终止] {e}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  全流程执行完毕")
    print(f"  📂 所有结果: report/{project_name}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
