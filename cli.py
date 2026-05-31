"""Credit Risk Modeling Agent CLI — Scenario / Kaggle / Hybrid / Knowledge"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.logger import logger
from core.config import load_config
from core.rag import KnowledgeBase
from infra.rag_feedback import list_pending_knowledge, approve_pending_knowledge
from agents_lib.scenario_agent import ScenarioModelingAgent
from agents_lib.kaggle_agent import KaggleModelingAgent
from agents_lib.hybrid_agent import HybridModelingAgent
from collect import main as collect_main
from analyze import main as analyze_main
from synthesize import main as synthesize_main


def add_global_args(parser):
    parser.add_argument("--config", "-c", required=True, help="配置文件路径")
    parser.add_argument("--yes", "-y", action="store_true",
                        help="跳过所有 human-in-the-loop 确认")


def build_subcommands(sub, name, desc, cmds):
    p = sub.add_parser(name, help=desc)
    sp = p.add_subparsers(dest=f"{name}_cmd", required=True)
    for cmd, help_text in cmds.items():
        ap = sp.add_parser(cmd, help=help_text)
        add_global_args(ap)
    return p


def add_pipeline_args(parser, supports_profile=True):
    if supports_profile:
        parser.add_argument("--profile", choices=["credit", "quant"], default="credit", help="选择知识生产链路配置")


def forward_pipeline_args(args, supports_profile=True):
    forwarded = []
    if supports_profile:
        forwarded.extend(["--profile", args.profile])
    return forwarded


def dispatch_agent(args, agent_class):
    cfg = load_config(args.config)
    cfg["_config_dir"] = os.path.dirname(os.path.abspath(args.config))
    auto_yes = args.yes or (not cfg.get("human_in_loop", True))
    agent = agent_class(cfg, auto_yes=auto_yes)
    return agent


def main():
    parser = argparse.ArgumentParser(
        description="Kaggle2KnowHow 统一入口：知识生产链路 + 双 Agent 建模工作流",
        epilog=(
            "常用示例:\n"
            "  python cli.py collect --profile quant\n"
            "  python cli.py analyze --profile quant\n"
            "  python cli.py synthesize --profile quant\n"
            "  python cli.py kaggle recommend -c examples/quickstart_demo/demo_config.yaml\n"
            "  python cli.py scenario run-task -c examples/quickstart_demo/demo_config.yaml"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = parser.add_subparsers(dest="domain", required=True)
    build_subcommands(sub, "scenario", "Scenario Agent：直接调用垂直场景 know-how 做建模", {
        "recommend": "仅生成场景识别与 know-how package",
        "run-task": "识别场景并在可用时执行完整流程",
        "run-all": "全流程：环节一（参数搜索）→ 环节二（CV 定版）",
        "phase1": "环节一：逐客群参数搜索",
        "phase2": "环节二：lgb.cv 定版模型",
        "train": "单模型训练（旧接口）",
        "segment-eval": "分客群效果评估（旧接口）",
    })
    build_subcommands(sub, "kaggle", "Kaggle Agent：从 Kaggle 案例出发生成 playbook 和 baseline", {
        "recommend": "仅生成 Kaggle 案例学习 playbook",
        "run-task": "案例学习 + 在可用时执行完整建模流程",
        "run-all": "全流程：暴力特征工程 → phase1 → phase2 → 集成",
        "phase1": "环节一：逐客群参数搜索",
        "phase2": "环节二：lgb.cv 定版模型",
    })
    build_subcommands(sub, "hybrid", "Hybrid Agent：融合场景方法论与 Kaggle 方法", {
        "run-all": "全流程：获取报告 → 差异识别 → 归因 → 风险 → 融合 → 报告",
        "diff": "仅差异识别（规则）",
        "risk": "仅风险检查（规则）",
        "report": "仅生成评审报告",
    })

    p_collect = sub.add_parser("collect", help="知识生产链路：采集 Kaggle notebook / script")
    add_pipeline_args(p_collect)
    p_collect.add_argument("--competitions", nargs="+", help="显式指定 Kaggle 比赛 slug 列表")
    p_collect.add_argument("--output-subdir", help="覆盖 raw/ 下的输出子目录")
    p_collect.add_argument("--page-size", type=int, help="Kaggle API 拉取 kernel 列表数量")
    p_collect.add_argument("--top-n", type=int, help="每个比赛最多保留多少个候选 kernel")
    p_collect.add_argument("--sleep", type=float, default=0.5, help="每次下载之间的间隔秒数")

    p_analyze = sub.add_parser("analyze", help="知识生产链路：把 raw notebook 解析成结构化 JSON")
    add_pipeline_args(p_analyze)

    p_synthesize = sub.add_parser("synthesize", help="知识生产链路：把结构化 JSON 汇总成 RAG 文档")
    add_pipeline_args(p_synthesize)

    kp = sub.add_parser("knowledge", help="知识库管理：新增 / 查看 / 重建索引 / 确认入库")
    ksub = kp.add_subparsers(dest="knowledge_cmd", required=True)

    p_add = ksub.add_parser("add", help="新增知识条目")
    p_add.add_argument("--title", "-t", required=True, help="知识标题")
    p_add.add_argument("--content", "-c", required=True, help="知识正文 (markdown)")
    p_add.add_argument("--category", "-k", default="scenario",
                       choices=["scenario", "kaggle"], help="知识类别")
    p_add.add_argument("--scenario-id", help="当 category=scenario 时必填，如 few_features")
    p_add.add_argument("--file", "-f", help="从文件读取内容（优先级高于 --content）")

    p_list = ksub.add_parser("list", help="列出知识库统计")
    p_pending = ksub.add_parser("list-pending", help="列出待确认知识候选")
    p_pending.add_argument("--category", "-k", choices=["scenario", "kaggle"], help="可选，按类别过滤")
    p_approve = ksub.add_parser("approve", help="将待确认知识候选确认入库")
    p_approve.add_argument("--path", "-p", required=True, help="待确认候选文件路径")
    p_approve.add_argument("--category", "-k", choices=["scenario", "kaggle"], help="可选，覆盖目标类别")
    p_approve.add_argument("--filename", "-n", help="可选，确认入库后的文件名")
    p_rebuild = ksub.add_parser("rebuild", help="强制重建向量索引")

    args = parser.parse_args()

    if args.domain == "scenario":
        agent = dispatch_agent(args, ScenarioModelingAgent)
        {"recommend": agent.recommend, "run-task": agent.run_task,
         "run-all": agent.run_all, "phase1": agent.phase1,
         "phase2": agent.phase2, "train": agent.train,
         "segment-eval": agent.segment_eval}[args.scenario_cmd]()

    elif args.domain == "kaggle":
        agent = dispatch_agent(args, KaggleModelingAgent)
        {"recommend": agent.recommend, "run-task": agent.run_task,
         "run-all": agent.run_all, "phase1": agent.phase1,
         "phase2": agent.phase2}[args.kaggle_cmd]()

    elif args.domain == "hybrid":
        agent = dispatch_agent(args, HybridModelingAgent)
        {"run-all": agent.run_all, "diff": agent.identify_diff,
         "risk": agent.check_risks, "report": agent.generate_report}[args.hybrid_cmd]()

    elif args.domain == "collect":
        forwarded = forward_pipeline_args(args)
        if args.competitions:
            forwarded.extend(["--competitions", *args.competitions])
        if args.output_subdir:
            forwarded.extend(["--output-subdir", args.output_subdir])
        if args.page_size is not None:
            forwarded.extend(["--page-size", str(args.page_size)])
        if args.top_n is not None:
            forwarded.extend(["--top-n", str(args.top_n)])
        if args.sleep is not None:
            forwarded.extend(["--sleep", str(args.sleep)])
        raise SystemExit(collect_main(forwarded))

    elif args.domain == "analyze":
        raise SystemExit(analyze_main(forward_pipeline_args(args)))

    elif args.domain == "synthesize":
        raise SystemExit(synthesize_main(forward_pipeline_args(args)))

    elif args.domain == "knowledge":
        kb = KnowledgeBase()
        if args.knowledge_cmd == "add":
            content = args.content
            if args.file:
                with open(args.file, "r", encoding="utf-8") as f:
                    content = f.read()
                logger.info(f"从文件读取内容: {args.file} ({len(content)} 字符)")
            path = kb.add_document(args.title, content, category=args.category,
                                   confirmed=True, scenario_id=args.scenario_id)
            print(f"\n  ✅ 知识已保存: {path}")
            print(f"  📚 类别: {args.category}")

        elif args.knowledge_cmd == "list":
            stats = kb.list_categories()
            print(f"\n  📚 知识库统计:")
            print(f"  {'类别':<15} {'文件数':<10}")
            print(f"  {'-'*25}")
            for cat, cnt in stats.items():
                print(f"  {cat:<15} {cnt:<10}")
            print(f"  {'-'*25}")
            print(f"  {'总计':<15} {sum(stats.values()):<10}")

        elif args.knowledge_cmd == "list-pending":
            pending = list_pending_knowledge(category=args.category)
            print(f"\n  📝 待确认知识候选: {len(pending)}")
            for path in pending:
                print(f"  - {path}")

        elif args.knowledge_cmd == "approve":
            path = approve_pending_knowledge(
                args.path,
                category=args.category,
                filename=args.filename,
                rebuild_index=True,
            )
            print(f"\n  ✅ 候选知识已确认入库: {path}")

        elif args.knowledge_cmd == "rebuild":
            kb.build_index(force=True)
            print("\n  ✅ 索引重建完成")


if __name__ == "__main__":
    main()
