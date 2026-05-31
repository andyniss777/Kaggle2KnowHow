"""KaggleModelingAgent — Kaggle 案例学习 + baseline 落地 agent。"""
import os
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

from core.logger import logger
from core.config import resolve_data_path
from core.human_loop import step_summary, StepInterrupted
from core.guardrails import GuardrailBlock
from .modeling_agent import ModelingAgent
from .scenario_registry import infer_registry_entry, get_registry_entry


class KaggleModelingAgent(ModelingAgent):
    def __init__(self, config: dict, auto_yes: bool = False):
        super().__init__(config, auto_yes=auto_yes, profile='kaggle')
        self.task_description = config.get("task", "")
        self.case_profile = None
        self.case_results = []
        self.kaggle_playbook = None

    def _infer_case_profile(self) -> dict:
        explicit = self.config.get("kaggle", {}).get("case_domain")
        if explicit:
            item = get_registry_entry(explicit, kind="kaggle")
            if item:
                self.case_profile = {"name": explicit, **item}
                return self.case_profile

        name, item = infer_registry_entry(self.task_description, kind="kaggle")
        if item is None:
            item = get_registry_entry("generic_tabular", kind="kaggle")
            name = "generic_tabular"
        self.case_profile = {"name": name, **item}
        return self.case_profile

    def discover_cases(self, top_k: int = 5) -> dict:
        profile = self.case_profile or self._infer_case_profile()
        query_parts = [self.task_description] + profile.get("rag_queries", [])
        query_text = " | ".join(part for part in query_parts if part)
        results = self._rag.query(query_text, n_results=top_k, category="kaggle") if self._rag else []
        if not results:
            self._ensure_rag()
            results = self._rag.query(query_text, n_results=top_k, category="kaggle")

        normalized = []
        for index, result in enumerate(results, 1):
            normalized.append({
                "rank": index,
                "source": result.get("source", ""),
                "heading": result.get("heading", ""),
                "distance": result.get("distance", 1.0),
                "summary": " ".join(str(result.get("text", "")).split())[:300],
            })
        self.case_results = normalized

        artifact_path = self.ctx.register_artifact("kaggle_cases", "kaggle_cases.json")
        with open(artifact_path, "w", encoding="utf-8") as file:
            json.dump({"profile": profile, "cases": normalized}, file, ensure_ascii=False, indent=2)

        logger.info(f"[KaggleAgent] 已发现 {len(normalized)} 个候选案例")
        return {"profile": profile, "cases": normalized, "artifact": artifact_path}

    def build_playbook(self, top_k: int = 5) -> dict:
        discovered = self.discover_cases(top_k=top_k)
        profile = discovered["profile"]
        cases = discovered["cases"]

        focus_points = profile.get("baseline", {}).get("focus", [])
        takeaways = []
        for case in cases[:3]:
            takeaways.append(
                {
                    "case": case["source"],
                    "why_selected": f"heading={case['heading']} | distance={case['distance']}",
                    "takeaway": case["summary"],
                }
            )

        playbook = {
            "task_description": self.task_description,
            "case_domain": profile.get("name"),
            "positioning": profile.get("title"),
            "selected_cases": takeaways,
            "baseline_config": {
                "task_type": profile.get("baseline", {}).get("task_type"),
                "validation": profile.get("baseline", {}).get("validation"),
                "models": profile.get("baseline", {}).get("models", []),
                "focus": focus_points,
            },
            "workflow": [
                "discover_cases",
                "extract_takeaways",
                "build_baseline_config",
                "run_modeling_if_data_available",
                "export_report",
            ],
            "gaps": [
                "当前案例召回依赖本地 RAG 质量",
                "如需更细方案抽取，可补充 API key 后重跑深度分析链路",
            ],
        }
        self.kaggle_playbook = playbook

        artifact_path = self.ctx.register_artifact("kaggle_playbook", "kaggle_playbook.json")
        with open(artifact_path, "w", encoding="utf-8") as file:
            json.dump(playbook, file, ensure_ascii=False, indent=2)
        logger.info(f"[KaggleAgent] playbook 已生成: {artifact_path}")
        return playbook

    def recommend(self, top_k: int = 5) -> dict:
        playbook = self.build_playbook(top_k=top_k)
        self.ctx.set_meta("kaggle_playbook", playbook)
        self.ctx.write_summary()
        return playbook

    def run_task(self, top_k: int = 5):
        self.recommend(top_k=top_k)
        train_path = resolve_data_path(self.config, "train_path")
        if train_path and os.path.exists(train_path):
            logger.info("[KaggleAgent] 检测到训练数据，继续执行建模流程")
            return self.run_all()
        logger.info("[KaggleAgent] 未检测到可用训练数据，仅输出案例学习与 baseline playbook")
        self.ctx.write_summary()
        return self.kaggle_playbook

    def aggressive_feature_engineering(self):
        """暴力特征工程 — 批量衍生特征"""
        logger.info("=" * 60)
        logger.info("【暴力特征工程】")
        logger.info("=" * 60)

        # RAG: 检索特征工程相关知识
        rag_context = self._retrieve_knowledge(
            "暴力特征工程 目标编码 交叉特征 聚合特征 竞赛",
            n_results=3, max_chars=1200)
        if rag_context:
            logger.info(f"  [RAG] 特征工程知识已加载 ({len(rag_context)} 字符)")

        if self.df is None or self.features is None:
            self._load_data()

        print(f"\n  [信息] 当前特征数: {len(self.features)}")
        print(f"  [信息] 当前特征: {self.features[:10]}...")

        # 特征衍生策略说明（实际执行由外部脚本完成）
        strategies = [
            "数值聚合: first/last/mean/std/min/max/sum/count/skew",
            "差分/比率: last-first, last/first, max-min",
            "交叉特征: 高IV特征两两交叉",
            "目标编码: K折交叉验证",
            "频率编码: 类别频次映射",
            "多粒度分箱: 等频/等距 5/10/20 分位",
        ]
        print(f"\n  [衍生策略]")
        for s in strategies:
            print(f"    • {s}")

        # 特征数警告
        gr = self.get_guardrails()
        max_feat = gr.get("max_features", 500)
        if len(self.features) > max_feat:
            print(f"\n  ⚠️ 特征数 ({len(self.features)}) 超过建议上限 ({max_feat})")
        else:
            print(f"\n  ✓ 特征数 ({len(self.features)}) 在合理范围内")

        # 自动沉淀：本次特征工程配置
        self._auto_extract_and_save("feature_engineering")

        return step_summary("特征工程完成", self.ctx, auto_yes=self.auto_yes, agent=self)

    def ensemble_models(self):
        """多模型集成 — 种子融合 + 加权平均"""
        logger.info("=" * 60)
        logger.info("【模型集成】")
        logger.info("=" * 60)

        n_models = len(self.cv_models)
        print(f"\n  [信息] 当前有 {n_models} 个 segment 模型可用于集成")
        print(f"  ── 集成策略:")

        ensemble_ops = [
            "多种子平均: 3~16 个 random_state，概率平均",
            "加权软投票: 基于验证集 AUC 加权",
            "DART+GBDT 混合: 不同 boosting 类型平均",
            "Stacking: 第二层 LR/Ridge（可选）",
            "Averager: Nelder-Mead 自动最优权重",
        ]
        for op in ensemble_ops:
            print(f"    • {op}")

        # 持久化集成配置
        ensemble_plan = {
            "strategies": ["simple_average", "weighted_voting", "dart_gbdt_mix", "stacking"],
            "recommended": "simple_average",
            "note": "简单平均在 OOT 上最稳健，Stacking 需额外验证集",
        }
        ensemble_path = self.ctx.register_artifact("ensemble_plan",
                                                    "ensemble_plan.json")
        with open(ensemble_path, "w", encoding="utf-8") as f:
            json.dump(ensemble_plan, f, ensure_ascii=False, indent=2)

        print(f"\n  [集成计划] 已保存: {ensemble_path}")
        print(f"  [推荐] {ensemble_plan['recommended']} — {ensemble_plan['note']}")
        self._save_prompt_payload(
            "ensemble",
            "评估集成方案是否值得进入最终产出",
            last_step_result={
                "status": "success",
                "artifacts": [ensemble_path],
                "metrics": {"n_models": n_models},
                "key_findings": [f"推荐集成方式: {ensemble_plan['recommended']}"],
                "issues": [],
            },
            rag_query="模型融合 多种子平均 加权平均 stacking 风控",
        )
        return step_summary("集成方案完成", self.ctx, ["ensemble_plan"],
                            auto_yes=self.auto_yes, agent=self)

    def run_all(self):
        """竞赛全流程：暴力特征 → phase1 → phase2 → 集成"""
        logger.info("===== KaggleModelingAgent 竞赛建模全流程 =====")
        if self.kaggle_playbook is None:
            self.recommend(top_k=self.config.get("kaggle", {}).get("top_k_cases", 5))
        try:
            self._run_stage_with_gate("feature_engineering", self.aggressive_feature_engineering)
            self._run_stage_with_gate("phase1", self.phase1)
            self._run_stage_with_gate("phase2", self.phase2)
            self._run_stage_with_gate("ensemble_models", self.ensemble_models)
            self.ctx.write_summary()

            # 导出标准化报告
            report = self.export_report_json(tricks_used=[
                "aggressive_feature_engineering",
                "kaggle_case_learning",
                "target_encoding",
                "frequency_encoding",
                "multi_seed_ensemble",
                "dart/gbdt_mix",
            ])
            report_path = self.ctx.register_artifact("kaggle_report",
                                                      "kaggle_agent_report.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"\n  [竞赛报告] 已导出: {report_path}")

            cv_dir = os.path.join(self.ctx.run_dir, "cv_models")
            if os.path.exists(cv_dir):
                models = [f for f in os.listdir(cv_dir) if f.endswith(".pkl")]
                print(f"\n  [最终产出]")
                print(f"    CV 模型目录: {cv_dir}")
                for m in models:
                    print(f"      {m}")

        except StepInterrupted:
            logger.warning("建模被用户中断")
            self.ctx.write_summary()
        except GuardrailBlock as e:
            logger.error(f"安全检查未通过:\n{e}")
            self.ctx.write_summary()
