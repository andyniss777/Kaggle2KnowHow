"""Modeling Agent — 双环节建模流程

环节一：逐客群参数搜索 → 选出最优参数（OOT AUC 高 + train-oot gap 小）
环节二：基于最优参数做 lgb.cv 定版模型 → 保存 cvbooster + 评估
"""

import os
import json
import importlib
from typing import Optional, Dict
import pandas as pd
import numpy as np
import joblib

from core.logger import logger
from core.context import RunContext
from core.config import get_output_dir, resolve_data_path, list_features
from core.rag import KnowledgeBase
from core.scenario_router import ScenarioRouter
from core.knowledge_judge import stage_candidates
from core.guardrails import (
    check_data_quality, check_time_leakage, check_performance,
    check_segment_min_samples, GuardrailBlock,
)
from core.report import feature_importance_report, segment_eval_report
from core.human_loop import step_summary, confirm, StepInterrupted, StepDecision, workflow_step_gate
from core.prompting import build_prompt_payload
from skills.lgb_trainer import (
    run_lgb_train, ks_auc_eval,
    run_phase1_tuning, run_phase2_cv,
)
from skills.segment_eval import run_segment_eval


class ModelingAgent:
    """建模基类，支持 profile 机制，供 ScenarioModelingAgent / KaggleModelingAgent 继承。

    Profiles 控制 guardrails 阈值和额外工作流步骤，不修改核心训练逻辑。
    具体参数由 YAML config 驱动。
    """
    PROFILES = {
        'default': {
            'kb_category': 'scenario',
            'guardrails': {
                'max_features': 500,
                'min_data_in_leaf_warn': 30,
                'min_data_in_leaf_block': 10,
                'psi_warn': 0.1,
                'psi_block': 0.25,
                'ks_min': 0.1,
                'gap_warn': 0.05,
            },
        },
        'dev': {
            'kb_category': 'scenario',
            'guardrails': {
                'max_features': 50,
                'min_data_in_leaf_warn': 100,
                'min_data_in_leaf_block': 50,
                'psi_warn': 0.2,
                'psi_block': 0.25,
                'ks_min': 0.15,
                'gap_warn': 0.05,
            },
        },
        'kaggle': {
            'kb_category': 'kaggle',
            'guardrails': {
                'max_features': 500,
                'min_data_in_leaf_warn': 10,
                'min_data_in_leaf_block': 5,
                'psi_warn': 0.2,
                'psi_block': 0.5,
                'ks_min': 0.05,
                'gap_warn': 0.08,
            },
        },
    }

    def __init__(self, config: dict, auto_yes: bool = False, profile: str = 'default'):
        self.config = config
        self.auto_yes = auto_yes
        self.profile = profile if profile in self.PROFILES else 'default'
        self.output_root = get_output_dir(config)
        self.ctx = RunContext(config, self.output_root)
        self.df = None
        self.features = None
        self.label_col = config.get("data", {}).get("label_column", "label")
        self.segment_col = config.get("data", {}).get("segment_column", "user_type")
        self.tag_col = config.get("data", {}).get("tag_column", "tag")
        self.modeling_cfg = config.get("modeling", {})

        # 环节间传递状态
        self.best_params_per_segment = {}  # segment -> {param: value}
        self.cv_models = {}                # segment -> cvbooster

        # RAG 知识库检索（延迟初始化）
        self._rag = None
        self._scenario_recommendation = None
        self._knowledge_candidate_paths = []
        self._prompt_payloads = {}
        # 知识类别: "scenario"（业务场景 know-how）/ "kaggle"（Kaggle 方案提炼）
        # 子类通过 profile 自动设定，也可显式传入
        self.kb_category = self.PROFILES.get(profile, {}).get('kb_category', 'scenario')

    def _retrieve_knowledge(self, query: str, n_results: int = 3,
                            max_chars: int = 1200) -> str:
        """从知识库检索与 query 相关的上下文

        Args:
            query: 检索查询
            n_results: 返回片段数
            max_chars: 最大字符数

        Returns:
            格式化上下文文本，直接注入 log / prompt
        """
        self._ensure_rag()
        try:
            context = self._rag.retrieve_context(
                query, n_results=n_results, max_chars=max_chars,
                category=self.kb_category)
            if context:
                c = self.kb_category or "全部"
                logger.info(f"📚 [RAG][{c}] 检索知识: 「{query}」 → {context.count('来源:')} 个片段")
            return context
        except Exception as e:
            logger.warning(f"RAG 检索失败: {e}")
            return ""

    def _ensure_rag(self):
        """确保 RAG 实例已初始化"""
        if self._rag is None:
            self._rag = KnowledgeBase()
            try:
                self._rag.build_index()
            except Exception as e:
                logger.warning(f"RAG 初始化失败: {e}")

    def _save_knowledge(self, title: str, content: str) -> bool:
        """将学到的知识暂存到 review queue，待用户确认后再入 RAG。

        调用时机：关键步骤完成后自动保存核心结论和经验。
        用户也可以在交互式提示时输入 's' 手动触发。

        Args:
            title: 知识标题
            content: markdown 正文

        Returns:
            是否保存成功
        """
        self._ensure_rag()
        if self._rag is None:
            return False
        scenario_id = self._current_knowledge_scenario_id()
        if not scenario_id:
            logger.info("🧠 [知识候选] 当前未识别到具体 scenario_id，跳过自动沉淀")
            return False
        try:
            path = self._rag.add_document(title, content, category="scenario",
                                          source_tag="auto_learned", confirmed=False,
                                          scenario_id=scenario_id)
            logger.info(f"🧠 [知识候选] 已进入待确认队列: {title} ({path})")
            return True
        except Exception as e:
            logger.warning(f"知识候选暂存失败: {e}")
            return False

    def _current_knowledge_scenario_id(self) -> Optional[str]:
        final_scenario = self.ctx._meta.get("scenario_final")
        if final_scenario:
            return final_scenario
        recommended = ((self._scenario_recommendation or {}).get("recommended_scenario"))
        if recommended:
            return recommended
        if self.features:
            feature_count = len(self.features)
            if feature_count <= 10:
                return "few_features"
            if feature_count > 10:
                return "many_features"
        return None

    def _auto_extract_and_save(self, phase: str):
        """自动提取并沉淀本次运行的关键知识

        在 phase1 / phase2 完成后自动调用，无需用户干预。
        提取的内容包括：参数选择、性能指标、特征重要性等可复用的经验。

        Args:
            phase: "phase1" / "phase2" / "monitoring" / "feature_engineering"
        """
        if not self.config.get("knowledge", {}).get("legacy_auto_stage", False):
            return

        try:
            if phase == "phase1" and self.best_params_per_segment:
                lines = [
                    "## 最优参数\n",
                    f"```json\n{json.dumps(self.best_params_per_segment, indent=2, ensure_ascii=False)}\n```\n",
                ]
                for seg, params in self.best_params_per_segment.items():
                    lines.append(f"- **{seg}**: lr={params.get('learning_rate','?')}, "
                                 f"num_leaves={params.get('num_leaves','?')}, "
                                 f"max_depth={params.get('max_depth','?')}")
                content = "\n".join(lines)
                self._save_knowledge(
                    f"参数调优结果 ({self.profile} profile)",
                    content)

            elif phase == "phase2" and self.cv_models:
                if self.df is not None and "pred" in self.df.columns:
                    segment_summary = []
                    tag_col = self.tag_col
                    label_col = self.label_col
                    for seg in self.cv_models:
                        seg_mask = self.df[self.segment_col] == seg
                        oot_mask = seg_mask & self.df[tag_col].str.contains("oot", na=False)
                        train_mask = seg_mask & self.df[tag_col].str.contains("train|test", na=False)
                        oot_auc = 0
                        train_auc = 0
                        if oot_mask.sum() > 0:
                            from skills.lgb_trainer import ks_auc_eval
                            _, oot_auc = ks_auc_eval(self.df[oot_mask], "pos", label_col, "pred")
                        if train_mask.sum() > 0:
                            from skills.lgb_trainer import ks_auc_eval
                            _, train_auc = ks_auc_eval(self.df[train_mask], "pos", label_col, "pred")
                        segment_summary.append(
                            f"- {seg}: Train AUC={train_auc:.4f}, OOT AUC={oot_auc:.4f}, "
                            f"gap={abs(train_auc-oot_auc):.4f}")

                    content = (
                        "## 模型定版效果\n\n"
                        f"profile: {self.profile}\n\n"
                        + "\n".join(segment_summary)
                    )
                    self._save_knowledge(
                        f"模型定版效果 ({self.profile} profile)",
                        content)

            elif phase == "monitoring":
                gr = self.get_guardrails()
                content = (
                    "## 生产监控计划\n\n"
                    f"- PSI 警告阈值: {gr.get('psi_warn', 0.2)}\n"
                    f"- PSI 阻断阈值: {gr.get('psi_block', 0.25)}\n"
                    f"- AUC gap 警告: {gr.get('gap_warn', 0.05)}\n"
                    f"- KS 最低要求: {gr.get('ks_min', 0.1)}\n"
                    f"- 最大特征数: {gr.get('max_features', 50)}\n"
                )
                self._save_knowledge("生产监控计划配置", content)

            elif phase == "feature_engineering":
                n_features = len(self.features) if self.features else 0
                content = (
                    "## 暴力特征工程\n\n"
                    f"profile: {self.profile}\n"
                    f"特征数: {n_features}\n"
                )
                if self.features and n_features > 0:
                    content += f"\n特征列表:\n" + "\n".join(f"- {f}" for f in self.features[:30])
                    if n_features > 30:
                        content += f"\n... 及 {n_features - 30} 个其他特征"
                self._save_knowledge(
                    f"特征工程结果 ({self.profile} profile)",
                    content)
        except Exception as e:
            logger.warning(f"自动知识提取失败 ({phase}): {e}")

    def _build_rag_prompt_context(self, query: str = "", raw_context: str = "") -> dict:
        top_knowledge = []
        if raw_context:
            snippets = [part.strip() for part in raw_context.split("来源:") if part.strip()]
            for idx, snippet in enumerate(snippets[:3], 1):
                top_knowledge.append({
                    "title": f"RAG片段{idx}",
                    "source": "rag",
                    "key_takeaway": " ".join(snippet.split())[:240],
                    "relevance_to_current_stage": "当前阶段参考",
                })
        return {
            "retrieval_goal": "为当前阶段提供方法论、参数经验和风险提示",
            "query": query,
            "categories": [self.kb_category],
            "top_knowledge": top_knowledge,
            "caveats": [],
            "ignored_conflicts": [],
        }

    def _save_prompt_payload(self, stage_name: str, stage_goal: str,
                             last_step_result: Optional[dict] = None,
                             rag_query: str = "", rag_context: str = "",
                             extra_context: Optional[dict] = None) -> Optional[str]:
        runtime_context = {
            "task": {
                "task_id": f"{self.ctx.project_name}_{stage_name}",
                "agent_type": "kaggle" if self.profile == "kaggle" else "scenario",
                "current_stage": stage_name,
                "stage_goal": stage_goal,
                "auto_yes": self.auto_yes,
            },
            "data_summary": {
                "rows": len(self.df) if self.df is not None else 0,
                "feature_count": len(self.features) if self.features else 0,
                "label_col": self.label_col,
                "segment_col": self.segment_col,
                "tag_col": self.tag_col,
                "time_col": self.config.get("data", {}).get("time_column", "mon"),
                "train_rows": int(self.df[self.df[self.tag_col].astype(str).str.contains("train|test", na=False)].shape[0]) if self.df is not None and self.tag_col in self.df.columns else 0,
                "oot_rows": int(self.df[self.df[self.tag_col] == "oot"].shape[0]) if self.df is not None and self.tag_col in self.df.columns else 0,
                "segments": self._get_segments() if self.df is not None else [],
            },
            "scenario_routing": {
                "recommended_scenario": self._current_knowledge_scenario_id(),
                "confidence": (self._scenario_recommendation or {}).get("confidence"),
                "reason": (self._scenario_recommendation or {}).get("reason", ""),
                "constraints": [],
            },
            "config_snapshot": {
                "profile": self.profile,
                "params_summary": self.modeling_cfg.get("params", {}),
                "guardrails": self.get_guardrails(),
                "selection_rules": self.config.get("selection", {}),
                "workflow_options": self.modeling_cfg,
            },
            "rag_context": self._build_rag_prompt_context(rag_query, rag_context),
            "last_step_result": last_step_result or {"status": "not_run", "artifacts": [], "metrics": {}, "key_findings": [], "issues": []},
            "human_loop_state": {
                "user_last_decision": "none",
                "user_feedback": "",
                "requested_changes": [],
                "needs_confirmation": True,
            },
            "conversation_summary": {
                "completed_steps": self.ctx._meta.get("completed_steps", []),
                "confirmed_decisions": self.ctx._meta.get("confirmed_decisions", []),
                "rejected_options": self.ctx._meta.get("rejected_options", []),
                "pending_questions": [],
                "user_preferences_in_this_run": [],
                "important_changes_since_start": [],
            },
        }
        if extra_context:
            for key, value in extra_context.items():
                if isinstance(value, dict) and isinstance(runtime_context.get(key), dict):
                    runtime_context[key].update(value)
                else:
                    runtime_context[key] = value

        stage_template = stage_name if stage_name in {"phase1", "phase2"} else None
        payload = build_prompt_payload(
            "kaggle" if self.profile == "kaggle" else "scenario",
            stage_name=stage_template,
            runtime_context=runtime_context,
        )
        path = self.ctx.register_artifact(f"prompt_payload_{stage_name}", f"prompt_payload_{stage_name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        self._prompt_payloads[stage_name] = path
        self.ctx.set_meta(f"prompt_payload_{stage_name}", path)
        logger.info(f"🧩 Prompt payload 已生成: {path}")
        return path

    def get_guardrails(self) -> dict:
        return self.PROFILES[self.profile]['guardrails'].copy()

    def _load_data(self):
        path = resolve_data_path(self.config, "train_path")
        fmt = self.config.get("data", {}).get("data_format", "parquet")
        logger.info(f"加载数据: {path}")

        if fmt == "parquet":
            self.df = pd.read_parquet(path)
        else:
            self.df = pd.read_csv(path)

        logger.info(f"数据形状: {self.df.shape}")

        # 优先用 EDA Agent 产出的推荐特征
        eda_feature_path = self.config.get("data", {}).get("eda_feature_path")
        if eda_feature_path:
            eda_path = resolve_data_path(self.config, "eda_feature_path")
            if os.path.exists(eda_path):
                rec_df = pd.read_csv(eda_path)
                recommended = rec_df[rec_df["recommended"] == True]["feature"].tolist()
                actual = [f for f in recommended if f in self.df.columns]
                logger.info(f"从 EDA 推荐特征加载: {len(actual)} 个")
                self.features = actual
                return

        # 否则从配置中读取
        pattern = self.config.get("data", {}).get("feature_pattern")
        exclude = self.config.get("data", {}).get("exclude_features", [])
        feature_columns = self.config.get("data", {}).get("feature_columns")
        self.features = list_features(self.df, pattern, exclude, feature_columns)

        if not self.features:
            raise GuardrailBlock("特征列表为空，请先运行 EDA Agent 或配置 feature_columns")

        logger.info(f"使用 {len(self.features)} 个特征: {self.features}")
        self._recommend_scenario()

    def _recommend_scenario(self):
        """基于当前数据概况推荐 scenario 与 workflow 骨架。

        当前阶段只做日志提示，不改变现有训练执行链。
        """
        if self.df is None or not self.features:
            return

        try:
            self._ensure_rag()
            router = ScenarioRouter(self._rag)
            context = {
                "feature_count": len(self.features),
                "sample_count": int(len(self.df)),
                "segment_count": int(self.df[self.segment_col].nunique())
                if self.segment_col in self.df.columns else 0,
                "columns": list(self.df.columns),
                "task": self.config.get("task", "建模场景识别与流程推荐"),
            }
            recommendation = router.route(context, top_k=3)
            self._scenario_recommendation = recommendation
            self.ctx.set_meta("scenario_recommendation", recommendation)
            self.ctx.set_meta("scenario_execution_mode", "dispatch"
                              if self.config.get("scenario", {}).get("dispatch_enabled", False)
                              else "recommend_only")

            scenario_id = recommendation.get("recommended_scenario")
            if not scenario_id:
                logger.info("[Scenario Router] 未找到匹配场景，继续沿用现有建模流程")
                return

            candidates = recommendation.get("candidates", [])
            if candidates:
                top = candidates[0]
                logger.info("[Scenario Router] 推荐摘要")
                logger.info(f"  - 推荐场景: {scenario_id}")
                logger.info(f"  - 触发原因: {'; '.join(top.get('reasons', []))}")
                logger.info(f"  - 路由查询: {recommendation.get('query', '')}")

                alt_candidates = [
                    f"{item.get('scenario_id')}({item.get('score')})"
                    for item in candidates[:3]
                ]
                if alt_candidates:
                    logger.info(f"  - 候选场景: {', '.join(alt_candidates)}")

                workflow_steps = top.get("workflow_steps", [])
                if workflow_steps:
                    logger.info("  - 推荐 workflow:")
                    for step in workflow_steps:
                        required_flag = "required" if step.get("required", False) else "optional"
                        logger.info(
                            f"    * {step.get('id')} ({required_flag}) -> {step.get('skill')}"
                        )
        except Exception as e:
            logger.warning(f"Scenario 推荐失败，继续沿用现有流程: {e}")

    def _run_scenario_dispatch(self) -> bool:
        """按推荐 scenario 分发执行。

        Returns:
            True: 已由 scenario workflow 接管，当前 run_all 应提前结束
            False: 继续沿用当前双环节流程
        """
        scenario_cfg = self.config.get("scenario", {})
        if not scenario_cfg.get("dispatch_enabled", False):
            self.ctx.set_meta("scenario_dispatched", False)
            return False

        if self.df is None:
            self._load_data()

        if not self._scenario_recommendation:
            self._recommend_scenario()

        scenario_id = (self._scenario_recommendation or {}).get("recommended_scenario")
        if scenario_id not in {"many_features", "few_features"}:
            logger.info("[Scenario Router] 当前未命中可接管的 scenario，继续沿用现有建模流程")
            self.ctx.set_meta("scenario_dispatched", False)
            return False

        logger.info(f"[Scenario Router] 命中 {scenario_id}，转交场景 workflow 执行")
        self.ctx.set_meta("scenario_final", scenario_id)
        try:
            module_path = f"skills.scenarios.{scenario_id}.run_pipeline"
            module = importlib.import_module(module_path)
            if scenario_id == "many_features":
                module.main()
            else:
                module.run(self)
            self.ctx.set_meta("scenario_dispatched", True)
            self.ctx.write_summary()
            logger.info(f"[Scenario Router] {scenario_id} workflow 执行完成")
            return True
        except Exception as e:
            self.ctx.set_meta("scenario_dispatched", False)
            self.ctx.set_meta("scenario_dispatch_error", str(e))
            logger.warning(f"[Scenario Router] {scenario_id} workflow 执行失败，回退现有流程: {e}")
            return False

    def _stage_knowledge_candidates(self):
        """在运行收尾阶段自动判断并暂存知识候选。"""
        if not self.config.get("knowledge", {}).get("auto_stage_candidates", True):
            return

        self.ctx.write_summary()
        summary = {
            "project": self.ctx.project_name,
            "artifacts": self.ctx._artifacts,
            "guardrails": self.ctx._guardrail_log,
            "meta": self.ctx._meta,
        }
        report = self.export_report_json() if self.df is not None and self.features is not None else {}
        try:
            paths = stage_candidates(summary, report=report)
            self._knowledge_candidate_paths = paths
            if paths:
                self.ctx.set_meta("knowledge_candidate_paths", paths)
                self.ctx.write_summary()
                logger.info(f"[Knowledge Judge] 已生成 {len(paths)} 个知识候选")
        except Exception as e:
            logger.warning(f"[Knowledge Judge] 候选知识生成失败: {e}")

    def _get_segments(self) -> list:
        """获取有足够样本的客群列表"""
        if self.segment_col not in self.df.columns:
            return []

        min_samples = self.config.get("selection", {}).get("min_samples", 2000)
        valid = []
        for seg in self.df[self.segment_col].unique():
            seg_df = self.df[self.df[self.segment_col] == seg]
            if len(seg_df) < min_samples:
                logger.info(f"  跳过客群 {seg}: 样本 {len(seg_df)} < {min_samples}")
                continue
            tags = seg_df[self.tag_col].unique()
            has_train = any("train" in str(t) or "test" in str(t) for t in tags)
            has_oot = any(str(t) == "oot" for t in tags)
            if not (has_train and has_oot):
                logger.info(f"  跳过客群 {seg}: 缺少 train/test 或 oot 标签")
                continue
            valid.append(seg)
        return valid

    # ====================================================================
    # 环节一：逐客群参数搜索
    # ====================================================================

    def phase1(self):
        """环节一：对每个客群做参数搜索

        目标: 每个 user_type 的 OOT AUC 尽可能高 + train-oot gap 尽可能小
        方式: 用户通过 config 定义 search_space，遍历所有组合，按复合评分选最优
        """
        logger.info("=" * 60)
        logger.info("【环节一】逐客群参数搜索")
        logger.info("=" * 60)

        if self.df is None:
            self._load_data()

        # RAG: 检索调参相关知识
        rag_context = self._retrieve_knowledge(
            "LightGBM 参数搜索 num_leaves max_depth min_data_in_leaf 调参顺序")
        if rag_context:
            logger.info(f"  [RAG] 调参知识已加载 ({len(rag_context)} 字符)")

        phase1_cfg = self.modeling_cfg.get("phase1", {})
        if not phase1_cfg.get("enabled", True):
            logger.info("环节一已禁用，跳过")
            return

        search_space = phase1_cfg.get("search_space", {})
        if not search_space:
            logger.warning("search_space 为空，跳过参数搜索")
            return

        base_params = self.modeling_cfg.get("params", {}).copy()
        base_params.setdefault("boosting_type", "gbdt")
        base_params.setdefault("objective", "binary")
        base_params.setdefault("metric", "auc")
        base_params.setdefault("nthread", 8)
        base_params.setdefault("verbose", -1)

        num_boost_round = self.modeling_cfg.get("num_boost_round", 300)
        early_stopping = self.modeling_cfg.get("early_stopping_rounds", 50)
        gap_weight = phase1_cfg.get("gap_weight", 0.5)
        max_combinations = phase1_cfg.get("max_combinations", 50)

        segments = self._get_segments()
        if not segments:
            logger.warning("没有符合条件的客群")
            return

        logger.info(f"待搜索客群: {segments}")

        # Guardrail: 数据质量
        gr = check_data_quality(self.df, self.config)
        gr.log_to_context(self.ctx)
        gr.raise_if_blocked()

        all_trials = []
        best_params_map = {}

        for seg in segments:
            seg_df = self.df[self.df[self.segment_col] == seg]
            train_df = seg_df[seg_df[self.tag_col].str.contains("train|test", na=False)].copy()
            oot_df = seg_df[seg_df[self.tag_col] == "oot"].copy()

            if len(train_df) < 1000 or len(oot_df) < 100:
                logger.info(f"  客群 {seg}: train={len(train_df)} 或 oot={len(oot_df)} 不足，跳过")
                continue

            logger.info(f"\n  ───── 客群: {seg} (train={len(train_df)}, oot={len(oot_df)}, "
                        f"bad_rate={train_df[self.label_col].mean():.4f}) ─────")

            # 搜索空间的第一组值作为默认基线
            default_combo = {k: v[0] for k, v in search_space.items()}

            best_params, trials_df = run_phase1_tuning(
                train_df=train_df,
                oot_df=oot_df,
                features=self.features,
                label=self.label_col,
                base_params=base_params,
                search_space=search_space,
                num_boost_round=num_boost_round,
                early_stopping_rounds=early_stopping,
                gap_weight=gap_weight,
                max_combinations=max_combinations,
                segment_name=seg,
                default_params=default_combo,
            )

            if not best_params:
                logger.info(f"  客群 {seg}: 参数搜索无结果，跳过")
                continue

            best_params_map[seg] = best_params
            trials_df["segment"] = seg
            all_trials.append(trials_df)

        if not best_params_map:
            logger.warning("所有客群参数搜索均无结果")
            return

        self.best_params_per_segment = best_params_map

        # 保存最优参数
        params_path = self.ctx.register_artifact("phase1_best_params", "phase1_best_params.json")
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump(best_params_map, f, ensure_ascii=False, indent=2)
        logger.info(f"最优参数已保存: {params_path}")

        # 保存所有搜索结果
        if all_trials:
            all_trials_df = pd.concat(all_trials, ignore_index=True)
            trials_path = self.ctx.register_artifact("phase1_trials", "phase1_trials.csv")
            all_trials_df.to_csv(trials_path, index=False)
            logger.info(f"搜索结果已保存: {trials_path}")

        # 打印汇总
        print(f"\n  ==== 环节一汇总 ====")
        seg_order = sorted(best_params_map.keys())
        for seg in seg_order:
            bp = best_params_map[seg]
            lr = bp.get("learning_rate", "?")
            nl = bp.get("num_leaves", "?")
            md = bp.get("max_depth", "?")
            mdl = bp.get("min_data_in_leaf", "?")
            print(f"    {seg:20s}  lr={lr}  nl={nl}  md={md}  min_child={mdl}")

        self._save_prompt_payload(
            "phase1",
            "完成参数搜索、方案筛选和阶段性稳定性判断",
            last_step_result={
                "status": "success",
                "artifacts": [self.ctx.get_artifact("phase1_best_params"), self.ctx.get_artifact("phase1_trials")],
                "metrics": {
                    "searched_segments": len(best_params_map),
                    "search_trials": int(sum(len(df) for df in all_trials)) if all_trials else 0,
                },
                "key_findings": [f"完成 {len(best_params_map)} 个客群的参数搜索"],
                "issues": [],
            },
            rag_query="LightGBM 参数搜索 num_leaves max_depth min_data_in_leaf 调参顺序",
            rag_context=rag_context,
        )

        # 自动沉淀：本次参数搜索的最优配置
        self._auto_extract_and_save("phase1")

        return step_summary("参数搜索完成", self.ctx,
                    ["phase1_best_params", "phase1_trials"],
                    auto_yes=self.auto_yes,
                    agent=self)

    # ====================================================================
    # 环节二：lgb.cv 定版模型
    # ====================================================================

    def phase2(self):
        """环节二：基于最优参数做 lgb.cv 定版模型

        对每个客群:
        1. 用环节一的最优参数（或配置中的默认 params）
        2. 在全量客群数据上做 nfold CV
        3. 保存 cvbooster
        4. 评估 train/oot 效果 + 逐月效果
        """
        logger.info("=" * 60)
        logger.info("【环节二】lgb.cv 定版模型")
        logger.info("=" * 60)

        if self.df is None:
            self._load_data()

        # RAG: 检索 CV 定版相关知识
        rag_context = self._retrieve_knowledge(
            "LightGBM cross validation OOT 评估 模型定版")
        if rag_context:
            logger.info(f"  [RAG] CV 知识已加载 ({len(rag_context)} 字符)")

        phase2_cfg = self.modeling_cfg.get("phase2", {})
        if not phase2_cfg.get("enabled", True):
            logger.info("环节二已禁用，跳过")
            return

        nfold = phase2_cfg.get("nfold", 5)
        stratified = phase2_cfg.get("stratified", True)
        eval_min_samples = phase2_cfg.get("eval_min_samples", 2000)

        base_params = self.modeling_cfg.get("params", {}).copy()
        base_params.setdefault("boosting_type", "gbdt")
        base_params.setdefault("objective", "binary")
        base_params.setdefault("metric", "auc")
        base_params.setdefault("nthread", 8)
        base_params.setdefault("verbose", -1)

        num_boost_round = self.modeling_cfg.get("num_boost_round", 300)
        early_stopping = self.modeling_cfg.get("early_stopping_rounds", 50)

        # 加载环节一的最优参数
        # 方式1: 配置文件指定 phase1_result_path
        result_path = self.config.get("modeling", {}).get("phase1_result_path")
        if result_path and os.path.exists(result_path):
            with open(result_path, "r") as f:
                self.best_params_per_segment = json.load(f)
            logger.info(f"从配置文件加载环节一结果: {result_path}")
        # 方式2: 当前 context 中已有（run-all 在相同 ctx 运行）
        elif self.best_params_per_segment:
            logger.info("使用当前内存中的最优参数")
        # 方式3: 从 context artifact 加载
        else:
            params_path = self.ctx.get_artifact("phase1_best_params")
            if params_path and os.path.exists(params_path):
                with open(params_path, "r") as f:
                    self.best_params_per_segment = json.load(f)
                logger.info(f"从 artifact 加载环节一结果: {params_path}")
            else:
                logger.info("未找到环节一结果，使用配置中的默认参数")

        segments = self._get_segments()
        if not segments:
            logger.warning("没有符合条件的客群")
            return

        logger.info(f"待建模客群: {segments}")

        cv_model_dir = os.path.join(self.ctx.run_dir, "cv_models")
        os.makedirs(cv_model_dir, exist_ok=True)

        all_eval = []

        for seg in segments:
            seg_df = self.df[self.df[self.segment_col] == seg].copy()

            # 组装参数：基础参数 + 环节一最优（如有）
            params = base_params.copy()
            if seg in self.best_params_per_segment:
                params.update(self.best_params_per_segment[seg])
                # 整数参数类型修正
                for int_key in ["num_leaves", "max_depth", "min_data_in_leaf"]:
                    if int_key in params:
                        params[int_key] = int(params[int_key])

            logger.info(f"\n  ───── 客群: {seg} (样本={len(seg_df)}, "
                        f"bad_rate={seg_df[self.label_col].mean():.4f}) ─────")
            logger.info(f"  参数: {params}")

            # 环节二：lgb.cv 定版
            cvbooster, fi_df, pred = run_phase2_cv(
                df=seg_df,
                features=self.features,
                label=self.label_col,
                params=params,
                num_boost_round=num_boost_round,
                nfold=nfold,
                stratified=stratified,
                early_stopping_rounds=early_stopping,
                segment_name=seg,
            )

            self.cv_models[seg] = cvbooster

            # 保存 cvbooster
            model_path = os.path.join(cv_model_dir, f"model_{seg}.pkl")
            joblib.dump(cvbooster, model_path)
            logger.info(f"  模型已保存: {model_path}")

            # 保存特征重要性
            fi_path = os.path.join(cv_model_dir, f"feature_importance_{seg}.csv")
            fi_df.to_csv(fi_path, index=False)

            # 添加预测值到原始数据
            self.df.loc[self.df[self.segment_col] == seg, "pred"] = pred

            # 评估 train/oot
            train_mask = (self.df[self.segment_col] == seg) & \
                         (self.df[self.tag_col].str.contains("train|test", na=False))
            oot_mask = (self.df[self.segment_col] == seg) & \
                       (self.df[self.tag_col] == "oot")

            if train_mask.sum() > 0:
                train_ks, train_auc = ks_auc_eval(
                    self.df[train_mask], "pos", self.label_col, "pred"
                )
            else:
                train_ks, train_auc = 0, 0

            if oot_mask.sum() > 0:
                oot_ks, oot_auc = ks_auc_eval(
                    self.df[oot_mask], "pos", self.label_col, "pred"
                )
            else:
                oot_ks, oot_auc = 0, 0

            gap = round(abs(train_auc - oot_auc), 4)

            print(f"\n  [{seg}] 定版模型效果:")
            print(f"    Train KS={train_ks:.4f}  AUC={train_auc:.4f}")
            print(f"    OOT   KS={oot_ks:.4f}  AUC={oot_auc:.4f}")
            print(f"    OOT-Train AUC gap={gap:.4f}")

            all_eval.append({
                "segment": seg,
                "tag": "train", "ks": train_ks, "auc": train_auc, "gap": "-"
            })
            all_eval.append({
                "segment": seg,
                "tag": "oot", "ks": oot_ks, "auc": oot_auc, "gap": gap
            })

            # 逐月评估（如 jinrui_v5_define.py）
            time_col = self.config.get("data", {}).get("time_column", "mon")
            if time_col in seg_df.columns:
                monthly_records = []
                for mm in sorted(seg_df[time_col].unique()):
                    mon_mask = (self.df[self.segment_col] == seg) & \
                               (self.df[time_col] == mm)
                    if mon_mask.sum() >= eval_min_samples:
                        mon_ks, mon_auc = ks_auc_eval(
                            self.df[mon_mask], "pos", self.label_col, "pred"
                        )
                        monthly_records.append({
                            "segment": seg, "mon": mm,
                            "ks": mon_ks, "auc": mon_auc,
                            "n": int(mon_mask.sum()),
                        })

                if monthly_records:
                    mon_df = pd.DataFrame(monthly_records)
                    mon_path = os.path.join(cv_model_dir, f"eval_monthly_{seg}.csv")
                    mon_df.to_csv(mon_path, index=False)
                    print(f"    逐月评估: {mon_path}")
                    print(f"    各月 AUC: ", [f"{r['mon']}={r['auc']:.4f}"
                                              for r in monthly_records])

        # 保存汇总评估结果
        if all_eval:
            eval_df = pd.DataFrame(all_eval)
            eval_path = self.ctx.register_artifact("phase2_eval", "phase2_eval.csv")
            eval_df.to_csv(eval_path, index=False)
            logger.info(f"评估汇总: {eval_path}")

            # Pivot 表
            pivot = eval_df.pivot_table(
                index="segment", columns="tag", values=["ks", "auc"]
            ).round(4)
            pivot.columns = [f"{col[1]}_{col[0]}" for col in pivot.columns]
            if "oot_auc" in pivot.columns and "train_auc" in pivot.columns:
                pivot["gap"] = abs(pivot["train_auc"] - pivot["oot_auc"])
            print(f"\n  ==== 环节二汇总 ====")
            print(pivot.to_string())

        self._save_prompt_payload(
            "phase2",
            "基于已选参数完成定版训练、OOT 评估和稳定性判断",
            last_step_result={
                "status": "success",
                "artifacts": [self.ctx.get_artifact("phase2_eval")],
                "metrics": {
                    "segment_count": len(self.cv_models),
                    "gap_by_segment": {row.get("segment"): row.get("gap") for row in all_eval if row.get("tag") == "oot"},
                },
                "key_findings": [f"完成 {len(self.cv_models)} 个客群的定版训练"],
                "issues": [],
            },
            rag_query="LightGBM cross validation OOT 评估 模型定版",
            rag_context=rag_context,
        )

        # 自动沉淀：本次定版模型效果
        self._auto_extract_and_save("phase2")

        return step_summary("定版模型完成", self.ctx,
                            list(self.cv_models.keys()),
                            auto_yes=self.auto_yes,
                            agent=self)

    def _run_stage_with_gate(self, stage_name: str, stage_fn):
        """运行可交互阶段，支持用户在阶段完成后选择重跑。"""
        while True:
            decision = stage_fn()
            if decision is None:
                return
            if isinstance(decision, StepDecision) and decision.action == "rerun":
                logger.info(f"阶段 '{stage_name}' 准备重跑，原因: {decision.reason or '用户要求重跑'}")
                continue
            return

    # ====================================================================
    # 全流程
    # ====================================================================

    def generate_report(self, variant: int = None) -> str:
        """生成建模 HTML 报告

        基于 phase2 产出（eval_df, monthly, feature_importance, pred）生成完整报告。

        Args:
            variant: 特征组合变体编号（None=初始版本）

        Returns:
            HTML 报告路径
        """
        from core.viz_model import build_modeling_html

        if variant is not None:
            eval_path = os.path.join(self.ctx.run_dir, f"phase2_eval_v{variant}.csv")
            cv_model_dir = os.path.join(self.ctx.run_dir, f"cv_models_v{variant}")
            report_path = os.path.join(self.ctx.run_dir, f"modeling_report_v{variant}.html")
        else:
            eval_path = self.ctx.get_artifact("phase2_eval")
            cv_model_dir = os.path.join(self.ctx.run_dir, "cv_models")
            report_path = os.path.join(self.ctx.run_dir, "modeling_report.html")

        if not eval_path or not os.path.exists(eval_path):
            logger.warning("未找到 phase2_eval.csv，无法生成报告")
            return ""

        eval_df = pd.read_csv(eval_path)

        # 加载逐月评估
        monthly_data = {}
        for seg in self.cv_models:
            mon_path = os.path.join(cv_model_dir, f"eval_monthly_{seg}.csv")
            if os.path.exists(mon_path):
                monthly_data[seg] = pd.read_csv(mon_path)

        # 加载特征重要性
        fi_data = {}
        for seg in self.cv_models:
            fi_path = os.path.join(cv_model_dir, f"feature_importance_{seg}.csv")
            if os.path.exists(fi_path):
                fi_data[seg] = pd.read_csv(fi_path)

        # 单调性控制台警告
        if self.df is not None and "pred" in self.df.columns:
            from core.viz_model import decile_analysis, check_strict_monotonic
            for tag_name, tag_filter in [("Train", "train|test"), ("OOT", "oot")]:
                sub = self.df[self.df[self.tag_col].str.contains(tag_filter, na=False)]
                if len(sub) >= 10:
                    dd = decile_analysis(sub, "pred", self.label_col)
                    mono, viol = check_strict_monotonic(dd)
                    if not mono:
                        v_str = ", ".join([f"箱{v[0]}→{v[1]}" for v in viol])
                        print(f"  ⚠️ {tag_name} 集 lift 非严格单调（{v_str}），已在报告中标注")

        # SHAP 特征解释性
        shap_imp = self._compute_shap_importance()

        build_modeling_html(
            eval_df=eval_df,
            monthly_data=monthly_data,
            fi_data=fi_data,
            df=self.df,
            pred_col="pred",
            label_col=self.label_col,
            tag_col=self.tag_col,
            features=self.features,
            segment_col=self.segment_col,
            phase1_params=self.best_params_per_segment,
            shap_importance=shap_imp,
            save_path=report_path,
        )
        return report_path

    def _compute_shap_importance(self) -> Optional[Dict[str, float]]:
        """计算 SHAP 特征重要性（跨客群汇总）

        使用 LightGBM 内置的 pred_contrib=True 获取 SHAP 值，
        对每个客群的 cvbooster（取第 1 个 fold），采样 <=2000 行，
        汇总为全局 mean(|SHAP|) 特征重要性。

        Returns:
            {feature: mean_abs_shap} 以及方向信息嵌入到值中
        """
        if not self.cv_models or self.df is None or "pred" not in self.df.columns:
            return None

        logger.info("计算 SHAP 特征重要性 (使用 LightGBM pred_contrib)...")
        all_abs = []
        all_pos = []
        all_neg = []
        all_pct_pos = []
        sample_count = 0
        max_total = 10000
        seg_samples = 2000

        for seg, cvbooster in self.cv_models.items():
            seg_df = self.df[self.df[self.segment_col] == seg]
            if len(seg_df) < 100:
                continue
            sample = seg_df.sample(min(len(seg_df), seg_samples), random_state=42)
            X = sample[self.features].values

            booster = cvbooster.boosters[0]
            try:
                shap_values = booster.predict(X, pred_contrib=True)
            except Exception as e:
                logger.warning(f"  客群 {seg} SHAP 计算失败: {e}")
                continue

            shap_contrib = shap_values[:, :-1]  # (n_samples, n_features)
            all_abs.append(np.abs(shap_contrib).mean(axis=0))
            all_pos.append(shap_contrib.clip(0).mean(axis=0))
            all_neg.append(shap_contrib.clip(max=0).mean(axis=0))
            all_pct_pos.append((shap_contrib > 0).mean(axis=0))
            sample_count += len(sample)
            if sample_count >= max_total:
                break

        if not all_abs:
            return None

        avg_abs = np.mean(all_abs, axis=0)
        avg_pos = np.mean(all_pos, axis=0)
        avg_neg = np.mean(all_neg, axis=0)
        avg_pct = np.mean(all_pct_pos, axis=0)

        result = {
            feat: {
                "mean_abs": float(avg_abs[i]),
                "mean_pos": float(avg_pos[i]),
                "mean_neg": float(avg_neg[i]),
                "pct_pos": float(avg_pct[i]),
            }
            for i, feat in enumerate(self.features)
        }
        # 按 mean_abs 降序排列
        result = dict(sorted(result.items(), key=lambda x: x[1]["mean_abs"], reverse=True))
        logger.info(f"SHAP 计算完成（含方向），采样 {sample_count} 行")
        return result

    def _prompt_new_features(self, variant: int = None) -> list:
        """询问用户是否想尝试不同的特征组合

        Args:
            variant: 当前变体编号（用于报告路径提示）

        Returns:
            新的特征列表，如果用户不想尝试则返回 None
        """
        if self.auto_yes:
            return None

        report_suffix = f"_v{variant}" if variant else ""
        report_path = os.path.join(self.ctx.run_dir, f"modeling_report{report_suffix}.html")

        feature_combo = "+".join(self.features)
        print(f"\n{'=' * 60}")
        print(f"  当前特征组合: {feature_combo}")
        print(f"{'=' * 60}")
        print(f"  📊 HTML 报告: {report_path}")
        print()

        while True:
            choice = input("  是否想尝试不同的特征组合？(y=尝试新组合 n=结束 r=重新查看报告): ").strip().lower()
            if choice in ("n", "no", ""):
                return None
            elif choice in ("r", "report"):
                if os.path.exists(report_path):
                    print(f"  📊 报告路径: {report_path}")
                else:
                    print(f"  报告文件不存在")
                continue
            elif choice in ("y", "yes"):
                print(f"\n  当前特征 ({len(self.features)} 个): {', '.join(self.features)}")
                print(f"  可用列 ({len(self.df.columns)} 个): ", end="")
                # 显示数值列和 ID 列
                id_cols = set(self.config.get("data", {}).get("id_columns", []))
                exclude = id_cols | {self.label_col, self.segment_col, self.tag_col, "pred"}
                numeric_cols = [c for c in self.df.columns
                                if c not in exclude and self.df[c].dtype in ("int64", "float64")]
                # 只显示前 30 个
                for c in numeric_cols[:30]:
                    print(f"{c}", end=" ")
                if len(numeric_cols) > 30:
                    print("...")
                else:
                    print()

                new_feats = input("  请输入新的特征列名（逗号分隔，留空取消）: ").strip()
                if not new_feats:
                    continue

                feat_list = [f.strip() for f in new_feats.split(",") if f.strip()]
                # 验证存在
                missing = [f for f in feat_list if f not in self.df.columns]
                if missing:
                    print(f"  ❌ 以下列不存在: {missing}，请重新输入")
                    continue
                if not feat_list:
                    continue
                return feat_list
            else:
                print("  请输入 y/n/r")

    def _report_iteration_gate(self, report_path: str, variant: int = None) -> list:
        """报告生成后的统一 gate。

        continue: 结束当前报告轮次
        rerun/edit: 进入新特征组合输入并重跑 phase2
        """
        label = "模型报告确认" if variant is None else f"模型报告确认 v{variant}"
        summary = (
            f"  当前报告已生成\n"
            f"    - 报告: {report_path}\n"
            f"    - 当前特征数: {len(self.features) if self.features else 0}\n"
            f"    - 当前特征: {', '.join((self.features or [])[:10])}"
        )
        decision = workflow_step_gate(
            step_name=label,
            summary=summary,
            detail_path=report_path,
            auto_yes=self.auto_yes,
            save_knowledge=self._save_knowledge,
            allow_rerun=True,
            allow_edit=True,
            allow_view_report=True,
        )
        if decision.action == "continue":
            return None
        return self._prompt_new_features(variant=variant)

    def _rerun_phase2(self, variant: int = 1):
        """使用新的特征列表重新运行 phase2（保留 phase1 最优参数）

        Args:
            variant: 变体编号（用于输出目录）
        """
        logger.info(f"  使用新特征重新运行 phase2 (v{variant}): {self.features}")

        phase2_cfg = self.modeling_cfg.get("phase2", {})
        nfold = phase2_cfg.get("nfold", 5)
        stratified = phase2_cfg.get("stratified", True)
        eval_min_samples = phase2_cfg.get("eval_min_samples", 2000)

        base_params = self.modeling_cfg.get("params", {}).copy()
        base_params.setdefault("boosting_type", "gbdt")
        base_params.setdefault("objective", "binary")
        base_params.setdefault("metric", "auc")
        base_params.setdefault("nthread", 8)
        base_params.setdefault("verbose", -1)

        num_boost_round = self.modeling_cfg.get("num_boost_round", 300)
        early_stopping = self.modeling_cfg.get("early_stopping_rounds", 50)

        # 清空旧预测
        if "pred" in self.df.columns:
            self.df.drop(columns=["pred"], inplace=True)

        variant_dir = os.path.join(self.ctx.run_dir, f"cv_models_v{variant}")
        os.makedirs(variant_dir, exist_ok=True)

        self.cv_models = {}
        all_eval = []

        for seg in self._get_segments():
            seg_df = self.df[self.df[self.segment_col] == seg].copy()

            params = base_params.copy()
            if seg in self.best_params_per_segment:
                params.update(self.best_params_per_segment[seg])
                for int_key in ["num_leaves", "max_depth", "min_data_in_leaf"]:
                    if int_key in params:
                        params[int_key] = int(params[int_key])

            logger.info(f"\n  ───── 客群: {seg} (新特征: {len(self.features)} 个) ─────")

            try:
                cvbooster, fi_df, pred = run_phase2_cv(
                    df=seg_df,
                    features=self.features,
                    label=self.label_col,
                    params=params,
                    num_boost_round=num_boost_round,
                    nfold=nfold,
                    stratified=stratified,
                    early_stopping_rounds=early_stopping,
                    segment_name=seg,
                )
            except Exception as e:
                logger.error(f"  客群 {seg} phase2 失败: {e}")
                continue

            self.cv_models[seg] = cvbooster

            model_path = os.path.join(variant_dir, f"model_{seg}.pkl")
            joblib.dump(cvbooster, model_path)

            fi_path = os.path.join(variant_dir, f"feature_importance_{seg}.csv")
            fi_df.to_csv(fi_path, index=False)

            self.df.loc[self.df[self.segment_col] == seg, "pred"] = pred

            train_mask = (self.df[self.segment_col] == seg) & \
                         (self.df[self.tag_col].str.contains("train|test", na=False))
            oot_mask = (self.df[self.segment_col] == seg) & \
                       (self.df[self.tag_col] == "oot")

            if train_mask.sum() > 0:
                train_ks, train_auc = ks_auc_eval(
                    self.df[train_mask], "pos", self.label_col, "pred"
                )
            else:
                train_ks, train_auc = 0, 0

            if oot_mask.sum() > 0:
                oot_ks, oot_auc = ks_auc_eval(
                    self.df[oot_mask], "pos", self.label_col, "pred"
                )
            else:
                oot_ks, oot_auc = 0, 0

            gap = round(abs(train_auc - oot_auc), 4)
            all_eval.append({"segment": seg, "tag": "train",
                             "ks": train_ks, "auc": train_auc, "gap": "-"})
            all_eval.append({"segment": seg, "tag": "oot",
                             "ks": oot_ks, "auc": oot_auc, "gap": gap})

            # 逐月评估
            time_col = self.config.get("data", {}).get("time_column", "mon")
            if time_col in seg_df.columns:
                monthly_records = []
                for mm in sorted(seg_df[time_col].unique()):
                    mon_mask = (self.df[self.segment_col] == seg) & \
                               (self.df[time_col] == mm)
                    if mon_mask.sum() >= eval_min_samples:
                        mon_ks, mon_auc = ks_auc_eval(
                            self.df[mon_mask], "pos", self.label_col, "pred"
                        )
                        monthly_records.append({
                            "segment": seg, "mon": mm,
                            "ks": mon_ks, "auc": mon_auc,
                            "n": int(mon_mask.sum()),
                        })
                if monthly_records:
                    mon_df = pd.DataFrame(monthly_records)
                    mon_df.to_csv(os.path.join(variant_dir, f"eval_monthly_{seg}.csv"),
                                  index=False)

        if all_eval:
            eval_df = pd.DataFrame(all_eval)
            eval_path = os.path.join(variant_dir, "phase2_eval_{variant}.csv")
            eval_df.to_csv(eval_path.replace("{variant}", str(variant)), index=False)
            # 也保存到主目录
            eval_path_main = os.path.join(self.ctx.run_dir,
                                          f"phase2_eval_v{variant}.csv")
            eval_df.to_csv(eval_path_main, index=False)

            pivot = eval_df.pivot_table(
                index="segment", columns="tag", values=["ks", "auc"]
            ).round(4)
            pivot.columns = [f"{c[1]}_{c[0]}" for c in pivot.columns]
            if "oot_auc" in pivot.columns and "train_auc" in pivot.columns:
                pivot["gap"] = abs(pivot["train_auc"] - pivot["oot_auc"])
            print(f"\n  ==== 新特征组合效果 (v{variant}) ====")
            print(pivot.to_string())

        print(f"  ✅ 新特征组合完成，模型目录: {variant_dir}")

    def run_all(self):
        """全流程：环节一（参数搜索）→ 环节二（CV 定版）→ HTML 报告 → 交互调优"""
        logger.info("===== Modeling Agent 双环节全流程 =====")
        try:
            if self._run_scenario_dispatch():
                self._stage_knowledge_candidates()
                return

            self._run_stage_with_gate("phase1", self.phase1)
            self._run_stage_with_gate("phase2", self.phase2)
            self.ctx.write_summary()

            # 打印最终模型路径
            cv_model_dir = os.path.join(self.ctx.run_dir, "cv_models")
            if os.path.exists(cv_model_dir):
                models = [f for f in os.listdir(cv_model_dir) if f.endswith(".pkl")]
                print(f"\n  [最终产出]")
                print(f"    CV 模型目录: {cv_model_dir}")
                for m in models:
                    print(f"      {m}")

            logger.info(f"===== 建模完成，产出目录: {self.ctx.run_dir} =====")

            # 生成 HTML 报告
            report_path = self.generate_report(variant=None)
            if not report_path:
                return

            # 交互循环：尝试不同特征组合
            variant = 0
            while True:
                new_features = self._report_iteration_gate(
                    report_path,
                    variant=variant if variant > 0 else None,
                )
                if new_features is None:
                    break

                variant += 1
                old_features = self.features[:]
                self.features = new_features
                logger.info(f"切换到新特征组合 (v{variant}): {self.features}")

                # 用新特征重新运行 phase2
                self._rerun_phase2(variant=variant)

                # 生成新报告
                report_path = self.generate_report(variant=variant)
                if report_path:
                    print(f"  📊 新报告: {report_path}")

            print(f"\n  ✅ 建模流程结束")
            print(f"     初始报告: {self.ctx.run_dir}/modeling_report.html")
            if variant > 0:
                print(f"     变体报告: {self.ctx.run_dir}/modeling_report_v*.html")

            self._stage_knowledge_candidates()

        except StepInterrupted:
            logger.warning("建模被用户中断")
            self.ctx.write_summary()
        except GuardrailBlock as e:
            logger.error(f"安全检查未通过:\n{e}")
            self.ctx.write_summary()

    def export_report_json(self, tricks_used: list = None) -> dict:
        """导出标准化的建模报告 JSON，供 HybridModelingAgent 消费。"""
        if self.df is None or self.features is None:
            logger.warning("数据未加载，无法导出报告")
            return {}

        # 收集各 segment 评估指标
        seg_metrics = {}
        for seg, cvbooster in self.cv_models.items():
            seg_mask = self.df[self.segment_col] == seg
            seg_df = self.df[seg_mask]
            train_mask = seg_mask & self.df[self.tag_col].str.contains("train|test", na=False)
            oot_mask = seg_mask & (self.df[self.tag_col] == "oot")

            train_auc = 0.0
            oot_auc = 0.0
            if train_mask.sum() > 0 and "pred" in self.df.columns:
                _, train_auc = ks_auc_eval(self.df[train_mask], "pos", self.label_col, "pred")
            if oot_mask.sum() > 0 and "pred" in self.df.columns:
                _, oot_auc = ks_auc_eval(self.df[oot_mask], "pos", self.label_col, "pred")

            seg_metrics[seg] = {
                "n_train": int(train_mask.sum()),
                "n_oot": int(oot_mask.sum()),
                "auc_train": round(float(train_auc), 4),
                "auc_oot": round(float(oot_auc), 4),
                "gap": round(float(abs(train_auc - oot_auc)), 4),
            }

        # Top features
        top_features = []
        fi_data = self._load_feature_importance()
        if fi_data:
            for seg, fi_df in fi_data.items():
                for _, row in fi_df.head(10).iterrows():
                    top_features.append({
                        "name": row["feature"],
                        "importance_gain": float(row.get("gain", 0)),
                        "importance_split": float(row.get("split", 0)),
                        "segment": seg,
                    })

        # 总体指标
        gr = self.get_guardrails()
        overall_auc_oot = round(float(pd.DataFrame([
            v for v in seg_metrics.values() if v["n_oot"] > 0
        ])["auc_oot"].mean()), 4) if seg_metrics else 0.0

        report = {
            "dataset_info": {
                "rows": len(self.df) if self.df is not None else 0,
                "features_count": len(self.features) if self.features else 0,
                "segments_count": len(seg_metrics),
            },
            "agent_info": {
                "profile": self.profile,
                "guardrails": gr,
            },
            "features_used": self.features or [],
            "feature_count": len(self.features) if self.features else 0,
            "lgb_params": self.modeling_cfg.get("params", {}),
            "best_params_per_segment": self.best_params_per_segment,
            "segments": seg_metrics,
            "top_features": top_features[:20],
            "overall_auc_oot": overall_auc_oot,
            "tricks_used": tricks_used or [],
            "ensemble": "single",
            "scenario_recommendation": self._scenario_recommendation or {},
        }
        return report

    def _load_feature_importance(self) -> dict:
        """从 cv_models 目录加载已保存的特征重要性 CSV"""
        cv_model_dir = os.path.join(self.ctx.run_dir, "cv_models")
        if not os.path.exists(cv_model_dir):
            return {}
        fi_data = {}
        for fname in os.listdir(cv_model_dir):
            if fname.startswith("feature_importance_") and fname.endswith(".csv"):
                seg = fname.replace("feature_importance_", "").replace(".csv", "")
                fi_data[seg] = pd.read_csv(os.path.join(cv_model_dir, fname))
        return fi_data

    # ====================================================================
    # 兼容旧接口（单步训练 + 评估）
    # ====================================================================

    def train(self):
        """旧接口：单模型训练（不按客群拆分）"""
        logger.info("=" * 40)
        logger.info("模型训练（单模型模式）")
        logger.info("=" * 40)

        if self.df is None:
            self._load_data()

        gr = check_data_quality(self.df, self.config)
        gr.log_to_context(self.ctx)
        gr.raise_if_blocked()

        train_df = self.df[self.df[self.tag_col].str.contains("train|test", na=False)].copy()
        oot_df = self.df[self.df[self.tag_col] == "oot"].copy()

        if len(train_df) < 1000 or len(oot_df) < 100:
            raise GuardrailBlock(f"训练集({len(train_df)})或验证集({len(oot_df)})样本不足")

        time_col = self.config.get("data", {}).get("time_column")
        if time_col and time_col in self.df.columns:
            gr_t = check_time_leakage(train_df, oot_df, time_col)
            gr_t.log_to_context(self.ctx)
            gr_t.raise_if_blocked()

        model, train_ks, train_auc, oot_ks, oot_auc = run_lgb_train(
            train_df, oot_df, self.features, self.label_col, self.modeling_cfg,
        )

        model_path = self.ctx.register_artifact("model", "model.txt")
        model.save_model(model_path)

        fi_df = feature_importance_report(
            self.model, self.model.feature_name(),
            save_path=self.ctx.register_artifact("feature_importance",
                                                  "feature_importance.csv"),
        )
        self.model = model

        print(f"\n  [模型效果]")
        print(f"    Train KS={train_ks:.4f}  AUC={train_auc:.4f}")
        print(f"    OOT   KS={oot_ks:.4f}  AUC={oot_auc:.4f}")
        gap = abs(train_auc - oot_auc)
        gap_flag = "⚠️ gap 偏大" if gap > 0.05 else "OK"
        print(f"    Train-OOT AUC gap={gap:.4f}  {gap_flag}")
        print(f"    Top 5 特征:")
        for _, row in fi_df.head(5).iterrows():
            print(f"      {row['feature']:20s}  gain={row['gain']:.2f}  split={row['split']}")

        gr = check_performance(oot_ks, self.config.get("selection", {}).get("min_ks", 0.1))
        gr.log_to_context(self.ctx)

        self.df["pred"] = self.model.predict(self.df[self.model.feature_name()])

        return step_summary("模型训练", self.ctx,
                    ["model", "feature_importance"],
                    auto_yes=self.auto_yes)

    def segment_eval(self):
        """旧接口：不分环节的分客群评估"""
        logger.info("=" * 40)
        logger.info("分客群评估")
        logger.info("=" * 40)

        if self.df is None:
            self._load_data()

        if "pred" not in self.df.columns:
            logger.warning("未找到预测值，正在重新训练...")
            self.train()

        min_samples = self.config.get("selection", {}).get("min_samples", 2000)

        if self.segment_col in self.df.columns:
            seg_counts = self.df[self.segment_col].value_counts().to_dict()
            gr = check_segment_min_samples(seg_counts, min_samples)
            gr.log_to_context(self.ctx)

        eval_df = run_segment_eval(
            self.df, self.label_col, pred_col="pred",
            segment_col=self.segment_col, tag_col=self.tag_col,
            min_samples=min_samples,
        )

        if eval_df.empty:
            logger.warning("没有符合条件的客群用于评估")
            return

        path = self.ctx.write_report_csv(
            segment_eval_report(eval_df), "segment_eval"
        )

        print(f"\n  [分客群效果]")
        if "segment" in eval_df.columns and "tag" in eval_df.columns:
            pivot = eval_df.pivot_table(
                index="segment", columns="tag",
                values=["ks", "auc"],
            ).round(4)
            pivot.columns = [f"{col[1]}_{col[0]}" for col in pivot.columns]
            pivot["gap_auc"] = abs(pivot.get("train_auc", 0) - pivot.get("oot_auc", 0))
            print(pivot.to_string())
            pivot.to_csv(path.replace(".csv", "_pivot.csv"))

        return step_summary("分客群评估", self.ctx, ["segment_eval"],
                    auto_yes=self.auto_yes)
