"""JudgeAgent — 融合评审 Agent

对比 ScenarioModelingAgent 和 KaggleModelingAgent 的建模结果，
执行差异分析、归因推理、风险检查、融合建议。

流程：
    Step 0: 准备（获取 scenario + kaggle 报告）
  Step 1: 规则差异识别（特征/参数/性能）
  Step 2: Claude API 差异归因
  Step 3: 规则风险检查
  Step 4: Claude API 融合建议
  Step 5: 融合方案验证（训练 + 评估）
  Step 6: 生成评审报告
"""
import os
import json
import datetime
from typing import Optional

import pandas as pd
import numpy as np

from core.logger import logger
from core.context import RunContext
from core.config import get_output_dir, load_config
from core.human_loop import step_summary, confirm, StepInterrupted, StepDecision
from core.guardrails import GuardrailBlock
from core.prompting import build_prompt_payload
from core.rag import KnowledgeBase
from skills.lgb_trainer import run_lgb_train, ks_auc_eval


class JudgeAgent:
    """裁判评审 Agent

    Args:
        config: 融合配置（引用 scenario_config + kaggle_config 路径）
        auto_yes: 是否跳过 human-in-the-loop
    """

    def __init__(self, config: dict, auto_yes: bool = False):
        self.config = config
        self.auto_yes = auto_yes

        judge_cfg = config.get("judge", {})
        self.scenario_config_path = judge_cfg.get("scenario_config") or judge_cfg.get("dev_config")
        self.kaggle_config_path = judge_cfg.get("kaggle_config")
        self.auto_run_agents = judge_cfg.get("auto_run_agents", True)

        self.output_root = get_output_dir(config)
        self.ctx = RunContext(config, self.output_root)

        # 状态
        self.scenario_report = None
        self.kaggle_report = None
        self.diff_result = None
        self.attribution_result = None
        self.risk_result = None
        self.fusion_result = None
        self.validation_result = None

        # RAG（延迟初始化）
        self._rag = None
        self._prompt_payloads = {}

    def _build_llm_payload(self, stage_name: str, stage_goal: str,
                           last_step_result: Optional[dict] = None,
                           rag_query: str = "", rag_context: str = "") -> dict:
        top_knowledge = []
        if rag_context:
            snippets = [part.strip() for part in rag_context.split("来源:") if part.strip()]
            for idx, snippet in enumerate(snippets[:3], 1):
                top_knowledge.append({
                    "title": f"RAG片段{idx}",
                    "source": "rag",
                    "key_takeaway": " ".join(snippet.split())[:240],
                    "relevance_to_current_stage": "Hybrid 阶段参考",
                })

        return build_prompt_payload(
            "hybrid",
            stage_name={
                "diff": "hybrid_diff",
                "attribution": "attribution",
                "fusion": "fusion",
                "validation": "validation",
                "report": "report",
            }.get(stage_name),
            runtime_context={
                "task": {
                    "task_id": f"{self.ctx.project_name}_{stage_name}",
                    "agent_type": "hybrid",
                    "current_stage": stage_name,
                    "stage_goal": stage_goal,
                    "auto_yes": self.auto_yes,
                },
                "scenario_routing": {
                    "recommended_scenario": self._current_knowledge_scenario_id(),
                    "reason": "来自 scenario report 或特征规模推断",
                },
                "config_snapshot": {
                    "profile": "hybrid",
                    "params_summary": {
                        "scenario_params": (self.scenario_report or {}).get("lgb_params", {}),
                        "kaggle_params": (self.kaggle_report or {}).get("lgb_params", {}),
                    },
                    "guardrails": {},
                    "selection_rules": {},
                    "workflow_options": self.config.get("judge", {}),
                },
                "rag_context": {
                    "retrieval_goal": "为 hybrid 差异归因、融合建议和验证提供参考",
                    "query": rag_query,
                    "categories": ["scenario", "kaggle"],
                    "top_knowledge": top_knowledge,
                    "caveats": [],
                    "ignored_conflicts": [],
                },
                "last_step_result": last_step_result or {"status": "not_run", "artifacts": [], "metrics": {}, "key_findings": [], "issues": []},
                "conversation_summary": {
                    "completed_steps": self.ctx._meta.get("completed_steps", []),
                    "confirmed_decisions": self.ctx._meta.get("confirmed_decisions", []),
                    "rejected_options": self.ctx._meta.get("rejected_options", []),
                    "pending_questions": [],
                    "user_preferences_in_this_run": [],
                    "important_changes_since_start": self.ctx._meta.get("important_changes_since_start", []),
                },
                "human_loop_state": {
                    "user_last_decision": self.ctx._meta.get("last_user_decision", "none"),
                    "user_feedback": "",
                    "requested_changes": [],
                    "needs_confirmation": True,
                },
            },
        )

    def _ensure_rag(self):
        if self._rag is None:
            self._rag = KnowledgeBase()
            try:
                self._rag.build_index()
            except Exception as e:
                logger.warning(f"RAG 索引构建失败: {e}")

    def _current_knowledge_scenario_id(self) -> Optional[str]:
        scenario_report = self.scenario_report or {}
        recommendation = scenario_report.get("scenario_recommendation", {}) or {}
        scenario_id = recommendation.get("recommended_scenario")
        if scenario_id:
            return scenario_id

        feature_count = scenario_report.get("feature_count", 0) or 0
        if feature_count <= 10 and feature_count > 0:
            return "few_features"
        if feature_count > 10:
            return "many_features"
        return None

    def _save_knowledge(self, title: str, content: str) -> bool:
        """将 hybrid 评审经验暂存为待确认知识候选。"""
        self._ensure_rag()
        if self._rag is None:
            return False

        scenario_id = self._current_knowledge_scenario_id()
        if not scenario_id:
            logger.info("🧠 [知识候选] JudgeAgent 未识别到具体 scenario_id，跳过沉淀")
            return False

        try:
            full_content = (
                "## Hybrid 评审经验\n\n"
                f"- scenario_id: {scenario_id}\n"
                f"- stage_time: {datetime.datetime.now().isoformat()}\n\n"
                f"{content}\n"
            )
            path = self._rag.add_document(
                title=title,
                content=full_content,
                category="scenario",
                source_tag="auto_learned",
                confirmed=False,
                scenario_id=scenario_id,
            )
            logger.info(f"🧠 [知识候选] Hybrid 经验已进入待确认队列: {title} ({path})")
            return True
        except Exception as e:
            logger.warning(f"Hybrid 知识候选暂存失败: {e}")
            return False

    def _run_stage_with_gate(self, stage_name: str, stage_fn, artifacts=None, detail_path=None):
        """Judge 流程的统一步骤 gate。"""
        while True:
            stage_fn()
            decision = confirm(
                stage_name,
                f"  步骤 '{stage_name}' 已完成，可继续、重跑、修改后重跑或沉淀经验。",
                detail_path=detail_path,
                auto_yes=self.auto_yes,
                agent=self,
            )
            if isinstance(decision, StepDecision) and decision.action == "rerun":
                logger.info(f"Judge 阶段 '{stage_name}' 按用户要求重跑")
                continue
            return

    def _save_prompt_payload(self, stage_name: str, stage_goal: str,
                             last_step_result: Optional[dict] = None,
                             rag_query: str = "", rag_context: str = "") -> Optional[str]:
        payload = self._build_llm_payload(
            stage_name=stage_name,
            stage_goal=stage_goal,
            last_step_result=last_step_result,
            rag_query=rag_query,
            rag_context=rag_context,
        )
        path = self.ctx.register_artifact(f"prompt_payload_{stage_name}", f"prompt_payload_{stage_name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        self._prompt_payloads[stage_name] = path
        self.ctx.set_meta(f"prompt_payload_{stage_name}", path)
        logger.info(f"🧩 Hybrid prompt payload 已生成: {path}")
        return path

    def _retrieve_knowledge(self, query: str, n_results: int = 3,
                            max_chars: int = 1200,
                            categories: list = None) -> str:
        """从知识库检索与 query 相关的上下文

        JudgeAgent 默认同时查询 scenario + kaggle 两类知识。

        Args:
            query: 检索查询
            n_results: 每类返回片段数
            max_chars: 每类最大字符数
            categories: 知识类别列表，默认 ["scenario", "kaggle"]

        Returns:
            格式化上下文文本
        """
        self._ensure_rag()
        if self._rag is None:
            return ""

        categories = categories or ["scenario", "kaggle"]
        all_parts = []
        for cat in categories:
            try:
                ctx = self._rag.retrieve_context(
                    query, n_results=n_results, max_chars=max_chars, category=cat)
                if ctx:
                    all_parts.append(ctx)
                    logger.info(f"📚 [RAG][{cat}] 检索知识: 「{query}」 → {ctx.count('来源:')} 个片段")
            except Exception as e:
                logger.warning(f"RAG 检索失败 ({cat}): {e}")

        return "\n".join(all_parts)

    # ====================================================================
    # Step 0: 准备报告
    # ====================================================================

    def _load_or_run_reports(self):
        """获取 scenario + kaggle 报告

        优先从已有路径加载，否则自动运行 agent 生成。
        """
        logger.info("=" * 60)
        logger.info("【Step 0】准备建模报告")
        logger.info("=" * 60)

        judge_cfg = self.config.get("judge", {})

        # 尝试从指定路径加载
        scenario_report_path = judge_cfg.get("scenario_report_path", "") or judge_cfg.get("dev_report_path", "")
        kaggle_report_path = judge_cfg.get("kaggle_report_path", "")

        if scenario_report_path and os.path.exists(scenario_report_path):
            with open(scenario_report_path) as f:
                self.scenario_report = json.load(f)
            logger.info(f"加载 scenario 报告: {scenario_report_path}")
        elif self.auto_run_agents and self.scenario_config_path:
            logger.info("自动运行 ScenarioModelingAgent...")
            self._run_scenario_agent()

        if kaggle_report_path and os.path.exists(kaggle_report_path):
            with open(kaggle_report_path) as f:
                self.kaggle_report = json.load(f)
            logger.info(f"加载 kaggle 报告: {kaggle_report_path}")
        elif self.auto_run_agents and self.kaggle_config_path:
            logger.info("自动运行 KaggleModelingAgent...")
            self._run_kaggle_agent()

        if not self.scenario_report or not self.kaggle_report:
            raise GuardrailBlock(
                "缺少 scenario 或 kaggle 报告。请先运行 agent 生成报告，"
                "或在 judge_config.yaml 中配置 auto_run_agents: true")
        logger.info("两份报告已就绪")

    def _run_scenario_agent(self):
        """运行 ScenarioModelingAgent 生成报告"""
        from .scenario_agent import ScenarioModelingAgent
        cfg = load_config(self.scenario_config_path)
        cfg["_config_dir"] = os.path.dirname(os.path.abspath(self.scenario_config_path))
        agent = ScenarioModelingAgent(cfg, auto_yes=self.auto_yes)
        agent.run_all()
        self.scenario_report = agent.export_report_json()

    def _run_kaggle_agent(self):
        """运行 KaggleModelingAgent 生成报告"""
        from .kaggle_agent import KaggleModelingAgent
        cfg = load_config(self.kaggle_config_path)
        cfg["_config_dir"] = os.path.dirname(os.path.abspath(self.kaggle_config_path))
        agent = KaggleModelingAgent(cfg, auto_yes=self.auto_yes)
        agent.run_all()
        self.kaggle_report = agent.export_report_json()

    # ====================================================================
    # Step 1: 差异识别（规则）
    # ====================================================================

    def identify_diff(self):
        """规则驱动的差异识别"""
        logger.info("=" * 60)
        logger.info("【Step 1】差异识别")
        logger.info("=" * 60)

        scenario_report = self.scenario_report or {}
        k = self.kaggle_report or {}

        # 特征差异
        scenario_feats = set(scenario_report.get("features_used", []))
        kaggle_feats = set(k.get("features_used", []))

        # 参数差异
        scenario_params = scenario_report.get("best_params_per_segment", {}) or {}
        kaggle_params = k.get("best_params_per_segment", {}) or {}
        # 取所有 segment 参数的平均值对比
        p_diff = self._compare_params(scenario_params, kaggle_params)

        # 性能差异
        scenario_segs = scenario_report.get("segments", {}) or {}
        kaggle_segs = k.get("segments", {}) or {}
        perf_diff = self._compare_performance(scenario_segs, kaggle_segs)

        result = {
            "features": {
                "both_used": sorted(scenario_feats & kaggle_feats),
                "scenario_only": sorted(scenario_feats - kaggle_feats),
                "kaggle_only": sorted(kaggle_feats - dev_feats),
                "scenario_count": len(scenario_feats),
                "kaggle_count": len(kaggle_feats),
            },
            "params": {
                "scenario_params": scenario_report.get("lgb_params", {}),
                "kaggle_params": k.get("lgb_params", {}),
                "differences": p_diff,
            },
            "performance": {
                "scenario_overall_auc": scenario_report.get("overall_auc_oot", 0),
                "kaggle_overall_auc": k.get("overall_auc_oot", 0),
                "per_segment": perf_diff,
            },
        }

        self.diff_result = result

        # 打印摘要
        print(f"\n  [特征差异]")
        print(f"    scenario共同特征基数: {result['features']['scenario_count']} + {result['features']['kaggle_count']}")
        print(f"    共同: {len(result['features']['both_used'])} 个")
        print(f"    scenario独有: {len(result['features']['scenario_only'])} 个")
        print(f"    kaggle独有: {len(result['features']['kaggle_only'])} 个")
        print(f"  [性能对比]")
        print(f"    scenario OOT AUC: {result['performance']['scenario_overall_auc']:.4f}")
        print(f"    kaggle OOT AUC: {result['performance']['kaggle_overall_auc']:.4f}")

        # 保存差异结果
        diff_path = self.ctx.register_artifact("diff_result", "diff_result.json")
        with open(diff_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        self._save_prompt_payload(
            "diff",
            "对比 scenario 与 kaggle 结果，输出差异判断",
            last_step_result={
                "status": "success",
                "artifacts": [diff_path],
                "metrics": result["performance"],
                "key_findings": [
                    f"scenario独有特征 {len(result['features']['scenario_only'])} 个",
                    f"kaggle独有特征 {len(result['features']['kaggle_only'])} 个",
                ],
                "issues": [],
            },
        )

        return result

    def _compare_params(self, scenario_params, kaggle_params):
        """对比参数差异"""
        keys = ["num_leaves", "max_depth", "learning_rate", "min_data_in_leaf",
                "reg_alpha", "reg_lambda", "boosting_type"]
        diff = {}
        for key in keys:
            dv = self._avg_param(scenario_params, key)
            kv = self._avg_param(kaggle_params, key)
            if dv != kv:
                diff[key] = {"scenario": dv, "kaggle": kv}
        return diff

    def _avg_param(self, seg_params, key):
        """计算参数在所有 segment 中的平均值"""
        values = []
        for seg, params in seg_params.items():
            if key in params:
                v = params[key]
                if isinstance(v, (int, float)):
                    values.append(float(v))
                else:
                    values.append(float(v))
        return round(float(np.mean(values)), 4) if values else None

    def _compare_performance(self, scenario_segs, kaggle_segs):
        """逐 segment 性能对比"""
        all_segs = sorted(set(scenario_segs.keys()) | set(kaggle_segs.keys()))
        result = {}
        for seg in all_segs:
            d = scenario_segs.get(seg, {})
            k = kaggle_segs.get(seg, {})
            result[seg] = {
                "scenario_auc_oot": d.get("auc_oot", 0),
                "kaggle_auc_oot": k.get("auc_oot", 0),
                "scenario_gap": d.get("gap", 0),
                "kaggle_gap": k.get("gap", 0),
            }
        return result

    # ====================================================================
    # Step 2: 差异归因（Claude API）
    # ====================================================================

    def attribute_diff(self):
        """调用 Claude API 做差异归因分析"""
        logger.info("=" * 60)
        logger.info("【Step 2】差异归因分析")
        logger.info("=" * 60)

        if self.diff_result is None:
            raise GuardrailBlock("请先运行 identify_diff()")

        # 构造归因 prompt
        prompt = self._build_attribution_prompt()

        # RAG: 检索相关案例知识辅助归因
        rag_ctx = self._retrieve_knowledge(
            "模型差异归因 过拟合 特征穿越 生产 vs 竞赛",
            n_results=2, max_chars=800)
        if rag_ctx:
            prompt = rag_ctx + "\n" + prompt

        # 模拟 Claude API 调用 (后续替换为真实 API)
        prompt_payload = self._build_llm_payload(
            stage_name="attribution",
            stage_goal="解释 scenario 与 kaggle 结果差异的原因",
            last_step_result={
                "status": "success",
                "artifacts": [self.ctx.get_artifact("diff_result")],
                "metrics": (self.diff_result or {}).get("performance", {}),
                "key_findings": ["基于 diff_result 做差异归因"],
                "issues": [],
            },
            rag_query="模型差异归因 过拟合 特征穿越 生产 vs 竞赛",
            rag_context=rag_ctx,
        )
        attribution = self._call_claude(prompt, "attribution", prompt_payload=prompt_payload)

        # 保存
        attr_path = self.ctx.register_artifact("attribution_result",
                                                "attribution_result.json")
        with open(attr_path, "w", encoding="utf-8") as f:
            json.dump(attribution, f, ensure_ascii=False, indent=2)

        self._save_prompt_payload(
            "attribution",
            "解释 scenario 与 kaggle 结果差异的原因",
            last_step_result={
                "status": "success",
                "artifacts": [attr_path],
                "metrics": {"items": len(attribution.get('items', []))},
                "key_findings": [attribution.get("summary", "")],
                "issues": [],
            },
            rag_query="模型差异归因 过拟合 特征穿越 生产 vs 竞赛",
            rag_context=rag_ctx,
        )

        print(f"\n  [归因完成] 差异分析结果: {attr_path}")
        for item in attribution.get("items", []):
            print(f"    [{item.get('category','?')}] {item.get('description','')}")

        self.attribution_result = attribution
        return attribution

    def _build_attribution_prompt(self) -> str:
        """构造归因 prompt"""
        d = self.diff_result
        prompt = f"""
你是一位拥有10年以上经验的风控建模评审专家。请分析以下两份建模报告的差异，给出归因分析。

## 特征差异
    - 场景(scenario)特征数: {d['features']['scenario_count']}
- 竞赛(kaggle)特征数: {d['features']['kaggle_count']}
- 共同特征: {len(d['features']['both_used'])} 个
    - 场景独有特征: {len(d['features']['scenario_only'])} 个
- 竞赛独有特征: {len(d['features']['kaggle_only'])} 个

## 参数差异
{json.dumps(d['params']['differences'], indent=2, ensure_ascii=False)}

## 性能对比
- 场景 OOT AUC: {d['performance']['scenario_overall_auc']:.4f}
- 竞赛 OOT AUC: {d['performance']['kaggle_overall_auc']:.4f}
- 逐 segment: {json.dumps(d['performance']['per_segment'], indent=2, ensure_ascii=False)}

请按以下格式输出归因结果（JSON）：
{{
  "items": [
    {{
    "category": "A(Kaggle过于激进)/B(scenario过于保守)/C(合理差异)/D(值得深挖)",
      "dimension": "特征/参数/性能",
      "description": "差异描述",
      "reason": "归因分析",
      "suggestion": "处理建议"
    }}
  ],
  "summary": "整体结论"
}}
"""
        return prompt

    # ====================================================================
    # Step 3: 风险检查（规则）
    # ====================================================================

    def check_risks(self):
        """规则驱动的风险检查"""
        logger.info("=" * 60)
        logger.info("【Step 3】风险检查")
        logger.info("=" * 60)

        d = self.scenario_report or {}
        k = self.kaggle_report or {}
        scenario_segs = d.get("segments", {}) or {}
        kaggle_segs = k.get("segments", {}) or {}

        risks = []

        # 过拟合风险（CV AUC - OOT AUC gap）
        for seg in set(scenario_segs.keys()) | set(kaggle_segs.keys()):
            kv = kaggle_segs.get(seg, {})
            kgap = kv.get("gap", 0)
            if kgap > 0.05:
                risks.append({
                    "level": "red",
                    "type": "过拟合风险",
                    "detail": f"[kaggle] {seg}: gap={kgap:.4f} > 0.05",
                })
            elif kgap > 0.03:
                risks.append({
                    "level": "yellow",
                    "type": "过拟合风险",
                    "detail": f"[kaggle] {seg}: gap={kgap:.4f} > 0.03",
                })

        # 可解释性风险（特征数过多）
        if k.get("feature_count", 0) > 200:
            risks.append({
                "level": "yellow",
                "type": "可解释性风险",
                "detail": f"[kaggle] 特征数 {k.get('feature_count', 0)} > 200，可能难以解释",
            })

        # 复杂度风险（集成模型）
        if k.get("ensemble", "single") != "single":
            risks.append({
                "level": "yellow",
                "type": "复杂度风险",
                "detail": f"[kaggle] 集成方式: {k.get('ensemble', '?')}，注意维护成本",
            })

        if not risks:
            risks.append({
                "level": "green",
                "type": "无风险",
                "detail": "未检测到明显风险",
            })

        result = {"risks": risks, "risk_count": len(risks)}

        risk_path = self.ctx.register_artifact("risk_result", "risk_result.json")
        with open(risk_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"\n  [风险检查] 共 {len(risks)} 项")
        for r in risks:
            icon = {"red": "🔴", "yellow": "🟡", "green": "🟢"}.get(r["level"], "⚪")
            print(f"    {icon} [{r['type']}] {r['detail']}")

        self.risk_result = result
        return result

    # ====================================================================
    # Step 4: 融合建议（Claude API）
    # ====================================================================

    def generate_fusion_plan(self):
        """调用 Claude API 生成融合建议"""
        logger.info("=" * 60)
        logger.info("【Step 4】融合建议")
        logger.info("=" * 60)

        prompt = self._build_fusion_prompt()

        # RAG: 检索融合方案相关知识
        rag_ctx = self._retrieve_knowledge(
            "模型融合策略 Stacking 加权平均 特征融合 信贷风控",
            n_results=2, max_chars=800)
        if rag_ctx:
            prompt = rag_ctx + "\n" + prompt

        prompt_payload = self._build_llm_payload(
            stage_name="fusion",
            stage_goal="基于差异分析输出可验证的融合建议",
            last_step_result={
                "status": "success",
                "artifacts": [self.ctx.get_artifact("attribution_result"), self.ctx.get_artifact("risk_result")],
                "metrics": {
                    "risk_count": (self.risk_result or {}).get("risk_count", 0),
                    "attribution_items": len((self.attribution_result or {}).get("items", [])),
                },
                "key_findings": ["基于归因分析与风险检查生成融合建议"],
                "issues": [],
            },
            rag_query="模型融合策略 Stacking 加权平均 特征融合 信贷风控",
            rag_context=rag_ctx,
        )
        fusion = self._call_claude(prompt, "fusion", prompt_payload=prompt_payload)

        fusion_path = self.ctx.register_artifact("fusion_result",
                                                  "fusion_result.json")
        with open(fusion_path, "w", encoding="utf-8") as f:
            json.dump(fusion, f, ensure_ascii=False, indent=2)

        self._save_prompt_payload(
            "fusion",
            "基于差异分析输出可验证的融合建议",
            last_step_result={
                "status": "success",
                "artifacts": [fusion_path],
                "metrics": {"recommended_feature_count": len(fusion.get("recommended_features", []))},
                "key_findings": [fusion.get("summary", "")],
                "issues": [],
            },
            rag_query="模型融合策略 Stacking 加权平均 特征融合 信贷风控",
            rag_context=rag_ctx,
        )

        print(f"\n  [融合方案] 已生成: {fusion_path}")
        if "recommended_params" in fusion:
            print(f"  [推荐参数] {fusion['recommended_params']}")
        if "expected_performance" in fusion:
            print(f"  [预期性能] {fusion['expected_performance']}")

        self.fusion_result = fusion
        return fusion

    def _build_fusion_prompt(self) -> str:
        """构造融合 prompt"""
        d = self.diff_result
        attr = self.attribution_result or {}
        risk = self.risk_result or {}

        prompt = f"""
基于差异分析和风险检查结果，请给出融合方案。

## 差异摘要
特征: scenario={d['features']['scenario_count']}个, kaggle={d['features']['kaggle_count']}个
性能: scenario AUC={d['performance']['scenario_overall_auc']:.4f}, kaggle AUC={d['performance']['kaggle_overall_auc']:.4f}

## 风险项
{json.dumps(risk, indent=2, ensure_ascii=False)}

## 归因分析
{json.dumps(attr, indent=2, ensure_ascii=False)}

请输出 JSON 格式：
{{
    "recommended_features": ["特征名", ...],
    "recommended_params": {{
        "num_leaves": N,
        "max_depth": N,
        ...
    }},
    "recommended_ensemble": "集成方式说明",
    "expected_performance": {{
        "auc_oot": 0.xx,
        "ks_oot": 0.xx,
        "psi": 0.xx,
    }},
    "human_checkpoints": ["需要人工确认的点1", ...],
    "summary": "一句话结论"
}}
"""
        return prompt

    # ====================================================================
    # Step 5: 融合验证（训练评估）
    # ====================================================================

    def validate_fusion(self):
        """训练融合参数，验证效果"""
        logger.info("=" * 60)
        logger.info("【Step 5】融合方案验证")
        logger.info("=" * 60)

        if self.fusion_result is None:
            logger.warning("无融合方案，跳过验证")
            return {}

        fusion = self.fusion_result
        scenario_report = self.scenario_report or {}
        kaggle_report = self.kaggle_report or {}

        # 从 config 或报告中获取数据路径
        features = fusion.get("recommended_features", [])
        params = fusion.get("recommended_params", {})
        if not features:
            # 取交集特征
            scenario_feats = set(scenario_report.get("features_used", []))
            kaggle_feats = set(kaggle_report.get("features_used", []))
            features = sorted(scenario_feats & kaggle_feats)
            print(f"  [特征] 未指定推荐特征，使用交集: {len(features)} 个")

        # 如果当前有数据（通过 agent 获取），做验证训练
        has_data = hasattr(self, '_data_for_validation') and self._data_for_validation is not None

        result = {
            "validated": has_data,
            "features_used": features,
            "fusion_params": params,
            "note": "融合验证需要完整数据加载，使用 judge_config 中的 data_path 配置后启用",
        }

        if has_data:
            try:
                df = self._data_for_validation
                train_df = df[df["tag"].str.contains("train|test", na=False)] if "tag" in df.columns else df
                oot_df = df[df["tag"] == "oot"] if "tag" in df.columns else df

                if len(train_df) > 0 and len(oot_df) > 0:
                    model, train_ks, train_auc, oot_ks, oot_auc = run_lgb_train(
                        train_df, oot_df, features, "label",
                        {"params": params, "num_boost_round": 300, "early_stopping_rounds": 50},
                    )
                    result["train_auc"] = round(float(train_auc), 4)
                    result["oot_auc"] = round(float(oot_auc), 4)
                    result["train_ks"] = round(float(train_ks), 4)
                    result["oot_ks"] = round(float(oot_ks), 4)
                    result["gap"] = round(float(abs(train_auc - oot_auc)), 4)
                    print(f"\n  [验证结果]")
                    print(f"    Train AUC: {train_auc:.4f}, OOT AUC: {oot_auc:.4f}")
                    print(f"    Train KS: {train_ks:.4f}, OOT KS: {oot_ks:.4f}")
                    print(f"    Gap: {abs(train_auc - oot_auc):.4f}")
            except Exception as e:
                logger.warning(f"融合验证失败: {e}")
                result["error"] = str(e)

        self.validation_result = result
        self._save_prompt_payload(
            "validation",
            "验证融合方案是否成立并决定是否进入最终报告",
            last_step_result={
                "status": "success" if not result.get("error") else "warning",
                "artifacts": [],
                "metrics": result,
                "key_findings": [result.get("note", "")],
                "issues": [result.get("error")] if result.get("error") else [],
            },
        )
        return result

    # ====================================================================
    # Claude API 封装
    # ====================================================================

    def _call_claude(self, prompt: str, task: str, prompt_payload: Optional[dict] = None) -> dict:
        """调用 Claude API

        当前为模拟实现——生产环境替换为真实 API 调用。
        """
        try:
            import anthropic
            client = anthropic.Anthropic()
            system_prompt = "你是一位资深信贷风控建模专家。请严格按照 JSON 格式输出。"
            user_prompt = prompt
            if prompt_payload:
                system_prompt = prompt_payload.get("system_prompt") or system_prompt
                context_prompt = prompt_payload.get("context_prompt", "")
                user_prompt = f"[Context Prompt]\n{context_prompt}\n\n[Current Task Prompt]\n{prompt}"
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4096,
                temperature=0.3,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = response.content[0].text
            # 尝试从 response 中提取 JSON
            import re
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return {"raw_response": text}
        except ImportError:
            logger.warning("anthropic 库未安装，返回模拟结果")
            return self._mock_claude_response(task)
        except Exception as e:
            logger.warning(f"Claude API 调用失败 ({task}): {e}")
            return self._mock_claude_response(task)

    def _mock_claude_response(self, task: str) -> dict:
        """模拟 Claude 返回（API 不可用时降级）"""
        if task == "attribution":
            return {
                "items": [
                    {"category": "A", "dimension": "特征",
                     "description": "Kaggle Agent 使用了更多特征",
                     "reason": "竞赛策略鼓励暴力特征工程，增加特征数可提升 CV AUC",
                     "suggestion": "评估 kaggle 独有特征在 OOT 上的稳定性后再决定是否采纳"},
                    {"category": "C", "dimension": "参数",
                     "description": "两者的参数风格不同，是完全合理的差异",
                     "reason": "生产模型优先考虑稳定性，竞赛模型优先考虑 CV AUC",
                     "suggestion": "按场景选择对应参数模板"},
                ],
                "summary": "两份报告的差异主要是由目标不同导致的，核心方向都是合理的",
            }
        elif task == "fusion":
            return {
                "recommended_features": [],
                "recommended_params": {"learning_rate": 0.02, "metric": "auc"},
                "recommended_ensemble": "简单平均",
                "expected_performance": {"auc_oot": 0.0},
                "human_checkpoints": ["需确认特征融合列表"],
                "summary": "建议先评估 kaggle 独有特征的稳定性后确定融合方案",
            }
        return {}

    # ====================================================================
    # 报告生成
    # ====================================================================

    def generate_report(self) -> str:
        """生成裁判评审 HTML 报告"""
        logger.info("=" * 60)
        logger.info("【Step 6】生成评审报告")
        logger.info("=" * 60)

        from core.viz_judge import build_judge_html

        report_path = os.path.join(self.ctx.run_dir, "judge_report.html")
        build_judge_html(
            diff_result=self.diff_result or {},
            attribution_result=self.attribution_result or {},
            risk_result=self.risk_result or {},
            fusion_result=self.fusion_result or {},
            validation_result=self.validation_result or {},
            dev_report=self.scenario_report or {},
            kaggle_report=self.kaggle_report or {},
            save_path=report_path,
        )

        # 导出 JSON 报告
        json_report = {
            "summary": {
                "timestamp": datetime.datetime.now().isoformat(),
                "scenario_auc": (self.scenario_report or {}).get("overall_auc_oot", 0),
                "kaggle_auc": (self.kaggle_report or {}).get("overall_auc_oot", 0),
                "recommendation": (self.fusion_result or {}).get("summary", ""),
            },
            "feature_diff": {
                "kaggle_only_valuable": [],
                "production_only_valuable": [],
                "both_agree_top": (self.diff_result or {}).get("features", {}).get("both_used", []),
            },
            "performance_diff": {
                "cv_auc_gap": round(
                    abs((self.scenario_report or {}).get("overall_auc_oot", 0) -
                        (self.kaggle_report or {}).get("overall_auc_oot", 0)), 4),
            },
            "attribution": (self.attribution_result or {}).get("items", []),
            "fusion_plan": {
                "recommended_features": (self.fusion_result or {}).get("recommended_features", []),
                "recommended_params": (self.fusion_result or {}).get("recommended_params", {}),
            },
            "risk_flags": (self.risk_result or {}).get("risks", []),
            "human_checkpoints": (self.fusion_result or {}).get("human_checkpoints", []),
        }
        json_path = os.path.join(self.ctx.run_dir, "judge_report.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_report, f, ensure_ascii=False, indent=2)

        self._save_prompt_payload(
            "report",
            "汇总差异、归因、风险、融合建议和验证结果，生成最终评审报告",
            last_step_result={
                "status": "success",
                "artifacts": [report_path, json_path],
                "metrics": {
                    "scenario_auc": (self.scenario_report or {}).get("overall_auc_oot", 0),
                    "kaggle_auc": (self.kaggle_report or {}).get("overall_auc_oot", 0),
                    "validation_gap": (self.validation_result or {}).get("gap"),
                },
                "key_findings": [
                    (self.fusion_result or {}).get("summary", ""),
                    (self.validation_result or {}).get("note", ""),
                ],
                "issues": [],
            },
        )

        print(f"\n  [评审报告] HTML: {report_path}")
        print(f"  [评审报告] JSON: {json_path}")
        return report_path

    # ====================================================================
    # 全流程
    # ====================================================================

    def run_all(self):
        """融合评审全流程"""
        logger.info("===== JudgeAgent 全流程 =====")
        try:
            self._run_stage_with_gate("准备建模报告", self._load_or_run_reports)
            self._run_stage_with_gate(
                "差异识别",
                self.identify_diff,
                detail_path=self.ctx.get_artifact("diff_result"),
            )
            self._run_stage_with_gate(
                "差异归因分析",
                self.attribute_diff,
                detail_path=self.ctx.get_artifact("attribution_result"),
            )
            self._run_stage_with_gate("风险检查", self.check_risks)
            self._run_stage_with_gate("融合建议", self.generate_fusion_plan)
            self._run_stage_with_gate("融合方案验证", self.validate_fusion)
            self._run_stage_with_gate(
                "生成评审报告",
                self.generate_report,
                detail_path=os.path.join(self.ctx.run_dir, "judge_report.html"),
            )
            self.ctx.write_summary()

        except StepInterrupted:
            logger.warning("评审被用户中断")
            self.ctx.write_summary()
        except GuardrailBlock as e:
            logger.error(f"安全检查未通过:\n{e}")
            self.ctx.write_summary()
