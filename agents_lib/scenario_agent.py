"""ScenarioModelingAgent — 垂直领域 know-how agent。"""

import os
import json
from typing import Optional

from core.config import resolve_data_path
from core.logger import logger
from .modeling_agent import ModelingAgent
from .scenario_registry import infer_registry_entry, get_registry_entry


class ScenarioModelingAgent(ModelingAgent):
    """垂直领域建模 agent。

    先做场景识别与 know-how 装配，再根据是否配置训练数据决定只输出方案包还是继续执行建模。
    """

    def __init__(self, config: dict, auto_yes: bool = False):
        super().__init__(config, auto_yes=auto_yes, profile='default')
        self.task_description = config.get("task", "")
        self.scenario_profile = None
        self.knowhow_package = None

    def detect_scenario(self) -> dict:
        explicit = self.config.get("scenario", {}).get("scenario_name")
        if explicit:
            item = get_registry_entry(explicit, kind="scenario")
            if item:
                self.scenario_profile = {"name": explicit, **item}
                return self.scenario_profile

        name, item = infer_registry_entry(self.task_description, kind="scenario")
        if item:
            self.scenario_profile = {"name": name, **item}
        else:
            self.scenario_profile = {
                "name": None,
                "title": "通用场景建模",
                "category": "scenario",
                "skills": [],
                "rag_queries": [self.task_description or "业务场景建模"],
                "workflow": ["route", "feature_eng", "cv", "train", "report"],
                "recommended_metrics": ["auc", "ks"],
                "deliverables": ["baseline_config", "report_json"],
            }
        return self.scenario_profile

    def build_knowhow_package(self) -> dict:
        profile = self.scenario_profile or self.detect_scenario()
        self._ensure_rag()
        rag_contexts = []
        for query in profile.get("rag_queries", [])[:3]:
            context = self._retrieve_knowledge(query, n_results=3, max_chars=1000)
            if context:
                rag_contexts.append({"query": query, "context": context})

        package = {
            "task_description": self.task_description,
            "scenario_name": profile.get("name"),
            "title": profile.get("title"),
            "skills": profile.get("skills", []),
            "workflow": profile.get("workflow", []),
            "recommended_metrics": profile.get("recommended_metrics", []),
            "deliverables": profile.get("deliverables", []),
            "knowledge_contexts": rag_contexts,
            "baseline_config": {
                "profile": self.profile,
                "preferred_validation": "time_split" if any("时间" in q or "择时" in q for q in profile.get("rag_queries", [])) else "cv",
                "guardrails": self.get_guardrails(),
            },
        }
        self.knowhow_package = package
        artifact_path = self.ctx.register_artifact("scenario_package", "scenario_package.json")
        with open(artifact_path, "w", encoding="utf-8") as file:
            json.dump(package, file, ensure_ascii=False, indent=2)
        logger.info(f"[ScenarioAgent] know-how package 已生成: {artifact_path}")
        self.ctx.set_meta("scenario_package", package)
        return package

    def recommend(self) -> dict:
        package = self.build_knowhow_package()
        self.ctx.write_summary()
        return package

    def run_task(self):
        self.recommend()
        train_path = resolve_data_path(self.config, "train_path")
        if train_path and os.path.exists(train_path):
            logger.info("[ScenarioAgent] 检测到训练数据，继续执行默认建模流程")
            return self.run_all()
        logger.info("[ScenarioAgent] 未检测到可用训练数据，仅输出垂直 know-how package")
        self.ctx.write_summary()
        return self.knowhow_package

    def run_all(self):
        if self.knowhow_package is None:
            self.recommend()
        return super().run_all()