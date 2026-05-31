"""Scenario Router — 基于 scenario spec + RAG 的轻量路由器。

职责：
  1. 根据结构化上下文对 scenario spec 做硬筛选
  2. 用 RAG 正文检索对候选场景做精排和解释
  3. 返回推荐场景及其 workflow 骨架
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from core.rag import KnowledgeBase


@dataclass
class ScenarioCandidate:
    scenario_id: str
    score: float
    hard_match: bool
    source: str
    reasons: List[str]
    workflow_steps: List[Dict[str, Any]]


class ScenarioRouter:
    """基于 rag/scenarios frontmatter 的场景路由器。"""

    def __init__(self, kb: KnowledgeBase | None = None):
        self.kb = kb or KnowledgeBase()

    def route(self, context: Dict[str, Any], top_k: int = 3) -> Dict[str, Any]:
        """根据结构化上下文推荐场景。

        Args:
            context: 结构化上下文，例如：
                {
                    "feature_count": 260,
                    "sample_count": 300000,
                    "segment_count": 7,
                    "columns": ["label", "user_type", "mon", ...],
                }
            top_k: 返回候选数

        Returns:
            {
                "recommended_scenario": str | None,
                "candidates": [...],
                "query": str,
            }
        """
        specs = self.kb.get_scenario_specs()
        query = self._build_query(context)

        candidates = []
        for scenario_id, spec in specs.items():
            hard_match, reasons, hard_score = self._match_entry_conditions(spec, context)
            if not hard_match:
                continue

            retrieval_bonus = self._score_with_rag(spec, query)
            hint_bonus = self._score_with_hints(spec, query)
            total_score = hard_score + retrieval_bonus + hint_bonus
            candidates.append(
                ScenarioCandidate(
                    scenario_id=scenario_id,
                    score=round(total_score, 4),
                    hard_match=hard_match,
                    source=spec.get("source", ""),
                    reasons=reasons,
                    workflow_steps=spec.get("workflow", {}).get("steps", []),
                )
            )

        candidates.sort(key=lambda item: item.score, reverse=True)
        candidate_dicts = [self._to_dict(item) for item in candidates[:top_k]]
        return {
            "recommended_scenario": candidate_dicts[0]["scenario_id"] if candidate_dicts else None,
            "candidates": candidate_dicts,
            "query": query,
        }

    def _build_query(self, context: Dict[str, Any]) -> str:
        columns = context.get("columns", [])
        col_text = ", ".join(columns[:20])
        return (
            f"特征数={context.get('feature_count', 'unknown')}，"
            f"样本量={context.get('sample_count', 'unknown')}，"
            f"客群数={context.get('segment_count', 'unknown')}，"
            f"字段={col_text}，"
            f"任务={context.get('task', '建模场景识别与流程推荐')}"
        )

    def _match_entry_conditions(self, spec: Dict[str, Any], context: Dict[str, Any]) -> tuple[bool, List[str], float]:
        entry = spec.get("entry_conditions", {})
        columns = set(context.get("columns", []))
        reasons = []
        score = 0.0

        feature_count = context.get("feature_count")
        sample_count = context.get("sample_count")
        segment_count = context.get("segment_count")

        if entry.get("min_features") is not None:
            if feature_count is None or feature_count < entry["min_features"]:
                return False, [f"feature_count < {entry['min_features']}"] , 0.0
            reasons.append(f"feature_count >= {entry['min_features']}")
            score += 1.0

        if entry.get("max_features") is not None:
            if feature_count is None or feature_count > entry["max_features"]:
                return False, [f"feature_count > {entry['max_features']}"] , 0.0
            reasons.append(f"feature_count <= {entry['max_features']}")
            score += 1.0

        if entry.get("min_samples") is not None:
            if sample_count is None or sample_count < entry["min_samples"]:
                return False, [f"sample_count < {entry['min_samples']}"] , 0.0
            reasons.append(f"sample_count >= {entry['min_samples']}")
            score += 1.0

        if entry.get("min_segments") is not None:
            if segment_count is None or segment_count < entry["min_segments"]:
                return False, [f"segment_count < {entry['min_segments']}"] , 0.0
            reasons.append(f"segment_count >= {entry['min_segments']}")
            score += 1.0

        required_columns = spec.get("required_columns", [])
        missing_columns = [column for column in required_columns if column not in columns]
        if missing_columns:
            return False, [f"missing columns: {', '.join(missing_columns)}"], 0.0
        if required_columns:
            reasons.append(f"required_columns ok: {', '.join(required_columns)}")
            score += 1.0

        return True, reasons, score

    def _score_with_rag(self, spec: Dict[str, Any], query: str) -> float:
        source = spec.get("source", "")
        results = self.kb.query(query, n_results=3, category="scenario")
        bonus = 0.0
        for result in results:
            if result.get("source") == source:
                bonus += max(0.0, 1.0 - result.get("distance", 1.0))
        return bonus

    def _score_with_hints(self, spec: Dict[str, Any], query: str) -> float:
        hints = spec.get("routing_hints", {})
        keywords = hints.get("keywords", [])
        priority = float(hints.get("priority", 0)) / 100.0
        q = query.lower()
        keyword_hits = sum(1 for kw in keywords if str(kw).lower() in q)
        return priority + keyword_hits * 0.2

    @staticmethod
    def _to_dict(candidate: ScenarioCandidate) -> Dict[str, Any]:
        return {
            "scenario_id": candidate.scenario_id,
            "score": candidate.score,
            "hard_match": candidate.hard_match,
            "source": candidate.source,
            "reasons": candidate.reasons,
            "workflow_steps": candidate.workflow_steps,
        }