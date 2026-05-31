"""Agent 场景注册表。

为 KaggleAgent 与 ScenarioAgent 提供统一的场景定义、RAG 查询词、技能映射与默认 workflow。
"""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional


SCENARIO_REGISTRY = {
    "personal_credit_default": {
        "title": "个人信贷违约建模",
        "agent": "scenario",
        "category": "scenario",
        "keywords": ["个人信贷", "现金贷", "消费贷", "违约", "贷前", "授信"],
        "scenario_id": "few_features",
        "skills": [
            "skills.scenarios.kaggle.personal_credit",
            "skills.scenarios.kaggle.cv",
            "skills.scenarios.kaggle.pitfalls",
        ],
        "rag_queries": [
            "个人信贷 违约建模 特征工程 时间切分 AUC KS",
            "贷前评分卡 风控 建模 样本切分 规则",
        ],
        "workflow": ["route", "eda", "feature_eng", "cv", "train", "report"],
        "recommended_metrics": ["auc", "ks"],
        "deliverables": ["baseline_config", "run_summary", "report_json"],
    },
    "enterprise_credit_default": {
        "title": "企业信贷风险建模",
        "agent": "scenario",
        "category": "scenario",
        "keywords": ["企业信贷", "对公", "企业违约", "财务报表", "税票", "流水"],
        "scenario_id": "many_features",
        "skills": [
            "skills.scenarios.kaggle.enterprise_credit",
            "skills.scenarios.kaggle.prod_modeling",
            "skills.scenarios.kaggle.cv",
        ],
        "rag_queries": [
            "企业信贷 财务比率 多表聚合 趋势特征 风险建模",
            "对公风控 缺失处理 多表 join 时间对齐",
        ],
        "workflow": ["route", "join_check", "feature_eng", "cv", "train", "monitoring"],
        "recommended_metrics": ["auc", "ks", "psi"],
        "deliverables": ["baseline_config", "monitoring_plan", "report_json"],
    },
    "market_timing": {
        "title": "市场择时 / 资产配置",
        "agent": "scenario",
        "category": "scenario",
        "keywords": ["择时", "资产配置", "仓位", "组合", "宏观", "回撤"],
        "scenario_id": "market_timing",
        "skills": [
            "skills.scenarios.kaggle.decision_tree.quant_method_selection",
        ],
        "rag_queries": [
            "市场择时 资产配置 walk forward 回测 风险约束",
            "量化 组合 杠杆 回撤 Sharpe",
        ],
        "workflow": ["route", "backtest_design", "feature_eng", "modeling", "execution", "report"],
        "recommended_metrics": ["sharpe", "max_drawdown"],
        "deliverables": ["playbook", "baseline_config", "report_json"],
    },
    "crypto_alpha": {
        "title": "Crypto 多资产 Alpha",
        "agent": "scenario",
        "category": "scenario",
        "keywords": ["crypto", "数字货币", "多资产", "asset_id", "alpha", "pearson"],
        "scenario_id": "crypto_alpha",
        "skills": [
            "skills.scenarios.kaggle.decision_tree.quant_method_selection",
        ],
        "rag_queries": [
            "crypto forecasting 多资产 weighted pearson lag target",
            "量化 多资产 截面 标准化 G-Research",
        ],
        "workflow": ["route", "feature_eng", "cv", "ensemble", "execution", "report"],
        "recommended_metrics": ["pearson", "sharpe"],
        "deliverables": ["playbook", "baseline_config", "report_json"],
    },
    "auction_microstructure": {
        "title": "竞价 / 微观结构建模",
        "agent": "scenario",
        "category": "scenario",
        "keywords": ["竞价", "order book", "盘口", "microstructure", "auction", "imbalance"],
        "scenario_id": "auction_microstructure",
        "skills": [
            "skills.scenarios.kaggle.decision_tree.quant_method_selection",
        ],
        "rag_queries": [
            "optiver auction microstructure imbalance spread depth",
            "高频 order book 时间切分 泄漏",
        ],
        "workflow": ["route", "leakage_check", "feature_eng", "cv", "modeling", "report"],
        "recommended_metrics": ["rmse", "r2"],
        "deliverables": ["playbook", "baseline_config", "report_json"],
    },
}


KAGGLE_CASE_REGISTRY = {
    "credit_risk": {
        "title": "信贷风控 Kaggle 案例学习",
        "keywords": ["信用", "违约", "风控", "贷款", "评分卡"],
        "category": "kaggle",
        "rag_queries": [
            "credit risk kaggle feature engineering cv strategy model selection",
            "信贷风控 kaggle 调参 特征工程 验证",
        ],
        "baseline": {
            "task_type": "binary",
            "validation": "stratified_cv_or_time_split",
            "models": ["LightGBM", "XGBoost"],
            "focus": ["feature engineering", "cv strategy", "ensemble"],
        },
    },
    "quant_finance": {
        "title": "量化金融 Kaggle 案例学习",
        "keywords": ["量化", "kaggle", "alpha", "市场", "股票", "crypto", "optiver"],
        "category": "kaggle",
        "rag_queries": [
            "quant finance kaggle action ranking allocation volatility notebook",
            "量化 kaggle notebook 特征 engineering backtest execution",
        ],
        "baseline": {
            "task_type": "regression_or_ranking",
            "validation": "time_series_split",
            "models": ["LightGBM", "XGBoost", "Ridge"],
            "focus": ["lag features", "backtest", "post processing"],
        },
    },
    "generic_tabular": {
        "title": "通用 Tabular Kaggle 案例学习",
        "keywords": ["tabular", "分类", "回归", "kaggle", "baseline"],
        "category": "kaggle",
        "rag_queries": [
            "kaggle baseline feature engineering cv model selection",
        ],
        "baseline": {
            "task_type": "binary_or_regression",
            "validation": "cv",
            "models": ["LightGBM"],
            "focus": ["data cleaning", "feature selection", "cv"],
        },
    },
}


def list_registry(kind: str = "scenario") -> List[str]:
    table = SCENARIO_REGISTRY if kind == "scenario" else KAGGLE_CASE_REGISTRY
    return sorted(table.keys())


def get_registry_entry(name: str, kind: str = "scenario") -> Optional[Dict]:
    table = SCENARIO_REGISTRY if kind == "scenario" else KAGGLE_CASE_REGISTRY
    item = table.get(name)
    return deepcopy(item) if item else None


def infer_registry_entry(task_text: str, kind: str = "scenario") -> tuple[Optional[str], Optional[Dict]]:
    if not task_text:
        return None, None
    text = task_text.lower()
    table = SCENARIO_REGISTRY if kind == "scenario" else KAGGLE_CASE_REGISTRY

    best_name = None
    best_item = None
    best_score = 0
    for name, item in table.items():
        score = 0
        for keyword in item.get("keywords", []):
            if keyword.lower() in text:
                score += 1
        if score > best_score:
            best_name = name
            best_item = item
            best_score = score

    if best_score == 0:
        fallback = "generic_tabular" if kind == "kaggle" else None
        if fallback:
            return fallback, deepcopy(table[fallback])
        return None, None
    return best_name, deepcopy(best_item)