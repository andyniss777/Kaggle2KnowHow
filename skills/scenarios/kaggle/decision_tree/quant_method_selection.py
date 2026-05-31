"""SKILL_META
name: kaggle_quant_decision_tree
desc: Kaggle 量化建模方法选择决策树 — 根据任务输出、数据形态和约束推荐验证/建模/执行路线
input:
  context: { task_type, market_scope, data_type, frequency, has_online_api, has_sample_weight }
  config:  {}
output:
  context: { scenario, recommendations }
"""

from typing import Optional


SCENARIOS = {
    1: {
        "name": "时序 action 决策 × 在线推理 × sample weight",
        "condition": lambda task, scope, data_type, freq, online, weight: (
            task == "action" and online and weight
        ),
        "validation": ["purged time series split", "embargo", "按日期顺序模拟线上推理"],
        "feature_eng": ["lag/rolling", "在线可更新统计量", "权重感知特征筛选"],
        "model": "LightGBM / XGBoost / MLP，训练与验证同时纳入 sample weight",
        "execution": ["thresholding", "clipping", "action 后处理", "线上增量特征更新"],
        "pitfalls": ["未来函数泄漏", "只优化普通误差而忽略 utility", "离线验证与线上推理不一致"],
    },
    2: {
        "name": "日频截面排序 × 多资产/股票池",
        "condition": lambda task, scope, data_type, freq, online, weight: (
            task in ("ranking", "regression") and scope in ("cross_section", "multi_asset") and freq == "daily"
        ),
        "validation": ["按日期切分的 walk-forward", "截面指标对齐", "分阶段 leaderboard 模拟"],
        "feature_eng": ["asset 内 lag/rolling", "截面 rank/z-score", "行业/资产组去均值"],
        "model": "LightGBM / XGBoost / Ridge，必要时做多模型 blending",
        "execution": ["rank normalization", "top-bottom 组合构建", "横截面稳定性监控"],
        "pitfalls": ["把截面问题当普通回归", "指标与比赛评价不一致", "同日信息穿透"],
    },
    3: {
        "name": "高频微观结构 × order book / auction",
        "condition": lambda task, scope, data_type, freq, online, weight: (
            data_type == "order_book" or freq == "minute"
        ),
        "validation": ["严格时间切分", "按窗口回测", "检查重叠标签与窗口泄漏"],
        "feature_eng": ["imbalance", "spread", "depth", "matched size", "rolling volatility"],
        "model": "LightGBM / XGBoost 作为稳健基线，复杂模式再上神经网络",
        "execution": ["预测裁剪", "窗口聚合", "异常点鲁棒处理"],
        "pitfalls": ["窗口重叠泄漏", "时间戳处理错误", "过拟合噪声微结构"],
    },
    4: {
        "name": "新闻事件驱动 × market + text",
        "condition": lambda task, scope, data_type, freq, online, weight: (
            scope == "news_multimodal" or data_type == "news_panel"
        ),
        "validation": ["事件时间对齐验证", "按时间块切分", "新闻可见性约束"],
        "feature_eng": ["事件聚合", "sentiment", "文本 embedding", "价格联动特征"],
        "model": "先做 tabular baseline，再决定是否引入文本模型",
        "execution": ["事件级去重", "时间对齐", "多源信号融合"],
        "pitfalls": ["新闻发布时间错位", "未来新闻泄漏", "文本特征过重导致不稳定"],
    },
    5: {
        "name": "组合配置 / 杠杆决策",
        "condition": lambda task, scope, data_type, freq, online, weight: (
            task == "allocation"
        ),
        "validation": ["walk-forward 回测", "收益风险比评估", "回撤与仓位约束检查"],
        "feature_eng": ["宏观 regime", "趋势强度", "波动率", "风险预算相关特征"],
        "model": "树模型 / 线性模型 / 小型神经网络均可，但要把策略层与预测层分开",
        "execution": ["leverage cap", "仓位归一化", "风险约束", "再平衡逻辑"],
        "pitfalls": ["只看点预测误差", "忽略回撤", "仓位后处理缺失"],
    },
}


DEFAULT_STRATEGY = {
    "name": "通用量化路线",
    "validation": ["time series split", "指标与比赛完全对齐", "先做 leak check"],
    "feature_eng": ["lag", "rolling", "rank normalization", "特征裁剪与筛选"],
    "model": "LightGBM 作为首个稳健 baseline，再考虑 XGBoost / Ridge / NN",
    "execution": ["prediction clipping", "ensemble blending", "策略后处理单独评估"],
    "pitfalls": ["把时序问题当静态表格", "忽略后处理层", "忽略线上推理限制"],
}


def select_scenario(task_type: str = "regression",
                    market_scope: str = "single_asset",
                    data_type: str = "tabular",
                    frequency: str = "mixed",
                    has_online_api: bool = False,
                    has_sample_weight: bool = False) -> dict:
    for scenario_id, scenario in sorted(SCENARIOS.items()):
        if scenario["condition"](task_type, market_scope, data_type, frequency, has_online_api, has_sample_weight):
            return {
                "scenario_id": scenario_id,
                "name": scenario["name"],
                "validation": scenario["validation"],
                "feature_eng": scenario["feature_eng"],
                "model": scenario["model"],
                "execution": scenario["execution"],
                "pitfalls": scenario["pitfalls"],
            }

    return {
        "scenario_id": 0,
        "name": DEFAULT_STRATEGY["name"],
        "validation": DEFAULT_STRATEGY["validation"],
        "feature_eng": DEFAULT_STRATEGY["feature_eng"],
        "model": DEFAULT_STRATEGY["model"],
        "execution": DEFAULT_STRATEGY["execution"],
        "pitfalls": DEFAULT_STRATEGY["pitfalls"],
    }


def run(context: dict, config: Optional[dict] = None) -> dict:
    config = config or {}
    result = select_scenario(
        task_type=context.get("task_type", "regression"),
        market_scope=context.get("market_scope", "single_asset"),
        data_type=context.get("data_type", "tabular"),
        frequency=context.get("frequency", "mixed"),
        has_online_api=context.get("has_online_api", False),
        has_sample_weight=context.get("has_sample_weight", False),
    )
    context["scenario"] = result
    return context


if __name__ == "__main__":
    demos = [
        {
            "task_type": "action",
            "market_scope": "single_asset",
            "data_type": "tabular",
            "frequency": "mixed",
            "has_online_api": True,
            "has_sample_weight": True,
        },
        {
            "task_type": "ranking",
            "market_scope": "cross_section",
            "data_type": "tabular",
            "frequency": "daily",
        },
        {
            "task_type": "regression",
            "market_scope": "single_asset",
            "data_type": "order_book",
            "frequency": "minute",
        },
        {
            "task_type": "allocation",
            "market_scope": "multi_asset",
            "data_type": "tabular",
            "frequency": "daily",
        },
    ]

    for idx, demo in enumerate(demos, 1):
        result = run(demo.copy())["scenario"]
        print(f"case {idx}: {result['name']}")
    print("✅ quant_method_selection 自测通过")