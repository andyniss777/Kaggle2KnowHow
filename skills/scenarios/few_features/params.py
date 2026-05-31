"""少特征场景 (≤5) — LGB 生产参数 & 特征数匹配规则

方法论文档: rag/scenarios/few_features/
"""

# ========== LGB 生产参数（行业沉淀）==========
# 适用于 2~5 个特征的场景
LGB_PRODUCTION_PARAMS = {
    'num_leaves': 7,
    'max_depth': 3,
    'learning_rate': 0.02,
    'min_data_in_leaf': 50,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'objective': 'binary',
    'metric': 'auc',
    'verbosity': -1,
    'seed': 42,
}

# ========== 特征数 & num_leaves 匹配规则 ==========
# 特征少 → num_leaves 小，防止过拟合
FEATURE_LEAVES_MAP = {
    2: 5,
    3: 7,
    4: 7,
    5: 7,
}


def get_lgb_params(n_features: int) -> dict:
    """根据特征数返回 LGB 参数"""
    params = LGB_PRODUCTION_PARAMS.copy()
    if n_features in FEATURE_LEAVES_MAP:
        params['num_leaves'] = FEATURE_LEAVES_MAP[n_features]
    return params
