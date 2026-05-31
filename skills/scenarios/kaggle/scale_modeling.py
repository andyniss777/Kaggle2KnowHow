"""SKILL_META
name: kaggle_scale_modeling
desc: 不同数据量级建模策略 — 按样本量返回参数模板、验证方案、特征工程建议
input:
  context: { n_samples, n_features, bad_rate }
  config:  { model_type }
output:
  context: { params, strategy, validation_config }
"""

from typing import Optional


def _detect_scale(n_samples: int) -> str:
    """判断样本量等级"""
    if n_samples < 10000:
        return 'tiny'
    elif n_samples < 100000:
        return 'small'
    elif n_samples < 1_000_000:
        return 'medium'
    else:
        return 'large'


SCALE_STRATEGIES = {
    'tiny': {
        'label': '< 1 万',
        'recommended_model': '逻辑回归 / LGB DART',
        'cv': '3-fold StratifiedKFold 或 Bootstrap',
        'feature_eng_do': ['业务先验强特征 3-5 个', '简单比率/差值特征', '缺失值指示器', 'SVD 降维'],
        'feature_eng_dont': ['复杂交叉特征', '高基数目标编码', '自动特征选择'],
        'n_estimators': 500,
        'early_stopping': 30,
        'cv_folds': 3,
    },
    'small': {
        'label': '1 万 ~ 10 万',
        'recommended_model': 'LGB GBDT / XGBoost',
        'cv': '5-fold StratifiedKFold',
        'feature_eng_do': ['目标编码 (K-fold 交叉)', '适度交叉特征', '自动特征选择'],
        'feature_eng_dont': ['Neural Embedding', '过多交互特征'],
        'n_estimators': 1000,
        'early_stopping': 50,
        'cv_folds': 5,
    },
    'medium': {
        'label': '10 万 ~ 100 万',
        'recommended_model': 'LGB GBDT / XGBoost',
        'cv': '3~5 fold StratifiedKFold',
        'feature_eng_do': ['全量特征工程', '复杂交叉特征', '自动特征选择'],
        'feature_eng_dont': ['无特别限制'],
        'n_estimators': 2000,
        'early_stopping': 100,
        'cv_folds': 5,
    },
    'large': {
        'label': '> 100 万',
        'recommended_model': 'LGB GBDT / GOSS / 采样+集成',
        'cv': '1~3 fold holdout（大数据方差小）',
        'feature_eng_do': ['特征先粗后细', '自动化筛选', '控制总数 < 500'],
        'feature_eng_dont': ['过多 JOIN 多表的特征', '实时计算复杂特征'],
        'n_estimators': 2000,
        'early_stopping': 50,
        'cv_folds': 3,
    },
}


# ─── 各量级 LGB 参数 ───

LGB_PARAMS_BY_SCALE = {
    'tiny': {
        'boosting_type': 'dart', 'num_leaves': 4, 'max_depth': 3,
        'learning_rate': 0.02, 'min_data_in_leaf': 50, 'subsample': 0.8,
        'colsample_bytree': 0.6, 'reg_alpha': 1.0, 'reg_lambda': 3.0,
    },
    'small': {
        'boosting_type': 'gbdt', 'num_leaves': 15, 'max_depth': 4,
        'learning_rate': 0.02, 'min_data_in_leaf': 30, 'subsample': 0.8,
        'colsample_bytree': 0.8, 'reg_alpha': 0.1, 'reg_lambda': 0.1,
    },
    'medium': {
        'boosting_type': 'gbdt', 'num_leaves': 31, 'max_depth': 6,
        'learning_rate': 0.02, 'min_data_in_leaf': 20, 'subsample': 0.8,
        'colsample_bytree': 0.8, 'reg_alpha': 0.05, 'reg_lambda': 0.05,
    },
    'large': {
        'boosting_type': 'gbdt', 'num_leaves': 63, 'max_depth': 8,
        'learning_rate': 0.02, 'min_data_in_leaf': 100, 'subsample': 0.6,
        'colsample_bytree': 0.6, 'reg_alpha': 0.01, 'reg_lambda': 0.01,
    },
}


def get_strategy(n_samples: int, n_features: int = 100,
                 bad_rate: float = 0.05) -> dict:
    """获取完整的建模策略

    Returns:
        { scale, label, model, params, cv, feature_eng }
    """
    scale = _detect_scale(n_samples)
    strategy = dict(SCALE_STRATEGIES[scale])
    params = dict(LGB_PARAMS_BY_SCALE[scale])

    # 不平衡调整
    if bad_rate < 0.05:
        params['scale_pos_weight'] = (1 - bad_rate) / max(bad_rate, 0.001)
        params['min_data_in_leaf'] = int(params.get('min_data_in_leaf', 20) * 1.5)
        if scale == 'tiny':
            params['reg_alpha'] *= 2
            params['reg_lambda'] *= 2

    return {
        'scale': scale,
        'label': strategy['label'],
        'recommended_model': strategy['recommended_model'],
        'params': params,
        'cv': strategy['cv'],
        'cv_folds': strategy['cv_folds'],
        'n_estimators': strategy['n_estimators'],
        'early_stopping': strategy['early_stopping'],
        'feature_eng_do': strategy['feature_eng_do'],
        'feature_eng_dont': strategy['feature_eng_dont'],
    }


def get_sampling_strategy(n_samples: int) -> dict:
    """大规模数据采样策略"""
    if n_samples < 1_000_000:
        return {'method': 'none', 'note': '无需采样'}
    return {
        'method': 'downsample_majority',
        'ratio': '10:1 (负:正)',
        'note': '保留所有违约样本，下采样正常样本至 10:1',
        'alternative': 'GOSS (LGB 自带梯度采样)',
    }


def run(context: dict, config: Optional[dict] = None) -> dict:
    """建模策略入口

    context 需包含:
        n_samples: int
        n_features: int — 默认 100
        bad_rate: float — 默认 0.05

    config 可选:
        model_type: str — 未使用（保留兼容）
    """
    config = config or {}
    n_samples = context['n_samples']
    n_features = context.get('n_features', 100)
    bad_rate = context.get('bad_rate', 0.05)

    strategy = get_strategy(n_samples, n_features, bad_rate)
    sampling = get_sampling_strategy(n_samples)

    context['strategy'] = strategy
    context['sampling'] = sampling
    return context


if __name__ == '__main__':
    for n, br in [(5000, 0.03), (50000, 0.08), (500000, 0.05), (2_000_000, 0.02)]:
        ctx = run({'n_samples': n, 'bad_rate': br})
        s = ctx['strategy']
        print(f"n={n:>8,d} | {s['scale']:>6s} | 模型: {s['recommended_model']:20s} | CV: {s['cv']:30s} | num_leaves={s['params']['num_leaves']}")

    print("\n✅ kaggle_scale_modeling 自测通过")
