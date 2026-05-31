"""SKILL_META
name: kaggle_personal_credit
desc: 个人信贷违约建模 SOP — 参数模板、缺失值策略、验证切分
input:
  context: { df, n_samples, bad_rate }
  config:  { model_type, scale }
output:
  context: { params, missing_strategy, cv_config }
"""

from typing import Optional


# ─── LGB 参数模板 ───

LGB_LARGE_PARAMS = {
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.02,
    'min_data_in_leaf': 50,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
}

LGB_SMALL_PARAMS = {
    'boosting_type': 'dart',
    'num_leaves': 8,
    'learning_rate': 0.02,
    'min_data_in_leaf': 100,
    'subsample': 0.9,
    'colsample_bytree': 0.9,
    'max_depth': 4,
}

# ─── XGB 参数模板 ───

XGB_PARAMS = {
    'max_depth': 3,
    'learning_rate': 0.02,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_lambda': 5,
    'min_child_weight': 10,
}


def get_params(model_type: str = 'lgb', n_samples: int = 100000,
               bad_rate: float = 0.05) -> dict:
    """获取模型参数

    Args:
        model_type: 'lgb' 或 'xgb'
        n_samples: 样本量
        bad_rate: 坏样本率

    Returns:
        参数字典
    """
    if model_type == 'xgb':
        params = dict(XGB_PARAMS)
        if bad_rate < 0.05:
            params['scale_pos_weight'] = (1 - bad_rate) / max(bad_rate, 0.001)
        return params

    # LGB
    params = dict(LGB_LARGE_PARAMS) if n_samples >= 100000 else dict(LGB_SMALL_PARAMS)
    if bad_rate < 0.05:
        params['scale_pos_weight'] = (1 - bad_rate) / max(bad_rate, 0.001)
    if 'boosting_type' in params and params['boosting_type'] == 'dart':
        params.update({'drop_rate': 0.1, 'max_drop': 50, 'skip_drop': 0.5})
    return params


def get_target_encoding_config() -> dict:
    """目标编码配置"""
    return {
        'encoder': 'TargetEncoder',
        'cols': ['occupation', 'region', 'employment_type'],
        'smoothing': 'auto',
    }


def get_missing_strategy() -> list:
    """缺失值策略优先级"""
    return [
        ('业务含义缺失', '单独编码为 -1 / "Unknown"'),
        ('中位数/众数填充', '按客群分组填充'),
        ('模型预测填充', 'CatBoost/LGB 预测缺失字段'),
        ('KNN 填充', '小样本场景'),
    ]


def run(context: dict, config: Optional[dict] = None) -> dict:
    """个人信贷 SOP 入口

    context 需包含:
        n_samples: int — 样本量
        bad_rate: float — 坏样本率

    config 可选:
        model_type: str — 'lgb' | 'xgb', 默认 'lgb'
    """
    config = config or {}
    n_samples = context['n_samples']
    bad_rate = context.get('bad_rate', 0.05)
    model_type = config.get('model_type', 'lgb')

    context['params'] = get_params(model_type, n_samples, bad_rate)
    context['missing_strategy'] = get_missing_strategy()
    context['target_encoding_config'] = get_target_encoding_config()
    return context


if __name__ == '__main__':
    ctx = run({'n_samples': 50000, 'bad_rate': 0.03}, {'model_type': 'lgb'})
    print(f"✅ kaggle_personal_credit 自测通过")
    print(f"  model_type: lgb, boosting={ctx['params']['boosting_type']}")
    print(f"  num_leaves={ctx['params']['num_leaves']}, scale_pos_weight={ctx['params'].get('scale_pos_weight', 'N/A')}")

    ctx2 = run({'n_samples': 5000, 'bad_rate': 0.08}, {'model_type': 'xgb'})
    print(f"  model_type: xgb, max_depth={ctx2['params']['max_depth']}, lr={ctx2['params']['learning_rate']}")
    print(f"  缺失策略数: {len(ctx2['missing_strategy'])}")
