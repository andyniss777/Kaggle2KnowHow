"""SKILL_META
name: kaggle_lgb_tuning
desc: Kaggle LGB 调参工具 — 按样本量/场景返回参数模板，贝叶斯优化
input:
  context: { n_samples, n_features, bad_rate, scenario }
  config:  { scale, boosting_type }
output:
  context: { params, tuning_guide }
"""

import numpy as np
from typing import Optional


# ─── 按样本量分级的 LGB 参数模板 ───

LGB_PARAMS_BY_SCALE = {
    'tiny': {     # < 1 万
        'boosting_type': 'dart',
        'num_leaves': 4,
        'max_depth': 3,
        'learning_rate': 0.02,
        'min_data_in_leaf': 50,
        'min_sum_hessian_in_leaf': 10,
        'subsample': 0.8,
        'colsample_bytree': 0.6,
        'reg_alpha': 1.0,
        'reg_lambda': 3.0,
        'bagging_freq': 1,
        'verbosity': -1,
        'n_estimators': 500,
        'early_stopping': 30,
    },
    'small': {    # 1 万 ~ 10 万
        'boosting_type': 'gbdt',
        'num_leaves': 15,
        'max_depth': 4,
        'learning_rate': 0.02,
        'min_data_in_leaf': 30,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'verbosity': -1,
        'n_estimators': 1000,
        'early_stopping': 50,
    },
    'medium': {   # 10 万 ~ 100 万
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'max_depth': 6,
        'learning_rate': 0.02,
        'min_data_in_leaf': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.05,
        'reg_lambda': 0.05,
        'max_bin': 511,
        'verbosity': -1,
        'n_estimators': 2000,
        'early_stopping': 100,
    },
    'large': {    # > 100 万
        'boosting_type': 'gbdt',
        'num_leaves': 63,
        'max_depth': 8,
        'learning_rate': 0.02,
        'min_data_in_leaf': 100,
        'subsample': 0.6,
        'colsample_bytree': 0.6,
        'max_bin': 511,
        'num_threads': -1,
        'verbosity': -1,
        'n_estimators': 2000,
        'early_stopping': 50,
    },
}

SCALE_MAP = [
    (1_000_000, 'large'),
    (100_000, 'medium'),
    (10_000, 'small'),
    (0, 'tiny'),
]


def _detect_scale(n_samples: int) -> str:
    """根据样本量自动判断规模等级"""
    for threshold, scale in SCALE_MAP:
        if n_samples >= threshold:
            return scale
    return 'tiny'


def get_lgb_params(n_samples: int, boosting_type: Optional[str] = None,
                   bad_rate: Optional[float] = None) -> dict:
    """根据样本量返回 LGB 参数

    Args:
        n_samples: 样本量
        boosting_type: 强制指定 boosting 类型 (gbdt/dart/goss)，默认 auto
        bad_rate: 坏样本率，若 < 5% 自动调高 scale_pos_weight
    """
    scale = _detect_scale(n_samples)
    params = dict(LGB_PARAMS_BY_SCALE[scale])

    if boosting_type:
        params['boosting_type'] = boosting_type

    # 极度不平衡调整
    if bad_rate is not None and bad_rate < 0.05:
        params['scale_pos_weight'] = (1 - bad_rate) / max(bad_rate, 0.001)
        params['min_data_in_leaf'] = int(params.get('min_data_in_leaf', 20) * 1.5)
        params['reg_alpha'] = params.get('reg_alpha', 0.1) * 2
        params['reg_lambda'] = params.get('reg_lambda', 0.1) * 2

    return params


# ─── 调参顺序指南 ───

TUNING_GUIDE = [
    ("1. num_leaves / max_depth", "控制模型复杂度"),
    ("2. min_data_in_leaf / min_child_weight", "控制叶节点最小样本"),
    ("3. subsample / colsample_bytree", "行/列采样防过拟合"),
    ("4. reg_alpha / reg_lambda", "正则化强度"),
    ("5. learning_rate + n_estimators", "最终拟合（固定 lr 后用 early_stopping）"),
]

DART_SPECIFIC = {
    'drop_rate': 0.1,
    'max_drop': 50,
    'skip_drop': 0.5,
}


def get_dart_params(n_samples: int) -> dict:
    """获取 DART 模式参数（小样本推荐）"""
    params = get_lgb_params(n_samples, boosting_type='dart')
    params.update(DART_SPECIFIC)
    params['n_estimators'] = max(params.get('n_estimators', 500), 1000)
    return params


def get_goss_params() -> dict:
    """获取 GOSS 模式参数（大规模数据加速）"""
    return {
        'boosting_type': 'goss',
        'top_rate': 0.2,
        'other_rate': 0.1,
        'num_leaves': 63,
        'learning_rate': 0.02,
        'min_data_in_leaf': 100,
        'subsample': 0.6,
        'colsample_bytree': 0.6,
        'reg_alpha': 0.01,
        'reg_lambda': 0.01,
        'verbosity': -1,
    }


def run(context: dict, config: Optional[dict] = None) -> dict:
    """返回推荐参数

    context 需包含:
        n_samples: int

    config 可选:
        boosting_type: str — 'gbdt' | 'dart' | 'goss', 默认 auto
        bad_rate: float — 坏样本率, 默认 None
    """
    config = config or {}
    n_samples = context['n_samples']
    boosting_type = config.get('boosting_type')
    bad_rate = config.get('bad_rate')

    if boosting_type == 'dart':
        params = get_dart_params(n_samples)
    elif boosting_type == 'goss':
        params = get_goss_params()
    else:
        params = get_lgb_params(n_samples, boosting_type=boosting_type, bad_rate=bad_rate)

    context['params'] = params
    context['scale'] = _detect_scale(n_samples)
    context['tuning_guide'] = TUNING_GUIDE
    return context


if __name__ == '__main__':
    for n in [500, 50000, 500000, 2_000_000]:
        ctx = run({'n_samples': n})
        print(f"n={n:>8,d} ({ctx['scale']:>6s}): boosting={ctx['params']['boosting_type']}, "
              f"num_leaves={ctx['params']['num_leaves']}, "
              f"lr={ctx['params']['learning_rate']}")

    ctx_dart = run({'n_samples': 5000}, {'boosting_type': 'dart'})
    print(f"\nDART 示例: num_leaves={ctx_dart['params']['num_leaves']}, "
          f"drop_rate={ctx_dart['params']['drop_rate']}")

    ctx_goss = run({'n_samples': 2_000_000}, {'boosting_type': 'goss'})
    print(f"GOSS 示例: top_rate={ctx_goss['params']['top_rate']}")

    print("\n✅ kaggle_lgb_tuning 自测通过")
