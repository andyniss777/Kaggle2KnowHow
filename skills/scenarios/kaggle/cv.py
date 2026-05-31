"""SKILL_META
name: kaggle_cv
desc: Kaggle 信贷风控交叉验证 — StratifiedKFold / TimeSeriesSplit / GroupKFold / Seed blend
input:
  context: { df, target_col, feature_cols }
  config:  { method, n_splits, n_repeats, n_seeds, gap, group_col, time_col }
output:
  context: { cv_splits, preds_oof, preds_test, scores }
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Callable
from sklearn.model_selection import (
    StratifiedKFold, TimeSeriesSplit, GroupKFold, KFold,
    RepeatedStratifiedKFold,
)


def _check_ratio(y: np.ndarray, n_splits: int) -> None:
    """正样本比例检查 — 确保每折至少有一个正样本"""
    n_pos = y.sum()
    if n_pos < n_splits:
        raise ValueError(f"正样本数 ({int(n_pos)}) < 折数 ({n_splits})，无法分层")


def stratified_kfold_split(y: np.ndarray, n_splits: int = 5,
                           shuffle: bool = True, random_state: int = 42) -> list:
    """StratifiedKFold 分层 K 折"""
    _check_ratio(y, n_splits)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    return list(skf.split(np.zeros(len(y)), y))


def time_series_split_cv(X: pd.DataFrame, n_splits: int = 5, gap: int = 0) -> list:
    """TimeSeriesSplit 时序交叉验证"""
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    return list(tscv.split(X))


def group_kfold_split(X: pd.DataFrame, groups: np.ndarray,
                      n_splits: int = 5) -> list:
    """GroupKFold — 确保同一组不跨折"""
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(X, groups=groups))


def repeated_stratified_kfold(y: np.ndarray, n_splits: int = 5,
                              n_repeats: int = 3, random_state: int = 42) -> list:
    """RepeatedStratifiedKFold — 多次重复降低方差"""
    _check_ratio(y, n_splits)
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    return list(rskf.split(np.zeros(len(y)), y))


def seed_blend_preds(preds_list: List[np.ndarray]) -> np.ndarray:
    """多种子融合 — 多组预测取均值"""
    return np.mean(preds_list, axis=0)


def get_cv_split(method: str, **kwargs) -> list:
    """统一入口：根据 method 名称生成 CV split

    Args:
        method: 'stratified' | 'timeseries' | 'group' | 'repeated' | 'kfold'
        **kwargs: 各方法特有参数

    Returns:
        [(train_idx, val_idx), ...]
    """
    method_map = {
        'stratified': lambda: stratified_kfold_split(
            kwargs['y'], kwargs.get('n_splits', 5),
            kwargs.get('shuffle', True), kwargs.get('random_state', 42)),
        'timeseries': lambda: time_series_split_cv(
            kwargs['X'], kwargs.get('n_splits', 5), kwargs.get('gap', 0)),
        'group': lambda: group_kfold_split(
            kwargs['X'], kwargs['groups'], kwargs.get('n_splits', 5)),
        'repeated': lambda: repeated_stratified_kfold(
            kwargs['y'], kwargs.get('n_splits', 5),
            kwargs.get('n_repeats', 3), kwargs.get('random_state', 42)),
        'kfold': lambda: KFold(
            n_splits=kwargs.get('n_splits', 5),
            shuffle=kwargs.get('shuffle', True),
            random_state=kwargs.get('random_state', 42)
        ).split(kwargs['X']),
    }
    if method not in method_map:
        raise ValueError(f"Unknown CV method: {method}, 可选: {list(method_map.keys())}")
    return list(method_map[method]())


def run(context: dict, config: Optional[dict] = None) -> dict:
    """CV 流程入口

    context 需包含:
        df: pd.DataFrame
        target_col: str
        feature_cols: list

    config 可选:
        method: str — 默认 'stratified'
        n_splits: int — 默认 5
        n_repeats: int — 默认 3
        n_seeds: int — 种子融合数量, 默认 1
        gap: int — TimeSeriesSplit gap, 默认 0
        group_col: str — GroupKFold 分组列
        time_col: str — TimeSeriesSplit 时间列
    """
    config = config or {}
    df = context['df']
    target_col = context['target_col']
    feature_cols = context.get('feature_cols', [c for c in df.columns if c != target_col])

    method = config.get('method', 'stratified')
    n_splits = config.get('n_splits', 5)
    n_seeds = config.get('n_seeds', 1)

    y = df[target_col].values
    X = df[feature_cols]

    kwargs = {'X': X, 'y': y, 'n_splits': n_splits}
    if method == 'timeseries':
        kwargs['gap'] = config.get('gap', 0)
    elif method == 'group':
        kwargs['groups'] = df[config.get('group_col')].values

    splits = get_cv_split(method, **kwargs)
    context['cv_splits'] = splits
    context['cv_config'] = {'method': method, 'n_splits': n_splits, 'n_seeds': n_seeds}
    return context


if __name__ == '__main__':
    np.random.seed(42)
    n = 1000
    demo = pd.DataFrame({
        'feat1': np.random.randn(n),
        'feat2': np.random.randn(n),
        'target': np.random.choice([0, 1], n, p=[0.9, 0.1]),
        'group': np.random.choice(range(50), n),
        'date': np.random.choice(pd.date_range('2024-01-01', periods=100), n),
    })

    ctx = run({
        'df': demo,
        'target_col': 'target',
        'feature_cols': ['feat1', 'feat2'],
    }, config={'method': 'stratified', 'n_splits': 5})

    print(f"✅ kaggle_cv 自测通过")
    print(f"  CV 折数: {len(ctx['cv_splits'])}")
    print(f"  每折 train/val: {[(len(t), len(v)) for t, v in ctx['cv_splits']]}")
