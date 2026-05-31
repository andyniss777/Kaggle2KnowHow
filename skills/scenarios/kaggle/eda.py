"""SKILL_META
name: kaggle_eda
desc: Kaggle 信贷风控 EDA 与数据处理 — 数据概览、缺失分析、内存优化、目标编码
input:
  context: { df }
  config:  { target_col, id_col, time_col, cat_cols, num_cols }
output:
  context: { df (optimized), meta, report }
"""

import pandas as pd
import numpy as np
from typing import Optional, List


def build_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """生成特征元数据表：dtype, missing_rate, nunique"""
    return pd.DataFrame({
        'feature': df.columns,
        'dtype': df.dtypes.astype(str),
        'missing_rate': df.isnull().mean(),
        'nunique': df.nunique(),
    }).reset_index(drop=True)


def reduce_memory(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """数据类型降级 — int64→int8, float64→float32, object→category"""
    start_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == 'object':
            df[col] = df[col].astype('category')
            continue
        if col_type not in ['int64', 'int32', 'int16', 'int8',
                            'float64', 'float32', 'float16']:
            continue
        c_min, c_max = df[col].min(), df[col].max()
        if 'int' in str(col_type):
            for t in [np.int8, np.int16, np.int32]:
                if c_min > np.iinfo(t).min and c_max < np.iinfo(t).max:
                    df[col] = df[col].astype(t)
                    break
        else:
            if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                df[col] = df[col].astype(np.float32)
    end_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    if verbose:
        print(f"Memory: {start_mem:.2f} MB → {end_mem:.2f} MB ({100 * (start_mem - end_mem) / start_mem:.0f}% saved)")
    return df


def missing_analysis(df: pd.DataFrame, high_missing_threshold: float = 0.7
                     ) -> dict:
    """缺失值分析

    Returns:
        { missing_rate (Series), high_missing_cols (list), missing_count (Series) }
    """
    missing_rate = df.isnull().mean()
    high_missing_cols = missing_rate[missing_rate > high_missing_threshold].index.tolist()
    missing_count = df.isnull().sum(axis=1)
    return {
        'missing_rate': missing_rate,
        'high_missing_cols': high_missing_cols,
        'missing_count': missing_count,
    }


def target_encoding_cv(train_df: pd.DataFrame, test_df: pd.DataFrame,
                       cat_col: str, target_col: str,
                       alpha: int = 10, noise_level: float = 0.01,
                       n_splits: int = 5, random_state: int = 42) -> tuple:
    """CV 内目标编码（贝叶斯平滑 + 噪声）

    Returns:
        (train_encoded, test_encoded)
    """
    from sklearn.model_selection import StratifiedKFold

    global_mean = train_df[target_col].mean()
    train_encoded = np.full(len(train_df), np.nan)
    test_encoded = np.zeros(len(test_df))

    # 测试集使用全局编码（无泄露）
    temp = train_df.groupby(cat_col)[target_col].agg(['count', 'mean']).reset_index()
    temp['smoothing'] = 1 / (1 + np.exp(-(temp['count'] - alpha) / alpha))
    temp['encoded_global'] = (temp['mean'] * temp['smoothing']
                              + global_mean * (1 - temp['smoothing']))
    test_encoded = test_df[cat_col].map(
        temp.set_index(cat_col)['encoded_global']
    ).fillna(global_mean).values

    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr_idx, val_idx in kf.split(train_df, train_df[target_col]):
        tr, val = train_df.iloc[tr_idx], train_df.iloc[val_idx]
        temp = tr.groupby(cat_col)[target_col].agg(['count', 'mean']).reset_index()
        temp['smoothing'] = 1 / (1 + np.exp(-(temp['count'] - alpha) / alpha))
        temp['encoded_fold'] = (temp['mean'] * temp['smoothing']
                                + global_mean * (1 - temp['smoothing']))
        mapped = val[cat_col].map(temp.set_index(cat_col)['encoded_fold']).values
        if noise_level > 0:
            mapped += np.random.randn(len(mapped)) * np.nanstd(mapped) * noise_level
        train_encoded[val_idx] = mapped

    train_encoded = np.where(np.isnan(train_encoded), global_mean, train_encoded)
    return train_encoded, test_encoded


def aggregate_temporal(df: pd.DataFrame, id_col: str, time_col: str,
                       num_cols: list, cat_cols: list = None) -> pd.DataFrame:
    """时序聚合：按客户 ID 分组，对数值列聚合 first/mean/std/min/max/last

    Returns:
        DataFrame (每客户一行)
    """
    df = df.sort_values([id_col, time_col]).reset_index(drop=True)
    agg_dict = {c: ['first', 'mean', 'std', 'min', 'max', 'last'] for c in num_cols}
    if cat_cols:
        agg_dict.update({c: ['count', 'first', 'last', 'nunique'] for c in cat_cols})

    agg_df = df.groupby(id_col).agg(agg_dict)
    agg_df.columns = ['_'.join(x) for x in agg_df.columns]
    agg_df = agg_df.reset_index()

    # 首尾差/比
    for c in num_cols:
        lc, fc = f'{c}_last', f'{c}_first'
        if lc in agg_df.columns and fc in agg_df.columns:
            agg_df[f'{c}_lag_sub'] = agg_df[lc] - agg_df[fc]
            agg_df[f'{c}_lag_div'] = agg_df[lc] / (agg_df[fc] + 1e-6)
            agg_df[f'{c}_lag_mean_sub'] = agg_df[lc] - agg_df[f'{c}_mean']

    return agg_df


def run(context: dict, config: Optional[dict] = None) -> dict:
    """EDA 全流程入口

    context 需包含:
        df: pd.DataFrame

    config 可选:
        target_col: str — 目标列名
        id_col: str — 客户 ID 列, 默认 customer_ID
        time_col: str — 时间列, 默认 S_2
        num_cols: list — 数值特征列
        cat_cols: list — 类别特征列
        do_memory_optimize: bool — 是否做内存优化, 默认 True
        do_metadata: bool — 是否生成元数据, 默认 True
    """
    config = config or {}
    df = context['df']
    result = {}

    if config.get('do_metadata', True):
        result['meta'] = build_metadata(df)

    if config.get('do_memory_optimize', True):
        df = reduce_memory(df)

    result['missing'] = missing_analysis(df)
    context['df'] = df
    context['eda'] = result
    return context


if __name__ == '__main__':
    np.random.seed(42)
    n = 10000
    demo = pd.DataFrame({
        'customer_ID': np.random.choice(range(2000), n),
        'S_2': np.random.choice(range(10), n),
        'feat_num': np.random.randn(n),
        'feat_cat': np.random.choice(['a', 'b', 'c', 'd', None], n),
        'target': (np.random.rand(n) < 0.1).astype(int),
    })

    ctx = run({'df': demo}, config={'target_col': 'target'})

    print("✅ kaggle_eda 自测通过")
    print(f"  meta: {len(ctx['eda']['meta'])} 个特征")
    print(f"  missing cols > 70%: {len(ctx['eda']['missing']['high_missing_cols'])}")
    print(f"  memory optimized: {ctx['df'].memory_usage(deep=True).sum() / 1024**2:.2f} MB")
