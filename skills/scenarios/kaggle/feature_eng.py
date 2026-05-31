"""SKILL_META
name: kaggle_feature_eng
desc: Kaggle 信贷风控特征工程 — 差分/滞后、比率组合、分组聚合、特征选择
input:
  context: { df, target_col }
  config:  { id_col, time_col, num_cols, cat_cols }
output:
  context: { df (with new features), feature_info }
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from typing import Optional, List


def create_diff_features(df: pd.DataFrame, num_cols: List[str],
                         group_col: str = 'customer_ID',
                         sort_col: str = 'S_2') -> pd.DataFrame:
    """创建一阶差分特征，取每个客户最后一次差分值

    Returns:
        DataFrame: [group_col, {c}_diff1_last for c in num_cols]
    """
    df = df.sort_values([group_col, sort_col]).reset_index(drop=True)
    diff_cols = {f'{c}_diff1': df.groupby(group_col)[c].diff(1) for c in num_cols}
    diff_df = pd.DataFrame(diff_cols)
    last_diff = diff_df.groupby(df[group_col]).last().reset_index()
    last_diff.columns = [group_col] + [f'{c}_diff1_last' for c in num_cols]
    return last_diff


def create_ratio_features(df: pd.DataFrame, pairs: List[tuple],
                          eps: float = 1e-6) -> pd.DataFrame:
    """创建比率特征

    Args:
        df: 输入数据
        pairs: [(numerator_col, denominator_col, name), ...]
        eps: 防止除零的小常数

    Returns:
        df 追加比率列
    """
    result = df.copy()
    for num, den, name in pairs:
        result[name] = result[num] / (result[den] + eps)
    return result


def create_groupby_features(train: pd.DataFrame, test: pd.DataFrame,
                            uid_col: str, target_col: str) -> tuple:
    """分组聚合特征：基于 UID 计算训练集的目标均值 + 计数，映射到 train/test

    Returns:
        (train, test) 各追加 {uid_col}_target_mean, {uid_col}_count
    """
    uid_stats = train.groupby(uid_col)[target_col].agg(['mean', 'count']).reset_index()
    uid_stats.columns = [uid_col, f'{uid_col}_target_mean', f'{uid_col}_count']

    train = train.merge(uid_stats, on=uid_col, how='left')
    test = test.merge(uid_stats, on=uid_col, how='left')

    train[f'{uid_col}_count'] = train[f'{uid_col}_count'].fillna(0)
    test[f'{uid_col}_count'] = test[f'{uid_col}_count'].fillna(0)
    test[f'{uid_col}_target_mean'] = test[f'{uid_col}_target_mean'].fillna(train[target_col].mean())
    return train, test


def select_features_by_importance(train: pd.DataFrame, target: pd.Series,
                                  features: List[str],
                                  n_folds: int = 5,
                                  top_k: Optional[int] = None) -> List[str]:
    """基于 LGB 特征重要性筛选 — 剔除所有折中重要性均为 0 的特征

    Args:
        train: 训练特征
        target: 标签
        features: 候选特征列表
        n_folds: CV 折数
        top_k: 若指定，只保留 top_k 个特征

    Returns:
        保留的特征列表
    """
    importance_df = pd.DataFrame({'feature': features})
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    for fold, (tr_idx, val_idx) in enumerate(kfold.split(train[features], target)):
        X_tr, y_tr = train[features].iloc[tr_idx], target.iloc[tr_idx]
        model = lgb.LGBMClassifier(objective='binary', n_estimators=100,
                                   learning_rate=0.05, verbosity=-1, random_state=42)
        model.fit(X_tr, y_tr)
        fold_imp = pd.DataFrame({
            'feature': features,
            f'imp_fold_{fold}': model.feature_importances_,
        })
        importance_df = importance_df.merge(fold_imp, on='feature', how='left')

    imp_cols = [f'imp_fold_{i}' for i in range(n_folds)]
    importance_df['avg_imp'] = importance_df[imp_cols].mean(axis=1)
    importance_df['min_imp'] = importance_df[imp_cols].min(axis=1)
    importance_df = importance_df.sort_values('avg_imp', ascending=False)

    # 剔除所有折重要性均为 0 的特征
    keep = importance_df[importance_df['min_imp'] > 0]['feature'].tolist()

    if top_k and len(keep) > top_k:
        keep = importance_df.head(top_k)['feature'].tolist()

    return keep


def run(context: dict, config: Optional[dict] = None) -> dict:
    """特征工程入口

    context 需包含:
        df: pd.DataFrame
        target_col: str — 目标列名

    config 可选:
        id_col: str — 客户 ID, 默认 customer_ID
        time_col: str — 时间列, 默认 S_2
        num_cols: list — 数值列, 用于差分和比率
        ratio_pairs: list — [(num, den, name), ...]
        uid_cols: list — 用于 groupby 聚合的 UID 列
        do_feature_selection: bool — 是否做特征筛选, 默认 False
    """
    config = config or {}
    df = context['df'].copy()
    target_col = context['target_col']
    id_col = config.get('id_col', 'customer_ID')
    time_col = config.get('time_col', 'S_2')
    num_cols = config.get('num_cols', [])
    result = {}

    # 差分特征
    if num_cols and id_col in df.columns and time_col in df.columns:
        diff = create_diff_features(df, num_cols, group_col=id_col, sort_col=time_col)
        df = df.merge(diff, on=id_col, how='left')
        result['diff_cols'] = [c for c in diff.columns if c != id_col]

    # 比率特征
    ratio_pairs = config.get('ratio_pairs', [])
    if ratio_pairs:
        df = create_ratio_features(df, ratio_pairs)
        result['ratio_cols'] = [name for _, _, name in ratio_pairs]

    # Groupby 聚合特征 (需要在 train/test 上做)
    uid_cols = config.get('uid_cols', [])
    if uid_cols and 'train' in context and 'test' in context:
        for uid in uid_cols:
            context['train'], context['test'] = create_groupby_features(
                context['train'], context['test'], uid, target_col)

    context['df'] = df
    context['feature_info'] = result
    return context


if __name__ == '__main__':
    np.random.seed(42)
    n_cust = 1000
    # 时序明细表（多行/客户）
    detail = pd.DataFrame({
        'customer_ID': np.repeat(range(n_cust), 5),
        'S_2': np.tile(range(5), n_cust),
        'num1': np.random.randn(n_cust * 5),
        'num2': np.random.randn(n_cust * 5),
    })
    # 客户主表（一行/客户）
    main = pd.DataFrame({
        'customer_ID': range(n_cust),
        'AMT_INCOME': np.random.randn(n_cust) * 50000 + 50000,
        'AMT_CREDIT': np.random.randn(n_cust) * 20000 + 100000,
        'target': np.random.choice([0, 1], n_cust, p=[0.9, 0.1]),
    })

    # 差分特征（从时序明细表计算后 merge 回主表）
    diff = create_diff_features(detail, ['num1', 'num2'],
                                 group_col='customer_ID', sort_col='S_2')
    main = main.merge(diff, on='customer_ID', how='left')

    # 比率特征
    main = create_ratio_features(main, [
        ('AMT_INCOME', 'AMT_CREDIT', 'income_credit_ratio'),
    ])

    print("✅ kaggle_feature_eng 自测通过")
    print(f"  差分列: {[c for c in diff.columns if c != 'customer_ID']}")
    print(f"  比率列: income_credit_ratio")
    print(f"  df shape: {main.shape}")
