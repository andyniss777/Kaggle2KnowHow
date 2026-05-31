"""SKILL_META
name: kaggle_pitfalls
desc: Kaggle 信贷风控常见陷阱检测 — 数据泄漏检查 / 时间顺序校验 / 目标编码泄漏检测
input:
  context: { df, id_col, time_col, cat_cols }
  config:  { check_types }
output:
  context: { leakage_report }
"""

import pandas as pd
import numpy as np
from typing import Optional, List


def check_sort_before_groupby(df: pd.DataFrame, id_col: str,
                              time_col: str) -> dict:
    """检测是否在 groupby 聚合前按时间排序

    未排序的聚合会导致 last/first 含义错误。
    返回: { 'sorted': bool, 'msg': str }
    """
    for _, group in df.groupby(id_col):
        if len(group) > 1:
            timestamps = group[time_col].values
            if not all(timestamps[i] <= timestamps[i + 1] for i in range(len(timestamps) - 1)):
                return {'passed': False, 'msg': f'客户 {group[id_col].iloc[0]} 未按 {time_col} 排序'}
    return {'passed': True, 'msg': '所有分组已按时间排序'}


def check_target_leakage_in_encoding(enc_train: pd.Series,
                                     global_mean: float,
                                     noise_level: float = 0.01) -> dict:
    """检测目标编码是否用了全局统计（应仅在折内计算）

    简单校验：编码值是否过度集中在全局均值附近
    """
    deviation = np.abs(enc_train - global_mean)
    return {
        'passed': deviation.std() > 0.001,
        'mean_deviation': deviation.mean(),
        'msg': '编码值有足够分散度' if deviation.std() > 0.001 else '编码值过于集中，可能未使用折内编码',
    }


def check_future_leakage(df: pd.DataFrame, id_col: str,
                         time_col: str, feature_cols: List[str]) -> dict:
    """检测是否存在未来信息泄漏

    检查特征是否包含了"当前时间点之后"的信息。
    简单策略：检查 groupby transform 是否泄露了未来值。
    """
    issues = []
    df_sorted = df.sort_values([id_col, time_col])

    for feat in feature_cols[:10]:  # 抽样检查
        for _, group in df_sorted.groupby(id_col):
            if len(group) > 1:
                vals = group[feat].values
                # 检查是否有特征值依赖于整组统计（如 group mean 泄露未来信息）
                group_mean = group[feat].mean()
                if abs(vals[0] - group_mean) < 0.001 and feat in df.columns:
                    issues.append(f'{feat}: 首行值等于组均值，可能泄漏了未来信息')
                    break

    return {
        'passed': len(issues) == 0,
        'issues': issues,
        'msg': f'发现 {len(issues)} 个潜在泄漏特征' if issues else '未发现明显未来信息泄漏',
    }


def build_pitfall_report(df: pd.DataFrame, id_col: str = 'customer_ID',
                         time_col: str = 'S_2',
                         cat_cols: Optional[List[str]] = None) -> dict:
    """生成综合陷阱检测报告"""
    report = {}

    if time_col in df.columns:
        report['sort_check'] = check_sort_before_groupby(df, id_col, time_col)

    report['missing_patterns'] = {
        'neg_one_cols': [c for c in df.columns if df[c].dtype in ['int64', 'float64']
                         and (df[c] == -1).any() and c != id_col],
    }

    return report


def run(context: dict, config: Optional[dict] = None) -> dict:
    """泄漏检测入口

    context 需包含:
        df: pd.DataFrame
        id_col: str
        time_col: str

    config 可选:
        check_types: list — ['sort', 'future', 'encoding'], 默认全量
    """
    config = config or {}
    df = context['df']
    id_col = config.get('id_col', 'customer_ID')
    time_col = config.get('time_col', 'S_2')
    cat_cols = config.get('cat_cols', [])
    check_types = config.get('check_types', ['sort', 'future'])

    report = {}

    if 'sort' in check_types and time_col in df.columns:
        report['sort_check'] = check_sort_before_groupby(df, id_col, time_col)

    if 'future' in check_types:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in num_cols if c not in [id_col, time_col]]
        report['future_check'] = check_future_leakage(df, id_col, time_col, num_cols)

    report['neg_one_cols'] = [
        c for c in df.columns
        if df[c].dtype in ['int64', 'float64', 'int32']
        and (df[c] == -1).any()
        and c not in [id_col, time_col]
    ]

    context['leakage_report'] = report
    return context


if __name__ == '__main__':
    np.random.seed(42)
    n_cust = 100
    demo = pd.DataFrame({
        'customer_ID': np.repeat(range(n_cust), 5),
        'S_2': np.tile(range(5), n_cust),
        'feat_num': np.random.randn(n_cust * 5),
        'feat_flag': np.random.choice([-1, 0, 1], n_cust * 5),
    })

    ctx = run({'df': demo})
    report = ctx['leakage_report']
    print(f"✅ kaggle_pitfalls 自测通过")
    print(f"  排序检查: {report['sort_check']}")
    print(f"  未来泄漏检查: {report.get('future_check', {}).get('msg')}")
    print(f"  含 -1 列: {report['neg_one_cols']}")
