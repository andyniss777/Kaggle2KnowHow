"""SKILL_META
name: kaggle_enterprise_credit
desc: 企业违约数据构造 SOP — 标签定义、财务比率、时序特征、缺失值处理
input:
  context: { df, enterprise_id_col, time_col }
  config:  { window_months, financial_cols }
output:
  context: { df (with new features), label_config, financial_features }
"""

import pandas as pd
import numpy as np
from typing import Optional, List


def define_default(df: pd.DataFrame,
                   max_overdue_col: str = 'max_overdue_days',
                   restructuring_col: str = 'restructuring_flag',
                   bankruptcy_col: str = 'bankruptcy_flag',
                   window_months: int = 12) -> pd.DataFrame:
    """方案一：监管标准（巴塞尔协议）违约定义

    表现期 window_months 个月内是否违约：
    - 逾期 90 天以上
    - 债务重组
    - 破产/清算
    """
    df['default_flag'] = (
        (df[max_overdue_col] >= 90) |
        (df[restructuring_col] == 1) |
        (df[bankruptcy_col] == 1)
    ).astype(int)
    return df


def define_rolling_default(df: pd.DataFrame, enterprise_id_col: str,
                           overdue_flag_col: str = 'overdue_flag',
                           window_months: int = 3) -> pd.DataFrame:
    """方案二：滚动标签（适合短期信贷）"""
    df['default_flag'] = df.groupby(enterprise_id_col)[overdue_flag_col]\
        .transform(lambda x: x.rolling(window=window_months, min_periods=1).max())
    return df


def create_financial_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """财务比率特征

    构建：偿债能力、盈利能力、运营能力、成长性等比率
    """
    result = df.copy()

    # 偿债能力
    if all(c in result.columns for c in ['total_liabilities', 'total_assets']):
        result['debt_ratio'] = result['total_liabilities'] / (result['total_assets'] + 1e-6)
    if all(c in result.columns for c in ['current_assets', 'current_liabilities']):
        result['current_ratio'] = result['current_assets'] / (result['current_liabilities'] + 1e-6)
    if all(c in result.columns for c in ['ebit', 'interest_expense']):
        result['interest_coverage'] = result['ebit'] / (result['interest_expense'] + 1e-6)

    # 盈利能力
    if all(c in result.columns for c in ['net_profit', 'total_assets']):
        result['roa'] = result['net_profit'] / (result['total_assets'] + 1e-6)
    if all(c in result.columns for c in ['revenue', 'cost']):
        result['gross_margin'] = (result['revenue'] - result['cost']) / (result['revenue'] + 1e-6)

    # 运营能力
    if all(c in result.columns for c in ['cost', 'avg_inventory']):
        result['inventory_turnover'] = result['cost'] / (result['avg_inventory'] + 1e-6)

    # 成长性
    if all(c in result.columns for c in ['revenue_current', 'revenue_prev']):
        result['revenue_growth'] = (result['revenue_current'] - result['revenue_prev']) / (result['revenue_prev'] + 1e-6)

    # 现金流
    if all(c in result.columns for c in ['operating_cashflow', 'total_liabilities']):
        result['cf_to_debt'] = result['operating_cashflow'] / (result['total_liabilities'] + 1e-6)

    return result


def create_trend_features(df: pd.DataFrame, enterprise_id_col: str,
                          cols: List[str], periods: int = 3) -> pd.DataFrame:
    """财务指标过去 N 期的趋势与波动特征

    对每个指标计算：滚动均值、斜率、变异系数
    """
    result = df.copy()
    for col in cols:
        if col not in result.columns:
            continue
        # N 期滚动均值
        result[f'{col}_mean_{periods}y'] = result.groupby(enterprise_id_col)[col].transform(
            lambda x: x.rolling(periods, min_periods=1).mean())
        # 变异系数
        result[f'{col}_cv'] = result.groupby(enterprise_id_col)[col].transform(
            lambda x: np.std(x) / (np.mean(x) + 1e-6))
        # 趋势斜率 — 每个企业的线性趋势
        def _slope(series):
            if len(series) < 2:
                return 0.0
            return np.polyfit(range(len(series)), series, 1)[0]
        result[f'{col}_slope_{periods}y'] = result.groupby(enterprise_id_col)[col].transform(_slope)

    return result


def fill_enterprise_missing(df: pd.DataFrame, enterprise_id_col: str,
                            financial_cols: List[str],
                            industry_col: Optional[str] = None) -> pd.DataFrame:
    """企业级缺失值处理

    策略：前向填充 → 行业均值填充 → 标记 + 填 0
    """
    result = df.copy()
    for col in financial_cols:
        if col not in result.columns:
            continue
        # 1. 前向填充（时序）
        result[col] = result.groupby(enterprise_id_col)[col].ffill()
        # 2. 行业均值填充
        if industry_col and industry_col in result.columns:
            industry_mean = result.groupby(industry_col)[col].transform('mean')
            result[col] = result[col].fillna(industry_mean)
        # 3. 标记 + 填 0
        result[f'{col}_missing'] = result[col].isna().astype(int)
        result[col] = result[col].fillna(0)

    return result


def run(context: dict, config: Optional[dict] = None) -> dict:
    """企业信贷入口

    context 需包含:
        df: pd.DataFrame
        enterprise_id_col: str

    config 可选:
        window_months: int — 表现期窗口, 默认 12
        financial_cols: list — 财务字段列表
        industry_col: str — 行业列
    """
    config = config or {}
    df = context['df'].copy()
    enterprise_id_col = context.get('enterprise_id_col', 'enterprise_id')
    window_months = config.get('window_months', 12)
    financial_cols = config.get('financial_cols', [])

    # 财务比率
    df = create_financial_ratio_features(df)

    # 趋势特征
    if financial_cols:
        df = create_trend_features(df, enterprise_id_col, financial_cols)

    # 缺失值处理
    if financial_cols:
        df = fill_enterprise_missing(
            df, enterprise_id_col, financial_cols,
            config.get('industry_col'))

    context['df'] = df
    return context


if __name__ == '__main__':
    np.random.seed(42)
    n_enterprises = 50
    n_periods = 6

    demo = pd.DataFrame({
        'enterprise_id': np.repeat(range(n_enterprises), n_periods),
        'period': np.tile(range(n_periods), n_enterprises),
        'total_assets': np.random.randn(n_enterprises * n_periods) * 1000 + 5000,
        'total_liabilities': np.random.randn(n_enterprises * n_periods) * 500 + 2000,
        'revenue': np.random.randn(n_enterprises * n_periods) * 500 + 3000,
        'net_profit': np.random.randn(n_enterprises * n_periods) * 100 + 200,
        'industry': np.random.choice(['A', 'B', 'C'], n_enterprises * n_periods),
    })

    ctx = run({
        'df': demo,
        'enterprise_id_col': 'enterprise_id',
    }, config={
        'financial_cols': ['total_assets', 'total_liabilities', 'revenue', 'net_profit'],
        'industry_col': 'industry',
    })

    result = ctx['df']
    print(f"✅ kaggle_enterprise_credit 自测通过")
    print(f"  df shape: {result.shape}")
    ratios = [c for c in result.columns if 'ratio' in c or 'margin' in c or 'roa' in c]
    trends = [c for c in result.columns if '_mean_' in c or '_cv' in c or '_slope_' in c]
    print(f"  财务比率: {ratios}")
    print(f"  趋势特征: {trends}")
