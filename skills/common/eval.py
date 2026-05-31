"""评估通用模块 — 跨客群特征/模型评估

方法论参考: rag/common/cross_segment_evaluation.md
"""

import pandas as pd
import numpy as np
from sklearn import metrics
from scipy.stats import spearmanr
from typing import List, Optional


def ks_auc_eval(df: pd.DataFrame, label: str, score_name: str,
                corr: str = 'neg') -> pd.DataFrame:
    """计算 KS / AUC

    Args:
        df: 含 label 和预测分数的数据
        label: label 列名
        score_name: 预测分数列名
        corr: 预测方向, 'neg'=分数越低风险越高, 'pos'=分数越高风险越高

    Returns:
        DataFrame: [ks, auc]
    """
    if corr == 'neg':
        fpr, tpr, _ = metrics.roc_curve(df[label], -df[score_name])
    else:
        fpr, tpr, _ = metrics.roc_curve(df[label], df[score_name])
    ks = max(tpr - fpr)
    auc0 = metrics.auc(fpr, tpr)
    return pd.DataFrame({'ks': [ks], 'auc': [auc0]})


def compare_fea_scores(df: pd.DataFrame, label: str, seg_col: str,
                       mon_col: str, fea_cols: List[str],
                       min_samples: int = 2000) -> pd.DataFrame:
    """单特征多客群对比评估 — 逐客群逐月计算 KS/AUC

    Args:
        df: 输入数据
        label: label 列名
        seg_col: 客群字段, 如 user_type
        mon_col: 月份字段, 如 mon
        fea_cols: 特征列表
        min_samples: 最小样本量门槛, 默认 2000

    Returns:
        DataFrame: [seg, mon, fea, ks, auc, direction]
    """
    records = []
    for seg in df[seg_col].unique():
        for mon in sorted(df[mon_col].unique()):
            subset = df[(df[seg_col] == seg) & (df[mon_col] == mon)]
            if len(subset) < min_samples:
                continue
            if subset[label].nunique() < 2:
                continue

            for fea in fea_cols:
                valid = subset[[fea, label]].dropna()
                if len(valid) < min_samples or valid[label].nunique() < 2:
                    continue
                corr, _ = spearmanr(valid[fea], valid[label])
                direction = 'pos' if corr > 0 else 'neg'
                try:
                    result = ks_auc_eval(valid, label, fea, corr=direction)
                    records.append({
                        'seg': seg, 'mon': mon, 'fea': fea,
                        'ks': result['ks'].iloc[0],
                        'auc': result['auc'].iloc[0],
                        'direction': direction,
                    })
                except Exception:
                    continue

    return pd.DataFrame(records)


def scorecard_transform(pred_values: np.ndarray,
                        score_min: int = 300,
                        score_max: int = 850,
                        direction: str = 'neg') -> np.ndarray:
    """概率预测 → 标准评分卡分数

    使用 QuantileTransformer 将预测概率转为正态分布，再线性映射到 300-850 分区间。
    参考美国征信行业常用评分范围。

    Args:
        pred_values: 模型预测概率 (n, 1)
        score_min: 最低分, 默认 300
        score_max: 最高分, 默认 850
        direction: 'neg'=分数越低风险越高, 默认 neg（信贷评分惯例）

    Returns:
        评分卡分数 (n,), 截断到 [score_min, score_max]
    """
    from sklearn.preprocessing import QuantileTransformer

    qt = QuantileTransformer(output_distribution='normal')
    score_norm = qt.fit_transform(pred_values.reshape(-1, 1)).flatten()
    if direction == 'neg':
        score_norm *= -1

    c = 2.32 - (-2.32)
    a = (score_max - score_min) / c
    b = score_min - a * (-2.32)
    scores = a * score_norm + b
    return np.clip(scores, score_min, score_max).astype(int)
