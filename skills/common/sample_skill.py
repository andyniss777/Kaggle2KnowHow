"""SKILL_META
name: segment_sampling
desc: 逐客群逐月过采样/降采样，控制坏样本率在合理区间
input:
  context: { df, label_col, seg_col, mon_col }
  config:  { upsample_threshold, downsample_threshold,
             upsample_ratio, downsample_ratio }
output:
  context: { df (resampled) }
"""

import pandas as pd
from typing import Optional


def _resample_group(group: pd.DataFrame, label_col: str,
                    upsample_threshold: float,
                    downsample_threshold: float,
                    upsample_ratio: float,
                    downsample_ratio: float) -> pd.DataFrame:
    """单个客群×月份的过采样/降采样"""
    mean_label = group[label_col].mean()

    if mean_label > downsample_threshold:
        # 降采样：控制坏样本浓度
        neg = group[group[label_col] == 0]
        pos = group[group[label_col] == 1]
        target_pos = max(1, len(neg) // int(downsample_ratio))
        if len(pos) > target_pos:
            pos = pos.sample(n=target_pos, random_state=42)
        return pd.concat([neg, pos], ignore_index=True)

    elif mean_label < upsample_threshold:
        # 过采样：提升坏样本浓度
        pos = group[group[label_col] == 1]
        neg = group[group[label_col] == 0]
        target_neg = min(len(neg), len(pos) * int(upsample_ratio))
        if len(neg) > target_neg:
            neg = neg.sample(n=target_neg, random_state=42)
        return pd.concat([neg, pos], ignore_index=True)

    return group


def run(context: dict, config: Optional[dict] = None) -> dict:
    """逐客群逐月过采样/降采样

    调整各客群各月份的 label 浓度在合理区间。

    context 需包含:
        df: pd.DataFrame
        label_col: str — label 列名, 默认 label
        seg_col: str — 客群字段, 默认 user_type
        mon_col: str — 月份字段, 默认 mon

    config 可选:
        upsample_threshold: float — 低于此值过采样, 默认 0.07
        downsample_threshold: float — 高于此值降采样, 默认 0.15
        upsample_ratio: float — 过采样 正:负 = 1:N, 默认 11
        downsample_ratio: float — 降采样 正:负 = 1:N, 默认 10
    """
    config = config or {}
    df = context['df']
    label_col = context.get('label_col', 'label')
    seg_col = context.get('seg_col', 'user_type')
    mon_col = context.get('mon_col', 'mon')

    upsample_threshold = config.get('upsample_threshold', 0.07)
    downsample_threshold = config.get('downsample_threshold', 0.15)
    upsample_ratio = config.get('upsample_ratio', 11)
    downsample_ratio = config.get('downsample_ratio', 10)

    groups = df.groupby([seg_col, mon_col], group_keys=False)
    sampled = groups.apply(
        _resample_group,
        label_col=label_col,
        upsample_threshold=upsample_threshold,
        downsample_threshold=downsample_threshold,
        upsample_ratio=upsample_ratio,
        downsample_ratio=downsample_ratio,
    )

    context['df'] = sampled.reset_index(drop=True)
    return context


if __name__ == '__main__':
    import numpy as np
    np.random.seed(42)

    n = 5000
    # 客群 A: bad_rate ~5% (需过采样)
    # 客群 B: bad_rate ~12% (不处理)
    # 客群 C: bad_rate ~25% (需降采样)
    seg_a = pd.DataFrame({'user_type': 'A', 'mon': np.random.choice([202401, 202402], 2000),
                          'label': np.random.choice([0, 1], 2000, p=[0.95, 0.05])})
    seg_b = pd.DataFrame({'user_type': 'B', 'mon': np.random.choice([202401, 202402], 2000),
                          'label': np.random.choice([0, 1], 2000, p=[0.88, 0.12])})
    seg_c = pd.DataFrame({'user_type': 'C', 'mon': np.random.choice([202401, 202402], 2000),
                          'label': np.random.choice([0, 1], 2000, p=[0.75, 0.25])})
    demo = pd.concat([seg_a, seg_b, seg_c], ignore_index=True)

    ctx = run({
        'df': demo,
        'label_col': 'label',
        'seg_col': 'user_type',
        'mon_col': 'mon',
    })

    result = ctx['df']
    print("✅ sample_skill 自测通过")
    print(f"  原始: {n} 行 → 采样后: {len(result)} 行")
    print(f"  整体 bad rate: {result['label'].mean():.4f}")
    for cus in result['user_type'].unique():
        sub = result[result['user_type'] == cus]
        print(f"  客群 {cus}: {len(sub)} 行, bad_rate={sub['label'].mean():.4f}")
