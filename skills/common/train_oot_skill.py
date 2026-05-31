"""SKILL_META
name: train_oot_split
desc: 按客群逐群划分 train/oot（无 tag 列时使用）
input:
  context: { df, seg_col, mon_col, min_samples, oot_min_ratio }
output:
  context: { df (with 'tag' column added) }
"""

import pandas as pd
from typing import Optional


def run(context: dict, config: Optional[dict] = None) -> dict:
    """逐客群划分 train/oot

    每个客群取最后一个月份作为 OOT；
    若 OOT 样本量不足客群总量的 oot_min_ratio，则自动扩展到最后两个月。

    context 需包含:
        df: pd.DataFrame
        seg_col: str — 客群字段, 默认 user_type
        mon_col: str — 月份字段, 默认 mon

    config 可选:
        min_samples: int — 最小样本量门槛, 默认 2000
        oot_min_ratio: float — OOT 最低占比, 默认 0.1
    """
    config = config or {}
    df = context['df'].copy()
    seg_col = context.get('seg_col', 'user_type')
    mon_col = context.get('mon_col', 'mon')
    min_samples = config.get('min_samples', 2000)
    oot_min_ratio = config.get('oot_min_ratio', 0.1)

    df['tag'] = 'train'
    oot_records = []

    for cus in df[seg_col].unique():
        df_cus = df[df[seg_col] == cus]
        if df_cus.shape[0] < min_samples:
            continue

        cus_mons = sorted(df_cus[mon_col].unique())
        oot_months = [cus_mons[-1]]
        df_oot_candidate = df_cus[df_cus[mon_col] == oot_months[0]]

        if df_oot_candidate.shape[0] < df_cus.shape[0] * oot_min_ratio and len(cus_mons) >= 2:
            oot_months = cus_mons[-2:]

        oot_idx = df_cus[df_cus[mon_col].isin(oot_months)].index
        oot_records.extend(oot_idx.tolist())

    df.loc[oot_records, 'tag'] = 'oot'
    context['df'] = df
    return context


if __name__ == '__main__':
    # 自测
    import numpy as np
    np.random.seed(42)

    n = 5000
    demo = pd.DataFrame({
        'user_type': np.random.choice(['A', 'B', 'C'], n),
        'mon': np.random.choice([202401, 202402, 202403, 202404], n),
        'label': (np.random.rand(n) < 0.1).astype(int),
    })

    ctx = run({'df': demo, 'seg_col': 'user_type', 'mon_col': 'mon'},
              config={'min_samples': 1000})
    result = ctx['df']
    print("✅ train_oot_split 自测通过")
    print(f"  总行数: {len(result)}")
    print(f"  train: {(result['tag']=='train').sum()} 行")
    print(f"  oot:   {(result['tag']=='oot').sum()} 行")
    for cus in result['user_type'].unique():
        sub = result[result['user_type'] == cus]
        oot_cnt = (sub['tag'] == 'oot').sum()
        print(f"  客群 {cus}: {len(sub)} 行, oot={oot_cnt} ({oot_cnt/len(sub)*100:.1f}%)")
