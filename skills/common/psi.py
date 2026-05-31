"""PSI 通用模块 — 同客群内月份两两交叉

精确复现 reference/psi.py 逻辑:
  1. 取频数前 top_n 的客群
  2. 每个客群内，只保留样本数 > month_min_count 的月份
  3. 月份降序排列
  4. 每个月份作为参考 → qcut 分 n_bins 箱 (precision=1)
  5. 扩展边界 [-inf, ... , +inf] 后对参考和比较月份分别 cut
  6. 计算每对 (ref_mon, comp_mon) 的 PSI (full pairwise)
"""

import pandas as pd
import numpy as np
from typing import List
from tqdm import tqdm


def calc_psi_detail(
    df: pd.DataFrame, features: List[str],
    seg_col: str = "user_type", mon_col: str = "mon",
    n_bins: int = 10, month_min_count: int = 2000, top_n: int = 15,
) -> pd.DataFrame:
    """逐 bin 明细 PSI — 先客群 → 再月份 → 再特征

    顺序: 客群 → (ref_mon, comp_mon) pair → 遍历特征 → 输出分箱明细
    每个客群内缓存 qcut 结果避免重复计算。

    输出列: code, cnt_x, rate_x, cnt_y, rate_y, y/x, ln(y/x), value, psi, mon1, mon2, var, cus
    从明细中可 deduplicate 得到聚合 PSI: detail[['var','cus','mon1','mon2','psi']].drop_duplicates()
    """
    top_uts = df[seg_col].value_counts().head(top_n).index.tolist()
    all_rows = []

    for ut in tqdm(top_uts, desc="客群"):
        df_ut = df[df[seg_col] == ut]
        mon_counts = df_ut[mon_col].value_counts()
        valid_mons = mon_counts[mon_counts > month_min_count].index.tolist()
        valid_mons = sorted(valid_mons, reverse=True)
        if len(valid_mons) < 2:
            continue

        # 缓存: (ref_mon, feat) → (cuts, ref_total, ref_cnt)
        qcache = {}
        for ref_mon in valid_mons:
            ref_d = df_ut[df_ut[mon_col] == ref_mon]
            for feat in features:
                try:
                    _, bins = pd.qcut(ref_d[feat], q=n_bins, retbins=True,
                                      duplicates='drop', precision=1)
                except Exception:
                    continue
                cuts = [-np.inf] + list(bins) + [np.inf]
                # ref cut 也一并缓存
                ref_bins = pd.cut(ref_d[feat], bins=cuts, include_lowest=True)
                ref_bins = ref_bins.cat.add_categories(['-999'])
                ref_bins = ref_bins.fillna('-999')
                qcache[(ref_mon, feat)] = (cuts, len(ref_d), ref_bins.value_counts().sort_index())

        for i, ref_mon in enumerate(valid_mons):
            ref_d = df_ut[df_ut[mon_col] == ref_mon]

            for j, comp_mon in enumerate(valid_mons):
                if i == j:
                    continue
                comp_d = df_ut[df_ut[mon_col] == comp_mon]
                comp_total = len(comp_d)

                for feat in tqdm(features, desc=f"  {ref_mon} vs {comp_mon}", leave=False):
                    key = (ref_mon, feat)
                    if key not in qcache:
                        continue
                    cuts, ref_total, ref_cnt = qcache[key]

                    # comp 分箱（含 NaN）
                    comp_bins = pd.cut(comp_d[feat], bins=cuts, include_lowest=True)
                    comp_bins = comp_bins.cat.add_categories(['-999'])
                    comp_bins = comp_bins.fillna('-999')
                    comp_cnt = comp_bins.value_counts().sort_index()

                    # per-bin detail
                    all_bins = sorted(set(list(ref_cnt.index) + list(comp_cnt.index)),
                                      key=lambda x: (x == '-999', str(x)))
                    cx_list = [int(ref_cnt.get(bl, 0)) for bl in all_bins]
                    cy_list = [int(comp_cnt.get(bl, 0)) for bl in all_bins]
                    rx_arr = np.array(cx_list) / max(ref_total, 1)
                    ry_arr = np.array(cy_list) / max(comp_total, 1)
                    rx_arr = np.where(rx_arr == 0, 0.001, rx_arr)
                    ry_arr = np.where(ry_arr == 0, 0.001, ry_arr)
                    psi_val = float(np.sum((ry_arr - rx_arr) * np.log(ry_arr / rx_arr)))
                    for bl, cx, cy, rx, ry in zip(all_bins, cx_list, cy_list, rx_arr, ry_arr):
                        all_rows.append([str(bl), cx, rx, cy, ry, ry / rx,
                                         np.log(ry / rx), (ry - rx) * np.log(ry / rx), psi_val,
                                         ref_mon, comp_mon, feat, ut])

    result = pd.DataFrame(all_rows, columns=[
        'code', 'cnt_x', 'rate_x', 'cnt_y', 'rate_y',
        'y/x', 'ln(y/x)', 'value', 'psi',
        'mon1', 'mon2', 'var', 'cus',
    ])
    return result


def psi_high_risk_summary(psi_df: pd.DataFrame,
                          threshold: float = 0.15,
                          var_col: str = 'var',
                          seg_col: str = 'user_type',
                          mon_col: str = 'mon_ref',
                          ) -> pd.DataFrame:
    """PSI > threshold 的特征，分析覆盖多少客群和月份

    Returns:
        DataFrame: [var, n_ut, ut_list, n_mon, mon_list, max_psi]
    """
    cols = [var_col, seg_col, mon_col, 'psi']
    missing = [c for c in cols if c not in psi_df.columns]
    if missing:
        raise KeyError(f"psi_high_risk_summary 缺少列: {missing}")

    if psi_df.empty:
        return pd.DataFrame(columns=[var_col, 'n_ut', 'ut_list', 'n_mon', 'mon_list', 'max_psi'])

    high = psi_df[psi_df['psi'] > threshold].copy()
    if high.empty:
        return pd.DataFrame(columns=[var_col, 'n_ut', 'ut_list', 'n_mon', 'mon_list', 'max_psi'])

    def join_unique(s):
        return ", ".join(sorted(s.unique()))

    gg = high.groupby(var_col).agg(
        n_ut=(seg_col, 'nunique'),
        ut_list=(seg_col, join_unique),
        n_mon=(mon_col, 'nunique'),
        mon_list=(mon_col, join_unique),
        max_psi=('psi', 'max'),
    ).reset_index()
    gg = gg.sort_values(['n_ut', 'n_mon'], ascending=False).reset_index(drop=True)
    return gg


def psi_shift_direction(
    detail_df: pd.DataFrame,
    threshold: float = 0.15,
) -> pd.DataFrame:
    """分析高 PSI pair 的偏移方向（根因判断）"""
    required = ['var', 'cus', 'mon1', 'mon2', 'code', 'rate_x', 'rate_y', 'psi']
    missing = [c for c in required if c not in detail_df.columns]
    if missing:
        raise KeyError(f"psi_shift_direction 缺少列: {missing}")

    pairs = detail_df[['var', 'cus', 'mon1', 'mon2', 'psi']].drop_duplicates()
    high = pairs[pairs['psi'] > threshold].copy()
    if high.empty:
        return pd.DataFrame(columns=['var', 'cus', 'mon1', 'mon2', 'psi', 'direction',
                                     'low_change', 'high_change', 'miss_change'])

    results = []
    for _, pair in high.iterrows():
        var, cus, m1, m2 = pair['var'], pair['cus'], pair['mon1'], pair['mon2']
        sub = detail_df[
            (detail_df['var'] == var) & (detail_df['cus'] == cus) &
            (detail_df['mon1'] == m1) & (detail_df['mon2'] == m2)
        ].copy()
        if sub.empty:
            continue

        miss_row = sub[sub['code'] == '-999']
        miss_change = miss_row['rate_y'].sum() - miss_row['rate_x'].sum() if len(miss_row) > 0 else 0.0
        sub = sub[sub['code'] != '-999'].reset_index(drop=True)

        n = len(sub)
        if n < 4:
            continue
        low_n = max(1, n // 3)
        high_n = max(1, n // 3)
        low_change = sub.iloc[:low_n]['rate_y'].sum() - sub.iloc[:low_n]['rate_x'].sum()
        high_change = sub.iloc[-high_n:]['rate_y'].sum() - sub.iloc[-high_n:]['rate_x'].sum()

        max_abs = max(abs(low_change), abs(high_change), abs(miss_change))
        if max_abs < 0.02:
            direction = '均衡偏移'
        elif max_abs == abs(miss_change) and abs(miss_change) > 0.05:
            direction = '缺失驱动'
        elif abs(low_change) > abs(high_change):
            direction = '往低分段'
        else:
            direction = '往高分段'

        results.append({
            'var': var, 'cus': cus, 'mon1': m1, 'mon2': m2,
            'psi': round(pair['psi'], 6),
            'direction': direction,
            'low_change': round(low_change, 4),
            'high_change': round(high_change, 4),
            'miss_change': round(miss_change, 4),
        })

    if not results:
        return pd.DataFrame(columns=['var', 'cus', 'mon1', 'mon2', 'psi', 'direction',
                                     'low_change', 'high_change', 'miss_change'])
    return pd.DataFrame(results)
