"""IV 通用模块 — 基于 scorecardpy.woebin

特征数 > 300 时自动分批，每批 300 个，分别产出中间 csv 再合并。
"""

import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import scorecardpy as sc
from typing import List, Optional

BATCH_SIZE = 300


def calc_iv(df: pd.DataFrame, fea_cols: List[str], label_col: str = 'label',
            out_dir: str = 'report', out_name: str = 'df_iv.csv') -> pd.DataFrame:
    """计算 IV，特征 > 300 自动分批

    Args:
        df: 含特征列和 label 列的数据
        fea_cols: 特征列名列表
        label_col: label 列名
        out_dir: 输出目录
        out_name: 输出文件名

    Returns:
        IV 明细 DataFrame，包含分箱信息
    """
    os.makedirs(out_dir, exist_ok=True)

    if len(fea_cols) <= BATCH_SIZE:
        return _run_woebin(df, fea_cols, label_col, out_dir, out_name)

    all_csv = []
    n_batch = (len(fea_cols) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(fea_cols), BATCH_SIZE):
        batch = fea_cols[i:i + BATCH_SIZE]
        batch_name = f'df_iv_batch_{i // BATCH_SIZE}.csv'
        print(f"  批次 {i // BATCH_SIZE + 1}/{n_batch}: "
              f"{len(batch)} 个特征 ({batch[0]} ~ {batch[-1]})")
        _run_woebin(df, batch, label_col, out_dir, batch_name)
        all_csv.append(batch_name)

    print("  合并批次结果...")
    aa = pd.DataFrame()
    for csv_name in all_csv:
        batch_df = pd.read_csv(os.path.join(out_dir, csv_name))
        aa = pd.concat([aa, batch_df], ignore_index=True)

    out_path = os.path.join(out_dir, out_name)
    aa.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"  合并完成: {out_path} ({aa.shape[0]:,} 行)")

    return aa


def _run_woebin(df: pd.DataFrame, fea_cols: List[str], label_col: str,
                out_dir: str, out_name: str) -> pd.DataFrame:
    """单批 scorecardpy woebin + 输出"""
    cols = fea_cols + [label_col]
    bins = sc.woebin(df[cols], y=label_col, save_iv_summary=None, print_info=False)

    aa = pd.DataFrame()
    for var in bins.keys():
        a = bins[var].copy()
        a['var'] = var
        aa = pd.concat([aa, a], ignore_index=True)

    out_path = os.path.join(out_dir, out_name)
    aa.to_csv(out_path, index=False, encoding='utf-8-sig')
    return aa


def calc_iv_summary(iv_detail: pd.DataFrame) -> pd.DataFrame:
    """从 IV 明细中提取每个特征的 total_iv 汇总"""
    iv_sum = iv_detail.groupby('var')['total_iv'].first().reset_index()
    iv_sum = iv_sum.sort_values('total_iv', ascending=False).reset_index(drop=True)
    return iv_sum


def filter_by_iv(iv_summary: pd.DataFrame, threshold: float = 0.02,
                 var_col: str = 'var', iv_col: str = 'total_iv') -> pd.DataFrame:
    """按 IV 阈值筛选有效特征

    Args:
        iv_summary: calc_iv_summary 的输出
        threshold: IV 阈值，默认 0.02
        var_col: 特征列名
        iv_col: IV 列名

    Returns:
        筛选后的 DataFrame
    """
    return iv_summary[iv_summary[iv_col] > threshold].reset_index(drop=True)
