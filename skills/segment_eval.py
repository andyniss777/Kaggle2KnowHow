"""Segment Evaluation Skill — 分客群效果评估

复用你的 s2_cus_model_compare.py 中的 ks_auc_eval + 分客群评估逻辑
"""

import pandas as pd
from typing import Optional
from .lgb_trainer import ks_auc_eval


def run_segment_eval(df: pd.DataFrame, label_col: str, pred_col: str,
                     segment_col: str, tag_col: Optional[str] = None,
                     min_samples: int = 10000) -> pd.DataFrame:
    """逐客群评估 KS/AUC

    Args:
        df: 输入数据（含 label、pred、segment 列）
        label_col: label 列名
        pred_col: 预测分数列名
        segment_col: 客群分组的列名
        tag_col: 可选的 tag 列名（如 train/oot），用于区分不同时间窗口
        min_samples: 客群最小样本量门槛

    Returns:
        DataFrame: [segment, tag, ks, auc]
    """
    records = []
    segments = df[segment_col].unique()

    for seg in segments:
        seg_df = df[df[segment_col] == seg]
        if len(seg_df) < min_samples:
            continue

        if tag_col and tag_col in df.columns:
            for tag in seg_df[tag_col].unique():
                tag_df = seg_df[seg_df[tag_col] == tag]
                if len(tag_df) < min_samples:
                    continue
                if tag_df[label_col].nunique() < 2:
                    continue
                try:
                    ks, auc = ks_auc_eval(tag_df, "pos", label_col, pred_col)
                    records.append({
                        "segment": seg, "tag": tag,
                        "ks": ks, "auc": auc,
                    })
                except Exception:
                    continue
        else:
            if seg_df[label_col].nunique() < 2:
                continue
            try:
                ks, auc = ks_auc_eval(seg_df, "pos", label_col, pred_col)
                records.append({
                    "segment": seg, "tag": "all",
                    "ks": ks, "auc": auc,
                })
            except Exception:
                continue

    return pd.DataFrame(records)
