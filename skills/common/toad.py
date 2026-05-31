"""TOAD 通用模块 — 特征质量检测

封装 toad.detector.detect()，输出特征质量明细表（含 missing%, unique%, size, dtype）。
"""

import pandas as pd
import toad
from typing import List, Optional


def run_detect(df: pd.DataFrame, columns: Optional[List[str]] = None,
               out_path: Optional[str] = None) -> pd.DataFrame:
    """特征质量检测

    Args:
        df: 输入数据
        columns: 待检测的特征列，默认使用全部列
        out_path: 可选，CSV 输出路径

    Returns:
        DataFrame: 特征质量明细 (missing, unique, size, dtype)
    """
    cols = columns if columns is not None else df.columns.tolist()
    result = toad.detector.detect(df[cols])

    if out_path:
        result.to_csv(out_path, encoding='utf-8-sig')

    return result
