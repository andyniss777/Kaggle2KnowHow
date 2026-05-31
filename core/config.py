"""配置加载模块 — 从 YAML 文件加载并校验配置"""

import yaml
import os
import pandas as pd
from typing import Optional


def load_config(path: str) -> dict:
    """加载 YAML 配置文件"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_data_path(cfg: dict, key: str) -> Optional[str]:
    """解析数据路径，支持相对路径（相对配置文件所在目录）"""
    path = cfg.get("data", {}).get(key)
    if path and not os.path.isabs(path):
        base = cfg.get("_config_dir", ".")
        path = os.path.normpath(os.path.join(base, path))
    return path


def get_output_dir(cfg: dict) -> str:
    """获取输出根目录"""
    out = cfg.get("project", {}).get("output_dir", "./output")
    if not os.path.isabs(out):
        base = cfg.get("_config_dir", ".")
        out = os.path.normpath(os.path.join(base, out))
    return out


def list_features(df, pattern: str = None,
                  exclude: list = None,
                  feature_columns: list = None) -> list:
    """从 DataFrame 中筛选特征列

    优先级: feature_columns > pattern > 全部数值列（排除常见非特征列）

    Args:
        df: DataFrame 或列名列表（向后兼容）
        pattern: glob 特征匹配模式（* 通配符）
        exclude: 要排除的列
        feature_columns: 显式特征列表
    """
    if feature_columns:
        return [c for c in feature_columns if c in df.columns]

    if isinstance(df, pd.DataFrame):
        df_columns = df.columns.tolist()
    elif isinstance(df, list):
        df_columns = df
    else:
        return []

    import re
    if pattern is None:
        # 默认选所有数值列（排除常见非特征列）
        skip_cols = {"label", "tag", "mon", "user_type", "segment",
                      "idcard", "phone", "name", "recall_date", "pred"}
        if isinstance(df, pd.DataFrame):
            fea = [c for c in df_columns
                   if pd.api.types.is_numeric_dtype(df[c])
                   and c not in skip_cols]
        else:
            fea = [c for c in df_columns if c not in skip_cols]
    else:
        pat = re.compile(pattern.replace("*", ".*"))
        fea = [c for c in df_columns if pat.match(str(c))]
    if exclude:
        fea = [c for c in fea if c not in exclude]
    return fea
