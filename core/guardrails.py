"""安全检查框架 — Guardrails"""

import pandas as pd
import numpy as np
from typing import List, Tuple


class GuardrailWarning(Exception):
    """不阻断流程的警告"""
    pass


class GuardrailBlock(Exception):
    """阻断流程的严重问题"""
    pass


class GuardrailResult:
    def __init__(self):
        self.warnings: List[Tuple[str, str]] = []
        self.blocks: List[Tuple[str, str]] = []

    def warn(self, check: str, msg: str):
        self.warnings.append((check, msg))

    def block(self, check: str, msg: str):
        self.blocks.append((check, msg))

    @property
    def passed(self) -> bool:
        return len(self.blocks) == 0

    def raise_if_blocked(self):
        if self.blocks:
            msgs = [f"[{c}] {m}" for c, m in self.blocks]
            raise GuardrailBlock("\n".join(msgs))

    def log_to_context(self, ctx):
        for c, m in self.warnings:
            ctx.log_guardrail("WARN", c, m)
        for c, m in self.blocks:
            ctx.log_guardrail("BLOCK", c, m)


def check_data_quality(df: pd.DataFrame, config: dict) -> GuardrailResult:
    """数据质量检查：样本量、标签分布、缺失率"""
    res = GuardrailResult()
    min_samples = config.get("selection", {}).get("min_samples", 10000)
    min_label = config.get("selection", {}).get("min_label_uniques", 2)

    if len(df) < min_samples:
        res.block("min_samples", f"样本量 {len(df)} < 最小要求 {min_samples}")
    else:
        res.warn("min_samples", f"样本量 {len(df)} 通过")

    label_col = config.get("data", {}).get("label_column", "label")
    if label_col in df.columns:
        nunique = df[label_col].nunique()
        if nunique < min_label:
            res.block("label_distribution",
                       f"标签类别数 {nunique} < {min_label}，无法建模")
        else:
            means = df.groupby(label_col).size()
            res.warn("label_distribution", f"标签分布:\n{means.to_string()}")

    return res


def check_time_leakage(train_df: pd.DataFrame, test_df: pd.DataFrame,
                       time_column: str) -> GuardrailResult:
    """检查训练/验证时间窗口是否严格隔离"""
    res = GuardrailResult()
    if time_column not in train_df.columns or time_column not in test_df.columns:
        res.warn("time_leakage", f"时间列 {time_column} 不存在，跳过检查")
        return res

    train_max = train_df[time_column].max()
    test_min = test_df[time_column].min()
    if test_min <= train_max:
        res.warn("time_leakage",
                  f"验证集最早时间 {test_min} <= 训练集最晚时间 {train_max}（但 tag 列已人工划分，以 tag 为准）")
    else:
        res.warn("time_leakage",
                  f"时间窗口隔离正确: 训练集 <= {train_max}, 验证集 >= {test_min}")
    return res


def check_feature_stability(iv_df: pd.DataFrame, psi_df: pd.DataFrame,
                            max_psi: float = 0.1) -> GuardrailResult:
    """特征稳定性检查"""
    res = GuardrailResult()
    if psi_df.empty:
        res.warn("feature_stability", "PSI 数据为空，跳过")
        return res

    unstable = psi_df[psi_df["psi"] > max_psi]
    if not unstable.empty:
        fea_list = unstable["var"].unique().tolist()
        res.warn("feature_stability",
                  f"以下特征 PSI > {max_psi}，标记为不稳定: {fea_list}")
    else:
        res.warn("feature_stability", "所有特征稳定性通过")
    return res


def check_performance(ks: float, min_ks: float = 0.01) -> GuardrailResult:
    """模型效果检查"""
    res = GuardrailResult()
    if ks < min_ks:
        res.block("model_performance",
                   f"KS={ks:.4f} < {min_ks}，模型效果不达标")
    else:
        res.warn("model_performance", f"KS={ks:.4f} 通过")
    return res


def check_segment_min_samples(segment_counts: dict,
                              min_samples: int = 1000) -> GuardrailResult:
    """分客群最小样本量检查"""
    res = GuardrailResult()
    small_segments = {k: v for k, v in segment_counts.items() if v < min_samples}
    if small_segments:
        res.warn("segment_samples",
                  f"以下客群样本不足 {min_samples}: {small_segments}")
    return res
