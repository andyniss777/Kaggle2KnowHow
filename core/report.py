"""报告生成模块"""

import pandas as pd
from typing import Optional


def eda_report(df_detect: pd.DataFrame, save_path: Optional[str] = None) -> pd.DataFrame:
    """将 toad.detect() 结果格式化为报告"""
    report = df_detect.copy()
    # 解析缺失率百分比
    if "missing" in report.columns:
        report["missing_pct"] = report["missing"].apply(
            lambda x: float(str(x).split("%")[0]) if "%" in str(x) else 0.0
        )
    if save_path:
        report.to_csv(save_path, index=False)
    return report


def iv_report(iv_df: pd.DataFrame, save_path: Optional[str] = None) -> pd.DataFrame:
    """IV 排序报告"""
    report = iv_df.sort_values("iv", ascending=False).reset_index(drop=True)
    report["level"] = report["iv"].apply(_iv_level)
    if save_path:
        report.to_csv(save_path, index=False)
    return report


def _iv_level(iv: float) -> str:
    if iv < 0.02:
        return "无预测力"
    elif iv < 0.1:
        return "弱"
    elif iv < 0.3:
        return "中等"
    elif iv < 0.5:
        return "强"
    else:
        return "极强（可疑）"


def psi_report(psi_df: pd.DataFrame, max_psi: float = 0.1,
               save_path: Optional[str] = None) -> pd.DataFrame:
    """PSI 稳定性报告"""
    report = psi_df.copy()
    report["stable"] = report["psi"] <= max_psi
    if save_path:
        report.to_csv(save_path, index=False)
    return report


def segment_eval_report(eval_df: pd.DataFrame,
                        save_path: Optional[str] = None) -> pd.DataFrame:
    """分客群效果对比报告"""
    if save_path:
        eval_df.to_csv(save_path, index=False)
    return eval_df


def feature_importance_report(model, features: list,
                              save_path: Optional[str] = None) -> pd.DataFrame:
    """特征重要性报告（gain + split）"""
    df = pd.DataFrame({
        "feature": features,
        "gain": model.feature_importance(importance_type="gain"),
        "split": model.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False).reset_index(drop=True)
    if save_path:
        df.to_csv(save_path, index=False)
    return df
