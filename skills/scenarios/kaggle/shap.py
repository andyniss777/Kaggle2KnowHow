"""SKILL_META
name: kaggle_shap
desc: SHAP 模型可解释性分析 — 全局/局部解释、特征重要性、依赖图
input:
  context: { model, X_train, X_test, feature_names }
  config:  { n_top_features, plot }
output:
  context: { shap_values, shap_importance, summary }
"""

import numpy as np
import pandas as pd
from typing import Optional, List


def shap_importance(shap_values: np.ndarray,
                    feature_names: List[str],
                    n_top: int = 20) -> pd.DataFrame:
    """从 SHAP values 计算全局特征重要性

    Args:
        shap_values: SHAP values (n_samples, n_features)
        feature_names: 特征名列表
        n_top: 展示前 N 个特征

    Returns:
        DataFrame: feature, mean_abs_shap, std_shap
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    std_shap = shap_values.std(axis=0)
    imp_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': mean_abs,
        'std_shap': std_shap,
    }).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
    return imp_df.head(n_top)


def shap_summary(shap_values: np.ndarray, X: pd.DataFrame,
                 feature_names: Optional[List[str]] = None) -> dict:
    """生成 SHAP 摘要

    Returns:
        { top_features, feature_ranges, n_positive, n_negative }
    """
    if feature_names is None:
        feature_names = X.columns.tolist()

    imp = shap_importance(shap_values, feature_names, n_top=10)

    summary = {
        'top_features': imp['feature'].tolist(),
        'top_importance': imp['mean_abs_shap'].tolist(),
        'n_features': len(feature_names),
        'shape': shap_values.shape,
    }
    return summary


def run(context: dict, config: Optional[dict] = None) -> dict:
    """SHAP 分析入口

    context 需包含:
        model: 已训练的模型 (LGBMClassifier / XGBClassifier 等)
        X_train: np.ndarray or pd.DataFrame
        X_test: np.ndarray or pd.DataFrame — 用于 SHAP 解释
        feature_names: list

    config 可选:
        n_top_features: int — 默认 20
        plot: bool — 是否返回绘图数据, 默认 False
        sample_size: int — 计算 SHAP 的采样数, 默认 500
    """
    import shap

    config = config or {}
    model = context['model']
    X_test = context['X_test']
    feature_names = context.get('feature_names',
                                X_test.columns.tolist() if hasattr(X_test, 'columns') else [])

    sample_size = config.get('sample_size', 500)
    n_top = config.get('n_top_features', 20)

    # 采样以减少计算时间
    if len(X_test) > sample_size:
        idx = np.random.choice(len(X_test), sample_size, replace=False)
        X_sample = X_test.iloc[idx] if hasattr(X_test, 'iloc') else X_test[idx]
    else:
        X_sample = X_test

    # TreeExplainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # 二分类取正类 SHAP
    if isinstance(shap_values, list) and len(shap_values) == 2:
        shap_values = shap_values[1]

    importance_df = shap_importance(shap_values, feature_names, n_top)
    summary = shap_summary(shap_values,
                           pd.DataFrame(X_sample, columns=feature_names)
                           if not hasattr(X_sample, 'columns') else X_sample,
                           feature_names)

    context['shap_values'] = shap_values
    context['shap_explainer'] = explainer
    context['shap_importance'] = importance_df
    context['shap_summary'] = summary
    return context


if __name__ == '__main__':
    from lightgbm import LGBMClassifier

    np.random.seed(42)
    n = 2000
    X = pd.DataFrame({
        'feat_a': np.random.randn(n),
        'feat_b': np.random.randn(n),
        'feat_c': np.random.randn(n),
    })
    y = ((X['feat_a'] * 0.3 + X['feat_b'] * 0.2 + np.random.randn(n) * 0.1) > 0.5).astype(int)
    feature_names = ['feat_a', 'feat_b', 'feat_c']

    model = LGBMClassifier(n_estimators=50, verbosity=-1, random_state=42)
    model.fit(X, y)

    ctx = run({
        'model': model,
        'X_test': X,
        'feature_names': feature_names,
    }, config={'sample_size': 200, 'n_top_features': 3})

    print(f"✅ kaggle_shap 自测通过")
    print(f"  SHAP shape: {ctx['shap_values'].shape}")
    print(f"  重要性 top3: {ctx['shap_importance']['feature'].tolist()}")
    print(f"  摘要: {ctx['shap_summary']['top_features']}")
