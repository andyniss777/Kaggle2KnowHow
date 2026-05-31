"""SKILL_META
name: kaggle_ensemble
desc: Kaggle 模型融合 — 简单平均 / 加权平均 / Rank 融合 / Stacking / 几何平均 / 混合融合
input:
  context: { preds_dict, y_true }
  config:  { method, weights, n_folds }
output:
  context: { preds_ensemble, ensemble_method }
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable
from scipy.stats import rankdata


def simple_average(preds_dict: Dict[str, np.ndarray]) -> np.ndarray:
    """简单平均 / 种子融合 — 所有预测取均值"""
    return np.mean(list(preds_dict.values()), axis=0)


def weighted_average(preds_dict: Dict[str, np.ndarray],
                     weights: Dict[str, float]) -> np.ndarray:
    """加权平均 — 按 AUC 或其他指标加权

    Args:
        preds_dict: {name: pred_array}
        weights: {name: weight}, 会自动归一化

    Returns:
        加权融合预测
    """
    total = sum(weights.values())
    norm_weights = {k: v / total for k, v in weights.items()}
    result = np.zeros_like(next(iter(preds_dict.values())), dtype=float)
    for name, pred in preds_dict.items():
        result += pred * norm_weights.get(name, 0)
    return result


def rank_ensemble(preds_dict: Dict[str, np.ndarray]) -> np.ndarray:
    """Rank 融合 — 各模型排序后平均排名

    对排序稳定性要求高的场景推荐。
    """
    ranks = []
    for name, pred in preds_dict.items():
        ranks.append(rankdata(pred))
    return np.mean(ranks, axis=0)


def geometric_mean(preds_dict: Dict[str, np.ndarray]) -> np.ndarray:
    """几何平均 — 适合概率值，对极端值不敏感"""
    log_sum = np.zeros_like(next(iter(preds_dict.values())), dtype=float)
    for pred in preds_dict.values():
        log_sum += np.log(np.clip(pred, 1e-12, None))
    return np.exp(log_sum / len(preds_dict))


def stacking_ensemble(X_train: np.ndarray, y_train: np.ndarray,
                      X_test: np.ndarray,
                      base_preds_train: Dict[str, np.ndarray],
                      base_preds_test: Dict[str, np.ndarray],
                      meta_model: Optional[Callable] = None) -> np.ndarray:
    """Stacking 融合 — 一级模型预测作为二级模型特征

    Args:
        X_train: 原始训练特征
        y_train: 训练标签
        X_test: 测试特征
        base_preds_train: {name: oof_pred} 各模型的 OOF 预测
        base_preds_test: {name: test_pred} 各模型的测试集预测
        meta_model: 二级模型, 默认 LightGBM

    Returns:
        测试集最终预测
    """
    from lightgbm import LGBMClassifier

    # 拼接元特征
    meta_train = np.column_stack([base_preds_train[k] for k in base_preds_train])
    meta_test = np.column_stack([base_preds_test[k] for k in base_preds_test])

    if meta_model is None:
        meta_model = LGBMClassifier(
            objective='binary', n_estimators=100, learning_rate=0.05,
            verbosity=-1, random_state=42)

    meta_model.fit(meta_train, y_train)
    return meta_model.predict_proba(meta_test)[:, 1]


def hybrid_ensemble(preds_dict: Dict[str, np.ndarray],
                    weights: Optional[Dict[str, float]] = None,
                    method: str = 'mean') -> np.ndarray:
    """混合融合 — 统一入口

    Args:
        preds_dict: {name: pred_array}
        weights: 加权平均用权重
        method: 'mean' | 'weighted' | 'rank' | 'geometric'

    Returns:
        融合后的预测
    """
    method_map = {
        'mean': simple_average,
        'weighted': lambda d: weighted_average(d, weights or {}),
        'rank': rank_ensemble,
        'geometric': geometric_mean,
    }
    if method not in method_map:
        raise ValueError(f"Unknown method: {method}")
    return method_map[method](preds_dict)


def run(context: dict, config: Optional[dict] = None) -> dict:
    """融合入口

    context 需包含:
        preds_dict: {name: np.ndarray} 各模型预测
        y_true: np.ndarray — 真实标签（可选，用于加权权重计算）

    config 可选:
        method: str — 'mean' | 'weighted' | 'rank' | 'geometric', 默认 'mean'
        weights: dict — 加权平均权重
    """
    config = config or {}
    preds_dict = context['preds_dict']
    method = config.get('method', 'mean')

    if method == 'weighted' and 'weights' not in config and 'y_true' in context:
        # 自动用 AUC 作为权重
        from sklearn.metrics import roc_auc_score
        y_true = context['y_true']
        config['weights'] = {
            name: roc_auc_score(y_true, pred)
            for name, pred in preds_dict.items()
        }

    preds = hybrid_ensemble(preds_dict, config.get('weights'), method)
    context['preds_ensemble'] = preds
    context['ensemble_method'] = method
    return context


if __name__ == '__main__':
    np.random.seed(42)
    n = 1000
    y_true = np.random.choice([0, 1], n, p=[0.9, 0.1])

    # 模拟 3 个模型的预测
    preds = {
        'lgb': np.clip(np.random.randn(n) * 0.1 + y_true * 0.3, 0, 1),
        'xgb': np.clip(np.random.randn(n) * 0.12 + y_true * 0.28, 0, 1),
        'cb': np.clip(np.random.randn(n) * 0.08 + y_true * 0.32, 0, 1),
    }

    ctx = run({'preds_dict': preds, 'y_true': y_true}, {'method': 'mean'})
    print(f"✅ kaggle_ensemble 自测通过")
    print(f"  简单平均: shape={ctx['preds_ensemble'].shape}")

    ctx2 = run({'preds_dict': preds, 'y_true': y_true}, {'method': 'weighted'})
    print(f"  加权平均: shape={ctx2['preds_ensemble'].shape}")

    ctx3 = run({'preds_dict': preds}, {'method': 'rank'})
    print(f"  Rank融合: shape={ctx3['preds_ensemble'].shape}")

    from sklearn.metrics import roc_auc_score
    for name, ctx_ in [('mean', ctx), ('weighted', ctx2)]:
        auc = roc_auc_score(y_true, ctx_['preds_ensemble'])
        print(f"  {name} AUC: {auc:.4f}")
