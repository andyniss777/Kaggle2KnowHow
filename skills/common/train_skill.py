"""SKILL_META
name: train_eval
desc: LGB CV 训练 + KS/AUC 评估 + 评分卡分数转换
input:
  context: { df, label_col, feature_cols }
  config:  { lgb_params, cv_folds, score_min, score_max, direction }
output:
  context: { cvbooster, pred_scores, eval_detail }
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn import metrics
from sklearn.preprocessing import QuantileTransformer
from typing import Optional


def ks_auc_eval(df: pd.DataFrame, label: str, score_name: str,
                corr: str = 'neg') -> pd.DataFrame:
    """计算 KS / AUC

    Args:
        df: 含 label 和预测分数的数据
        label: label 列名
        score_name: 预测分数列名
        corr: 'neg'=分数越低风险越高, 'pos'=分数越高风险越高

    Returns:
        DataFrame: [ks, auc]
    """
    if corr == 'neg':
        fpr, tpr, _ = metrics.roc_curve(df[label], -df[score_name])
    else:
        fpr, tpr, _ = metrics.roc_curve(df[label], df[score_name])
    ks = max(tpr - fpr)
    auc0 = metrics.auc(fpr, tpr)
    return pd.DataFrame({'ks': [ks], 'auc': [auc0]})


def _default_params() -> dict:
    """LGB 生产默认参数"""
    return {
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'metric': 'auc',
        'num_leaves': 7,
        'max_depth': 3,
        'learning_rate': 0.02,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'min_data_in_leaf': 50,
        'verbosity': -1,
        'seed': 42,
    }


def scorecard_transform(pred_values: np.ndarray,
                        score_min: int = 300,
                        score_max: int = 850,
                        direction: str = 'neg') -> np.ndarray:
    """概率预测 → 标准评分卡分数 (300-850)

    Args:
        pred_values: 模型预测概率 (n,)
        score_min: 最低分
        score_max: 最高分
        direction: 'neg'=分数越低风险越高（信贷评分惯例）

    Returns:
        评分卡分数, 截断到 [score_min, score_max]
    """
    qt = QuantileTransformer(output_distribution='normal')
    score_norm = qt.fit_transform(pred_values.reshape(-1, 1)).flatten()
    if direction == 'neg':
        score_norm *= -1

    c = 2.32 - (-2.32)
    a = (score_max - score_min) / c
    b = score_min - a * (-2.32)
    scores = a * score_norm + b
    return np.clip(scores, score_min, score_max).astype(int)


def run(context: dict, config: Optional[dict] = None) -> dict:
    """LGB CV 训练 + 评估 + 分数转换

    context 需包含:
        df: pd.DataFrame — 含 label 和全部特征
        label_col: str — label 列名
        feature_cols: list — 特征列名列表

    config 可选字段:
        lgb_params: dict — 合并到默认参数
        cv_folds: int — CV 折数, 默认 5
        score_min: int — 最低分, 默认 300
        score_max: int — 最高分, 默认 850
        direction: str — 方向, 默认 'neg'
        eval_seg_col: str — 若指定, 按此字段逐客群评估

    Returns:
        context 追加:
            cvbooster: lgb.CVBooster
            pred_scores: np.ndarray — 评分卡分数
            eval_detail: pd.DataFrame — KS/AUC 明细
    """
    config = config or {}
    df = context['df']
    label_col = context['label_col']
    feature_cols = context['feature_cols']

    params = _default_params()
    params.update(config.get('lgb_params', {}))
    cv_folds = config.get('cv_folds', 5)

    X = df[feature_cols]
    y = df[label_col]

    cv_results = lgb.cv(
        params,
        lgb.Dataset(X, y),
        num_boost_round=500,
        nfold=cv_folds,
        stratified=True,
        early_stopping_rounds=150,
        return_cvbooster=True,
        verbose_eval=False,
    )
    cvbooster = cv_results['cvbooster']

    # 所有 fold 预测均值
    fold_preds = np.column_stack([fold.predict(X) for fold in cvbooster.boosters])
    pred_proba = fold_preds.mean(axis=1)

    # 分数转换
    pred_scores = scorecard_transform(
        pred_proba,
        score_min=config.get('score_min', 300),
        score_max=config.get('score_max', 850),
        direction=config.get('direction', 'neg'),
    )

    # 评估
    df_eval = df.copy()
    df_eval['_pred_score'] = pred_scores
    seg_col = config.get('eval_seg_col')

    if seg_col and seg_col in df_eval.columns:
        eval_records = []
        for seg in df_eval[seg_col].unique():
            sub = df_eval[df_eval[seg_col] == seg]
            if len(sub) < 2000:
                continue
            result = ks_auc_eval(sub, label_col, '_pred_score')
            eval_records.append({
                seg_col: seg,
                'ks': result['ks'].iloc[0],
                'auc': result['auc'].iloc[0],
            })
        eval_detail = pd.DataFrame(eval_records)
    else:
        eval_detail = ks_auc_eval(df_eval, label_col, '_pred_score')

    context['cvbooster'] = cvbooster
    context['pred_scores'] = pred_scores
    context['eval_detail'] = eval_detail
    return context


if __name__ == '__main__':
    # 自测：用随机数据验证流程可运行
    np.random.seed(42)
    n = 5000
    demo_df = pd.DataFrame({
        'fea1': np.random.randn(n),
        'fea2': np.random.randn(n),
        'fea3': np.random.randn(n),
        'label': (np.random.rand(n) < 0.1).astype(int),
        'seg': np.random.choice(['A', 'B', 'C'], n),
    })

    ctx = run({
        'df': demo_df,
        'label_col': 'label',
        'feature_cols': ['fea1', 'fea2', 'fea3'],
    }, config={
        'cv_folds': 3,
        'eval_seg_col': 'seg',
    })

    print("✅ train_skill 自测通过")
    print(f"  pred_scores: {ctx['pred_scores'][:5]} ... (mean={ctx['pred_scores'].mean():.0f})")
    print(f"  eval_detail:\n{ctx['eval_detail']}")
