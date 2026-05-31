"""LGB Trainer Skill — 模型训练

复用你的 s2_cus_model_compare.py 中的训练逻辑
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn import metrics
from typing import Tuple


def ks_auc_eval(df: pd.DataFrame, corr: str, label: str,
                score_name: str) -> Tuple[float, float]:
    """计算 KS 和 AUC（复用 s2_cus_model_compare.py 中的函数）

    Args:
        df: 数据
        corr: 'pos' 或 'neg'，预测值与标签的正/负相关方向
        label: 标签列名
        score_name: 预测得分列名

    Returns:
        (ks, auc)
    """
    if corr == "neg":
        fpr, tpr, _ = metrics.roc_curve(df[label], -df[score_name])
    else:
        fpr, tpr, _ = metrics.roc_curve(df[label], df[score_name])

    ks = np.round(max(tpr - fpr), 4)
    auc_val = np.round(metrics.auc(fpr, tpr), 4)
    return ks, auc_val


def run_lgb_train(train_df: pd.DataFrame, oot_df: pd.DataFrame,
                  features: list, label: str,
                  modeling_config: dict,
                  ) -> Tuple[object, float, float, float, float]:
    """训练 LGB 模型

    Args:
        train_df: 训练集
        oot_df: 验证集（OOT）
        features: 特征列表
        label: 标签列名
        modeling_config: 建模配置（含 params, num_boost_round, early_stopping_rounds, tuning）

    Returns:
        (model, train_ks, train_auc, oot_ks, oot_auc)
    """
    dtrain = lgb.Dataset(train_df[features], train_df[label])
    doot = lgb.Dataset(oot_df[features], oot_df[label])

    params = modeling_config.get("params", {}).copy()
    params.setdefault("boosting_type", "gbdt")
    params.setdefault("objective", "binary")
    params.setdefault("metric", "auc")
    params.setdefault("num_leaves", 7)
    params.setdefault("max_depth", 3)
    params.setdefault("learning_rate", 0.02)
    params.setdefault("feature_fraction", 0.9)
    params.setdefault("bagging_fraction", 0.8)
    params.setdefault("nthread", 24)

    num_boost_round = modeling_config.get("num_boost_round", 200)
    early_stopping = modeling_config.get("early_stopping_rounds", 30)

    # 可选调参
    if modeling_config.get("tuning", False):
        best_params = _tune_lgb(train_df, oot_df, features, label,
                                modeling_config.get("tuning_params", {}))
        params.update(best_params)
        print(f"  [调参结果] 最优参数: {best_params}")

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dtrain, doot],
        callbacks=[
            lgb.early_stopping(early_stopping),
            lgb.log_evaluation(period=50),
        ],
    )

    # 评估
    train_pred = model.predict(train_df[model.feature_name()])
    oot_pred = model.predict(oot_df[model.feature_name()])

    train_df = train_df.copy()
    oot_df = oot_df.copy()
    train_df["_pred"] = train_pred
    oot_df["_pred"] = oot_pred

    train_ks, train_auc = ks_auc_eval(train_df, "pos", label, "_pred")
    oot_ks, oot_auc = ks_auc_eval(oot_df, "pos", label, "_pred")

    return model, train_ks, train_auc, oot_ks, oot_auc


def run_lgb_train_segment(df: pd.DataFrame, features: list, label: str,
                          segment_col: str, tag_col: str,
                          modeling_config: dict,
                          ) -> pd.DataFrame:
    """分客群分别训练 LGB（复用 s2_cus_model_compare.py 中的逻辑）

    Returns:
        DataFrame: [segment, tag, ks, auc]
    """
    results = []
    segments = df[segment_col].unique()

    for seg in segments:
        seg_df = df[df[segment_col] == seg]
        if seg_df.shape[0] < 10000:
            continue

        train_df = seg_df[seg_df[tag_col].str.contains("train|test", na=False)]
        oot_df = seg_df[seg_df[tag_col] == "oot"]

        if len(train_df) < 1000 or len(oot_df) < 100:
            continue

        try:
            model, train_ks, train_auc, oot_ks, oot_auc = run_lgb_train(
                train_df, oot_df, features, label, modeling_config,
            )
            results.append({"segment": seg, "tag": "train",
                            "ks": train_ks, "auc": train_auc})
            results.append({"segment": seg, "tag": "oot",
                            "ks": oot_ks, "auc": oot_auc})
        except Exception as e:
            print(f"  [跳过] 客群 {seg} 建模失败: {e}")

    return pd.DataFrame(results)


# ========================================================================
# 环节一：逐客群参数搜索
# ========================================================================

def _eval_one_param_set(train_df: pd.DataFrame, oot_df: pd.DataFrame,
                        features: list, label: str,
                        params: dict, num_boost_round: int,
                        early_stopping_rounds: int) -> dict:
    """用一组参数训练并评估，返回完整的效果指标"""
    dtrain = lgb.Dataset(train_df[features], train_df[label])
    doot = lgb.Dataset(oot_df[features], oot_df[label])

    model = lgb.train(
        params, dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dtrain, doot],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds),
            lgb.log_evaluation(0),
        ],
    )

    train_pred = model.predict(train_df[model.feature_name()])
    oot_pred = model.predict(oot_df[model.feature_name()])

    t_df = train_df.copy()
    o_df = oot_df.copy()
    t_df["_p"] = train_pred
    o_df["_p"] = oot_pred

    train_ks, train_auc = ks_auc_eval(t_df, "pos", label, "_p")
    oot_ks, oot_auc = ks_auc_eval(o_df, "pos", label, "_p")
    gap = round(abs(train_auc - oot_auc), 6)
    best_iter = model.best_iteration

    return {
        "train_ks": train_ks, "train_auc": train_auc,
        "oot_ks": oot_ks, "oot_auc": oot_auc,
        "gap": gap, "best_iteration": best_iter,
    }


def _build_param_grid(search_space: dict, max_combinations: int = 50,
                      fixed_combo: dict = None) -> list:
    """从 search_space 构建参数组合列表，过多时随机采样

    Args:
        search_space: 搜索空间 {param: [values]}
        max_combinations: 最大组合数
        fixed_combo: 始终包含在搜索中的固定组合（如默认参数）

    Returns:
        list of dict: 参数组合列表
    """
    keys = list(search_space.keys())
    values = list(search_space.values())

    total = 1
    for v in values:
        total *= len(v)
    total = max(total, 1)

    # 生成候选组合
    if total <= max_combinations:
        from itertools import product
        combos = list(product(*values))
    else:
        import random
        combos = []
        seen = set()
        for _ in range(max_combinations):
            while True:
                combo = tuple(random.choice(v) for v in values)
                if combo not in seen:
                    seen.add(combo)
                    combos.append(combo)
                    break

    result = [dict(zip(keys, c)) for c in combos]

    # 始终包含固定组合（去重）
    if fixed_combo:
        fixed = {k: fixed_combo.get(k) for k in keys}
        result = [fixed] + [r for r in result if r != fixed]

    return result


def run_phase1_tuning(train_df: pd.DataFrame, oot_df: pd.DataFrame,
                      features: list, label: str,
                      base_params: dict,
                      search_space: dict,
                      num_boost_round: int = 300,
                      early_stopping_rounds: int = 50,
                      gap_weight: float = 0.5,
                      max_combinations: int = 50,
                      segment_name: str = None,
                      default_params: dict = None,
                      ) -> tuple:
    """环节一：对单个客群做参数搜索

    Args:
        train_df: 训练集
        oot_df: OOT 验证集
        features: 特征列表
        label: 标签列
        base_params: 固定参数（不参与搜索）
        search_space: 搜索空间 {param_name: [values...]}
        num_boost_round: 最大迭代轮数
        early_stopping_rounds: early stopping 轮数
        gap_weight: gap 惩罚权重 (0=只看 OOT AUC, 1=同等权重)
        max_combinations: 最大尝试组合数
        segment_name: 客群名称（用于打印）
        default_params: 默认参数组合（始终包含在搜索中）

    Returns:
        (best_params, results_df)
    """
    param_combos = _build_param_grid(search_space, max_combinations,
                                      fixed_combo=default_params)
    seg_label = segment_name or ""

    print(f"\n  [{seg_label}] 参数搜索: {len(param_combos)} 种组合")
    n_skip = 0
    records = []

    for i, combo in enumerate(param_combos):
        params = base_params.copy()
        params.update(combo)

        try:
            metrics_dict = _eval_one_param_set(
                train_df, oot_df, features, label,
                params, num_boost_round, early_stopping_rounds,
            )
            score = round(metrics_dict["oot_auc"] - gap_weight * metrics_dict["gap"], 6)
            records.append({**combo, **metrics_dict, "_score": score})
        except Exception as e:
            n_skip += 1
            if n_skip <= 3:
                print(f"      组合失败: {e}")
            continue

        # 进度打印（每 20 组）
        if (i + 1) % 20 == 0 or i == len(param_combos) - 1:
            best_sofar = max(records, key=lambda r: r["_score"]) if records else {}
            best_auc = best_sofar.get("oot_auc", 0)
            best_gap = best_sofar.get("gap", 0)
            print(f"    [{i+1}/{len(param_combos)}]  当前最佳: "
                  f"OOT AUC={best_auc:.4f}  gap={best_gap:.4f}  score={best_sofar.get('_score', 0):.4f}")

    if not records:
        print(f"    [{seg_label}] 所有组合均失败，跳过")
        return {}, pd.DataFrame()

    results_df = pd.DataFrame(records)
    best_idx = results_df["_score"].idxmax()
    best_params_row = results_df.loc[best_idx]

    # 提取最佳参数（只保留 search_space 中的 key）
    best_params = {k: best_params_row[k] for k in search_space.keys()}

    print(f"\n  [{seg_label}] 最优参数:")
    for k, v in best_params.items():
        print(f"      {k}: {v}")
    print(f"    → OOT AUC={best_params_row['oot_auc']:.4f}  "
          f"gap={best_params_row['gap']:.4f}  "
          f"score={best_params_row['_score']:.4f}")

    if n_skip > 0:
        print(f"    [{seg_label}] {n_skip} 组因错误跳过")

    results_df = results_df.sort_values("_score", ascending=False).reset_index(drop=True)
    return best_params, results_df


# ========================================================================
# 环节二：lgb.cv 定版模型
# ========================================================================

def run_phase2_cv(df: pd.DataFrame, features: list, label: str,
                  params: dict, num_boost_round: int,
                  nfold: int = 5, stratified: bool = True,
                  early_stopping_rounds: int = 50,
                  segment_name: str = None,
                  ) -> tuple:
    """环节二：对单个客群训练 lgb.cv 定版模型

    复用 jinrui_v5_define.py 中的 lgb.cv 逻辑:
    - 在 segment 全部数据上做 nfold CV
    - return_cvbooster=True 返回所有 fold 的 booster
    - 最终预测 = nfold 均值

    Args:
        df: 客群全量数据
        features: 特征列表
        label: 标签列
        params: 模型参数（含环节一搜索到的最优值）
        num_boost_round: 最大迭代轮数
        nfold: CV 折数
        stratified: 分层采样
        early_stopping_rounds: early stopping
        segment_name: 客群名称

    Returns:
        (cvbooster, feature_importance_df, pred)
    """
    seg_label = segment_name or ""
    X = df[features].reset_index(drop=True)
    y = df[label].reset_index(drop=True)

    print(f"\n  [{seg_label}] lgb.cv 定版训练 (nfold={nfold})...")

    cv_results = lgb.cv(
        params,
        lgb.Dataset(X, y),
        num_boost_round=num_boost_round,
        nfold=nfold,
        stratified=stratified,
        shuffle=True,
        callbacks=[
            lgb.early_stopping(early_stopping_rounds),
            lgb.log_evaluation(period=100),
        ],
        return_cvbooster=True,
    )

    cvbooster = cv_results["cvbooster"]
    feature_name = cvbooster.feature_name()[0]

    # 特征重要性（nfold 均值）
    fi_mean = np.mean(cvbooster.feature_importance(importance_type="gain"), axis=0)
    df_fea = pd.DataFrame({
        "feature": feature_name,
        "gain": fi_mean,
    }).sort_values("gain", ascending=False).reset_index(drop=True)

    # 预测值 = nfold 均值
    pred = np.mean(cvbooster.predict(df[feature_name]), axis=0)

    best_iter_mean = np.mean([
        b.best_iteration for b in cvbooster.boosters
    ])
    print(f"    CV 最佳迭代(均值): {best_iter_mean:.0f}")
    print(f"    特征数: {len(df_fea)}")
    print(f"    Top 5 特征:")
    for _, row in df_fea.head(5).iterrows():
        print(f"      {row['feature']:20s}  gain={row['gain']:.2f}")

    return cvbooster, df_fea, pred
