"""多特征调参：过拟合参数提取 feature_importance

先用偏大的 num_leaves(16)+max_depth(4) 让特征充分表达，
基于 feature_importance(gain) 输出分位数分布，保留 pkl。

后续步骤：根据 gain 分布决定特征筛选阈值，进入精细调参。

用法:
    nohup python3 -u skills/scenarios/many_features/tuning.py &
"""

import os
import warnings
import joblib
from datetime import datetime

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn import metrics

warnings.filterwarnings('ignore')

# ── 路径 ──────────────────────────────────────────────
DATA_PATH = "reference/多个特征建模数据/merge_data_test"

_PROJECT = os.environ.get('PROJECT_NAME', 'default')
_REPORT_DIR = f"report/{_PROJECT}"

PSI_DETAIL_PATH = os.path.join(_REPORT_DIR, "psi_detail.csv")
OUT_DIR = _REPORT_DIR
os.makedirs(OUT_DIR, exist_ok=True)

# ── 过拟合参数（第一步：让特征充分表达）───────────────
OVERFIT_PARAMS = {
    'boosting_type': 'gbdt',
    'objective': 'binary',
    'metric': 'auc',
    'num_leaves': 16,
    'max_depth': 4,
    'learning_rate': 0.02,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'min_data_in_leaf': 50,
    'lambda_l2': 5,
    'nthread': 32,
    'verbosity': -1,
}

NUM_BOOST_ROUND = 1000
EARLY_STOPPING_ROUNDS = 150

# ── PSI 筛选参数（复用尝试3策略）────────────────────
PSI_THRESHOLD = 0.15
PSI_MIN_UT = 3


def load_high_psi_features():
    detail = pd.read_csv(PSI_DETAIL_PATH)
    pairs = detail[['var', 'cus', 'mon1', 'mon2', 'psi']].drop_duplicates()
    high = pairs[pairs['psi'] > PSI_THRESHOLD]
    ut_count = high.groupby('var')['cus'].nunique()
    flagged = ut_count[ut_count >= PSI_MIN_UT].index.tolist()
    return set(flagged)


def main():
    # ── 日志：独立运行或 pipeline 都输出到日志文件 ──
    import sys
    _log_name = os.path.splitext(os.path.basename(__file__))[0] + ".log"
    _log_path = os.path.join(OUT_DIR, _log_name)
    os.makedirs(OUT_DIR, exist_ok=True)
    _lf = open(_log_path, "a", encoding="utf-8")
    class _Tee:
        def __init__(self, *f): self.f = f
        def write(self, d):
            for h in self.f: h.write(d)
        def flush(self):
            for h in self.f: h.flush()
    sys.stdout = _Tee(sys.stdout, _lf)
    sys.stderr = _Tee(sys.stderr, _lf)

    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{ts}] ===== s5: 过拟合参数提取 feature_importance =====")

    # ── 1. 加载数据 ──
    print("\n[1/5] 加载数据...")
    df = pd.read_parquet(DATA_PATH)
    all_feas = [c for c in df.columns if c.startswith("R340")]
    print(f"  Shape: {df.shape}, 全量特征: {len(all_feas)}")

    # ── 2. 尝试3特征筛选（去高PSI） ──
    print("\n[2/5] 尝试3_去高PSI 特征筛选...")
    high_psi_set = load_high_psi_features()
    fea_cols = [f for f in all_feas if f not in high_psi_set]
    print(f"  高 PSI 特征（覆盖>={PSI_MIN_UT}客群）: {len(high_psi_set)} 个")
    print(f"  进入建模特征: {len(fea_cols)} 个")

    # ── 3. 划分 train/oot ──
    print("\n[3/5] 数据划分...")
    if 'tag' not in df.columns:
        print("  [错误] 数据缺少 tag 列，无法划分 train/oot")
        return
    df_train = df[df['tag'] == 'train'].copy()
    df_oot = df[df['tag'] == 'oot'].copy()
    print(f"  Train: {len(df_train)}, OOT: {len(df_oot)}")

    # ── 4. 训练（过拟合参数） ──
    print("\n[4/5] 训练（过拟合参数）...")
    print(f"  参数: num_leaves=16, max_depth=4, lr=0.02")
    print(f"  特征数: {len(fea_cols)}, 早停: {EARLY_STOPPING_ROUNDS}轮")

    dtrain = lgb.Dataset(df_train[fea_cols], df_train['label'])
    doot = lgb.Dataset(df_oot[fea_cols], df_oot['label'])

    t0 = datetime.now()
    model = lgb.train(
        OVERFIT_PARAMS, dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dtrain, doot],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS)],
    )
    elapsed = (datetime.now() - t0).total_seconds()
    best_iter = model.best_iteration
    print(f"  训练完成 [{elapsed:.0f}s], best_iteration={best_iter}")

    # ── 5. 评估 ──
    print("\n  ── 各客群 OOT AUC ──")
    df_oot_pred = df_oot.copy()
    df_oot_pred['pred'] = model.predict(df_oot[fea_cols])

    oot_results = []
    for cus in sorted(df_oot_pred['user_type'].unique()):
        sub = df_oot_pred[df_oot_pred['user_type'] == cus]
        if len(sub) < 2000 or sub['label'].nunique() < 2:
            continue
        fpr, tpr, _ = metrics.roc_curve(sub['label'], sub['pred'])
        auc_val = metrics.auc(fpr, tpr)
        ks_val = max(tpr - fpr)
        oot_results.append({'user_type': cus, 'oot_auc': round(auc_val, 4), 'oot_ks': round(ks_val, 4)})
        print(f"    {cus}: AUC={auc_val:.4f}, KS={ks_val:.4f}")

    # 整体 OOT
    fpr_all, tpr_all, _ = metrics.roc_curve(df_oot_pred['label'], df_oot_pred['pred'])
    overall_auc = metrics.auc(fpr_all, tpr_all)
    overall_ks = max(tpr_all - fpr_all)
    print(f"  ───────")
    print(f"  整体 OOT: AUC={overall_auc:.4f}, KS={overall_ks:.4f}")

    # ── 6. Feature Importance ──
    print("\n[5/5] Feature Importance（gain）分析...")
    importance_df = pd.DataFrame({
        'feature': fea_cols,
        'gain': model.feature_importance(importance_type='gain'),
    }).sort_values('gain', ascending=False).reset_index(drop=True)

    # 分位数输出
    percentiles = np.arange(0, 1.1, 0.1)
    p_values = importance_df['gain'].quantile(percentiles).values
    print(f"\n  Gain describe (percentiles {list(percentiles)}):")
    print(f"  {'perc':>8}  {'gain':>12}")
    print(f"  {'─'*22}")
    for p, v in zip(percentiles, p_values):
        print(f"  {p*100:>6.0f}%  {v:>12.2f}")
    print(f"\n  统计摘要:")
    print(f"    mean     = {importance_df['gain'].mean():.2f}")
    print(f"    std      = {importance_df['gain'].std():.2f}")
    print(f"    min      = {importance_df['gain'].min():.2f}")
    print(f"    max      = {importance_df['gain'].max():.2f}")
    print(f"    #zero    = {(importance_df['gain'] == 0).sum()} / {len(importance_df)}")

    # 输出 CSV
    csv_path = os.path.join(OUT_DIR, f"tuning_step1_feature_importance_{NUM_BOOST_ROUND}round.csv")
    importance_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n  Feature Importance CSV: {csv_path}")

    # ── 7. 保存模型 ──
    model_path = os.path.join(OUT_DIR, f"tuning_step1_overfit_{NUM_BOOST_ROUND}round.pkl")
    joblib.dump(model, model_path)
    print(f"  模型已保存: {model_path}")

    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 调参第一步完成")


if __name__ == "__main__":
    main()
