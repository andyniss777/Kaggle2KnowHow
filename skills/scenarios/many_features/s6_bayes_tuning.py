"""多特征调参：贝叶斯参数精调

基于 s5 的 gain 结果筛选特征（gain >= 50），
对 num_leaves / max_depth / lambda_l2 / feature_fraction 做贝叶斯调参。

约束：num_leaves < 2^max_depth

输出:
  1. 控制台日志：每轮参数组合 + 50 轮一输出训练过程
  2. HTML 报告：每参数组合在各 user_type 下的逐月 AUC 矩阵
  3. 每个 trial 的模型 PKL + 全量预测结果缓存
  4. 最佳模型保存

用法:
    调参: nohup python3 -u skills/scenarios/many_features/s6_bayes_tuning.py &
    重做报告: python3 skills/scenarios/many_features/s6_bayes_tuning.py --rebuild
"""

import os
import sys
import warnings
import json
from datetime import datetime

import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
import joblib
from sklearn import metrics

warnings.filterwarnings('ignore')

# ── 路径 ──────────────────────────────────────────────
DATA_PATH = "reference/多个特征建模数据/merge_data_test"

_PROJECT = os.environ.get('PROJECT_NAME', 'default')
_REPORT_DIR = f"report/{_PROJECT}"

GAIN_CSV = os.path.join(_REPORT_DIR, "tuning_step1_feature_importance_1000round.csv")
PSI_DETAIL_PATH = os.path.join(_REPORT_DIR, "psi_detail.csv")
OUT_DIR = _REPORT_DIR
os.makedirs(OUT_DIR, exist_ok=True)

# ── 调参空间 ──────────────────────────────────────────
NUM_LEAVES_OPTIONS = list(range(7, 16))       # 7~15
MAX_DEPTH_OPTIONS = [3, 4]
LAMBDA_L2_OPTIONS = list(range(0, 20, 5))     # 0,5,10,15
FEATURE_FRACTION_OPTIONS = [0.6, 0.7, 0.8, 0.9]

N_TRIALS = 60          # 贝叶斯搜索轮数
NUM_BOOST_ROUND = 600
EARLY_STOPPING_ROUNDS = 150

# ── PSI 筛选参数（复用尝试3策略）────────────────────
PSI_THRESHOLD = 0.15
PSI_MIN_UT = 3

# ── 基础参数（各 trial 共享）──────────────────────────
BASE_PARAMS = {
    'boosting_type': 'gbdt',
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.02,
    'min_data_in_leaf': 50,
    'bagging_fraction': 0.8,
    'lambda_l2': 5,
    'nthread': 32,
    'verbosity': -1,
}


def load_high_psi_features():
    detail = pd.read_csv(PSI_DETAIL_PATH)
    pairs = detail[['var', 'cus', 'mon1', 'mon2', 'psi']].drop_duplicates()
    high = pairs[pairs['psi'] > PSI_THRESHOLD]
    ut_count = high.groupby('var')['cus'].nunique()
    flagged = ut_count[ut_count >= PSI_MIN_UT].index.tolist()
    return set(flagged)


def param_code(params):
    """参数组合 → 短编码, e.g. L7_D3_L2_0_F6"""
    return (f"L{params['num_leaves']}_D{params['max_depth']}"
            f"_L2{params['lambda_l2']}_F{int(params['feature_fraction']*10)}")


def ks_auc_eval_auto(df, label, score_name):
    """自动判断正负相关方向后计算 AUC/KS"""
    if len(df) < 500 or df[label].nunique() < 2:
        return None, None
    corr_val = df[[label, score_name]].corr(method='spearman').iloc[0, 1]
    if corr_val >= 0:
        fpr, tpr, _ = metrics.roc_curve(df[label], df[score_name])
    else:
        fpr, tpr, _ = metrics.roc_curve(df[label], -df[score_name])
    ks = round(max(tpr - fpr), 4)
    auc_val = round(metrics.auc(fpr, tpr), 4)
    return ks, auc_val


def eval_per_cus_mon(df, pred_col='pred', label_col='label'):
    """按 (user_type, mon) 计算 AUC"""
    rows = []
    for cus in df['user_type'].unique():
        for mon in sorted(df[df['user_type'] == cus]['mon'].unique()):
            sub = df[(df['user_type'] == cus) & (df['mon'] == mon)]
            if len(sub) < 2000 or sub[label_col].nunique() < 2:
                continue
            ks, auc_val = ks_auc_eval_auto(sub, label_col, pred_col)
            if auc_val is not None:
                rows.append({'user_type': cus, 'mon': mon, 'auc': auc_val, 'ks': ks, 'n': len(sub)})
    return pd.DataFrame(rows)


def _heatmap_color(val, vmin=0.5, vmax=0.8):
    """AUC 值 → 热力色"""
    if pd.isna(val) or val == 0:
        return "background-color:#000000;color:#f1f1f1"
    ratio = (val - vmin) / (vmax - vmin)
    ratio = max(0, min(1, ratio))
    if ratio < 0.25:
        r, g, b = 255, int(255 - ratio * 4 * 60), 204
    elif ratio < 0.5:
        r, g, b = 255, int(255 - (ratio - 0.25) * 4 * 100), 204
    elif ratio < 0.75:
        r, g, b = 255, int(200 - (ratio - 0.5) * 4 * 100), 150
    else:
        r, g, b = 255, int(100 - (ratio - 0.75) * 4 * 100), 50
    r, g, b = max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))
    text_color = "#f1f1f1" if ratio > 0.6 else "#000000"
    return f"background-color:#{r:02x}{g:02x}{b:02x};color:{text_color}"


# ── HTML 报告生成 ─────────────────────────────────────

def _avg_cus_auc(trial, cus_list):
    vals = [trial.get(f'cus_auc_{c}', np.nan) for c in cus_list]
    vals = [v for v in vals if not pd.isna(v)]
    return np.mean(vals) if vals else 0

def build_html(all_trials, cus_list, all_mons, ts, fea_count):
    """生成完整 HTML 报告

    结构:
      1. 结论先行: Top 3 参数组合卡片
      2. 完整参数组合汇总对比表
      3. 逐月 AUC 矩阵（匹配 best_model_compare.html 格式）
      4. 页码信息
    """
    # 按各客群平均 OOT AUC 降序排列，相同参数编码去重（保留首次出现 = 该组合最优表现）
    sorted_all = sorted(all_trials, key=lambda t: _avg_cus_auc(t, cus_list), reverse=True)
    seen_codes = set()
    sorted_trials = []
    for t in sorted_all:
        if t['code'] not in seen_codes:
            seen_codes.add(t['code'])
            sorted_trials.append(t)
    top3 = sorted_trials[:3]
    total_rows = len(sorted_trials) * len(cus_list)

    lines = []
    lines.append('<!DOCTYPE html><html><head><meta charset="utf-8">')
    lines.append('<title>贝叶斯调参结果</title><style>')
    lines.append("""
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #f0f4f8; color: #2d3748; font-size: 14px; padding: 24px; }
.container { max-width: 1440px; margin: 0 auto; position: relative; }
h1 { font-size: 26px; font-weight: 800; color: #1a365d; margin-bottom: 4px; }
h2 { font-size: 18px; font-weight: 700; color: #2d3748; margin: 28px 0 12px; }
.section { background: #fff; border-radius: 12px; padding: 20px 24px;
           margin-bottom: 16px; box-shadow: 0 1px 4px rgba(0,0,0,.07); }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th { background: #edf2f7; padding: 5px 8px; border-bottom: 2px solid #cbd5e0;
     font-weight: 700; white-space: nowrap; text-align: center; }
td { padding: 4px 8px; border-bottom: 1px solid #edf2f7; text-align: center; white-space: nowrap; }
tr:hover { background: #f7fafc; }
.table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
.table-wrap table { min-width: max-content; }
.heatmap-table { font-size: 11px; }
.heatmap-table th, .heatmap-table td { padding: 4px 6px; border: 1px solid #e2e8f0;
                                        min-width: 52px; font-size: 10px; text-align: center; }
.heatmap-table th { background: #edf2f7; font-weight: 700; }

/* Top 3 结论卡片 */
.top3-section { background: linear-gradient(135deg, #1a365d, #2b6cb0); border-radius: 12px;
                padding: 20px 24px; margin-bottom: 16px;
                box-shadow: 0 4px 12px rgba(26,54,93,.3); }
.top3-section h2 { color: #fff; margin: 0 0 4px; }
.top3-section p { color: #bee3f8; font-size: 13px; margin-bottom: 14px; }
.top3-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.top3-card { background: rgba(255,255,255,.95); border-radius: 10px; padding: 14px 16px; }
.top3-rank { font-size: 11px; font-weight: 700; color: #2b6cb0; margin-bottom: 2px; }
.top3-code { font-size: 16px; font-weight: 800; color: #1a365d; }
.top3-auc { font-size: 22px; font-weight: 800; color: #e53e3e; margin: 4px 0; }
.top3-detail { font-size: 11px; color: #4a5568; line-height: 1.5; }

/* 页码 */
.page-info { text-align: center; color: #a0aec0; font-size: 12px;
             padding: 20px 0 10px; border-top: 1px solid #e2e8f0; margin-top: 30px; }
@media print { .page-break { page-break-before: always; } }
""")
    lines.append('</style></head><body><div class="container">')
    lines.append(f'<h1>贝叶斯调参结果</h1>')
    lines.append(f'<p style="color:#718096;margin-bottom:20px;font-size:13px;">'
                 f'生成时间: {ts} | 特征数: {fea_count}（gain≥50筛选后）'
                 f' | 搜索轮数: {len(all_trials)} | 客群: {len(cus_list)} 个</p>')

    # ════════════════════════════════════════════
    # 1. 结论先行：Top 3 参数组合
    # ════════════════════════════════════════════
    lines.append('<div class="top3-section">')
    lines.append('<h2>🏆 结论先行：Top 3 参数组合</h2>')
    lines.append('<p>按各客群平均 OOT AUC 排序</p>')
    lines.append('<div class="top3-grid">')
    medals = ['🥇', '🥈', '🥉']
    for rank, trial in enumerate(top3, 1):
        avg_auc = _avg_cus_auc(trial, cus_list)
        lines.append(f'<div class="top3-card">')
        lines.append(f'<div class="top3-rank">{medals[rank-1]} Top {rank}</div>')
        lines.append(f'<div class="top3-code">{trial["code"]}</div>')
        lines.append(f'<div class="top3-auc">{avg_auc:.4f}</div>')
        lines.append(f'<div class="top3-detail">')
        for cus in cus_list:
            v = trial.get(f'cus_auc_{cus}', np.nan)
            lines.append(f'{cus}: {v:.4f}<br>' if not pd.isna(v) else f'{cus}: -<br>')
        lines.append(f'Best Iter: {trial["best_iter"]} | Train AUC: {trial["train_auc"]:.4f}')
        lines.append('</div></div>')
    lines.append('</div></div>')

    # ════════════════════════════════════════════
    # 2. 完整参数组合汇总对比表
    # ════════════════════════════════════════════
    lines.append('<h2>完整参数组合汇总对比</h2>')
    lines.append('<div class="section"><div class="table-wrap"><table>')
    lines.append('<tr><th>#</th><th>参数组合</th><th>Best Iter</th><th>Train AUC</th><th>整体 OOT AUC</th>')
    for cus in cus_list:
        lines.append(f'<th>{cus}</th>')
    lines.append('<th>avg_auc</th></tr>')

    for i, trial in enumerate(sorted_trials, 1):
        avg_auc = _avg_cus_auc(trial, cus_list)
        code_display = trial['code']
        if i <= 3:
            code_display += f' {medals[i-1]}'
        lines.append(f'<tr><td>{i}</td><td><b>{code_display}</b></td>'
                     f'<td>{trial["best_iter"]}</td>'
                     f'<td>{trial["train_auc"]:.4f}</td>'
                     f'<td><b>{trial["overall_auc"]:.4f}</b></td>')
        for cus in cus_list:
            v = trial.get(f'cus_auc_{cus}', np.nan)
            lines.append(f'<td>{v:.4f}</td>' if not pd.isna(v) else '<td>-</td>')
        lines.append(f'<td><b>{avg_auc:.4f}</b></td></tr>')

    lines.append('</table></div></div>')

    # ════════════════════════════════════════════
    # 3. 逐月 AUC 矩阵
    # ════════════════════════════════════════════
    lines.append('<h2>逐月 AUC 矩阵</h2>')
    lines.append('<div class="section"><div class="table-wrap">')
    lines.append('<table class="heatmap-table">')
    lines.append('<tr><th>user_type</th><th>params</th><th>train</th><th>oot</th>')
    for m in all_mons:
        lines.append(f'<th>{m}-01</th>')
    lines.append('</tr>')

    for trial in sorted_trials:
        code = trial['code']
        train_auc = trial['train_auc']
        overall_auc = trial['overall_auc']
        for cus in cus_list:
            lines.append(f'<tr><td><b>{cus}</b></td><td>{code}</td>'
                         f'<td>{train_auc:.4f}</td>'
                         f'<td>{overall_auc:.4f}</td>')
            for m in all_mons:
                key = f'cus_mon_{cus}_{m}'
                val = trial.get(key, np.nan)
                if not pd.isna(val):
                    style = _heatmap_color(val)
                    lines.append(f'<td style="{style}">{val:.4f}</td>')
                else:
                    lines.append('<td style="background:#000;color:#f1f1f1;">-</td>')
            lines.append('</tr>')

    lines.append('</table></div></div>')

    # ════════════════════════════════════════════
    # 4. 页码
    # ════════════════════════════════════════════
    lines.append('<div class="page-info">'
                 f'第 1 页 / 共 1 页 | {len(sorted_trials)} 个参数组合 × '
                 f'{len(cus_list)} 个客群 = {total_rows} 行数据'
                 '</div>')

    lines.append('</div></body></html>')
    return '\n'.join(lines)


# ── 主流程 ────────────────────────────────────────────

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
    print(f"[{ts}] ===== s6: 贝叶斯参数精调 =====")

    # ── 1. 加载数据 ──
    print("\n[1/6] 加载数据...")
    df = pd.read_parquet(DATA_PATH)
    all_feas = [c for c in df.columns if c.startswith("R340")]
    print(f"  Shape: {df.shape}, 全量特征: {len(all_feas)}")

    # ── 2. 尝试3特征筛选（去高PSI） ──
    print("\n[2/6] 尝试3_去高PSI 特征筛选...")
    high_psi_set = load_high_psi_features()
    feas_no_psi = [f for f in all_feas if f not in high_psi_set]
    print(f"  去高 PSI 后: {len(feas_no_psi)} 个特征")

    # ── 3. Gain 筛选 ──
    print("\n[3/6] Gain 筛选（gain >= 50）...")
    gain_df = pd.read_csv(GAIN_CSV)
    high_gain_feas = set(gain_df[gain_df['gain'] >= 50]['feature'].tolist())
    fea_cols = [f for f in feas_no_psi if f in high_gain_feas]
    # 确保所有筛选后的特征在数据中存在
    fea_cols = [f for f in fea_cols if f in df.columns]
    print(f"  Gain >= 50: {len(fea_cols)} 个特征进入调参")

    # ── 4. 数据划分 ──
    print("\n[4/6] 数据划分...")
    if 'tag' not in df.columns:
        print("  [错误] 缺少 tag 列")
        return
    df_train = df[df['tag'] == 'train'].copy()
    df_oot = df[df['tag'] == 'oot'].copy()
    print(f"  Train: {len(df_train)}, OOT: {len(df_oot)}")
    cus_list = sorted(df['user_type'].unique())
    all_mons = sorted(df['mon'].unique())

    dtrain = lgb.Dataset(df_train[fea_cols], df_train['label'])
    doot = lgb.Dataset(df_oot[fea_cols], df_oot['label'])

    # ── 5. 贝叶斯调参 ──
    print(f"\n[5/6] 贝叶斯调参 ({N_TRIALS} 轮)...")
    print(f"  搜索空间: num_leaves∈{NUM_LEAVES_OPTIONS}, max_depth∈{MAX_DEPTH_OPTIONS}, "
          f"lambda_l2∈{LAMBDA_L2_OPTIONS}, feature_fraction∈{FEATURE_FRACTION_OPTIONS}")
    print(f"  约束: num_leaves < 2^max_depth")

    all_trials = []

    def objective(trial):
        num_leaves = trial.suggest_int('num_leaves', NUM_LEAVES_OPTIONS[0], NUM_LEAVES_OPTIONS[-1])
        max_depth = trial.suggest_categorical('max_depth', MAX_DEPTH_OPTIONS)
        # 约束：num_leaves < 2^max_depth
        if num_leaves >= (1 << max_depth):
            raise optuna.TrialPruned(f"num_leaves={num_leaves} >= 2^{max_depth}={1<<max_depth}")

        lambda_l2 = trial.suggest_categorical('lambda_l2', LAMBDA_L2_OPTIONS)
        feature_fraction = trial.suggest_categorical('feature_fraction', FEATURE_FRACTION_OPTIONS)

        params = BASE_PARAMS.copy()
        params.update({
            'num_leaves': num_leaves,
            'max_depth': max_depth,
            'lambda_l2': lambda_l2,
            'feature_fraction': feature_fraction,
        })

        code = param_code(params)
        print(f"\n  ▶ Trial {trial.number}: {code}")
        print(f"    params: num_leaves={num_leaves}, max_depth={max_depth}, "
              f"lambda_l2={lambda_l2}, feature_fraction={feature_fraction}")

        t0 = datetime.now()
        model = lgb.train(
            params, dtrain,
            num_boost_round=NUM_BOOST_ROUND,
            valid_sets=[dtrain, doot],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS)],
        )
        elapsed = (datetime.now() - t0).total_seconds()

        best_iter = model.best_iteration

        # Train AUC
        df_train_pred = df_train.copy()
        df_train_pred['_pred'] = model.predict(df_train[fea_cols])
        _, train_auc = ks_auc_eval_auto(df_train_pred, 'label', '_pred')

        # 整体 OOT
        df_oot_pred = df_oot.copy()
        df_oot_pred['_pred'] = model.predict(df_oot[fea_cols])
        _, overall_auc = ks_auc_eval_auto(df_oot_pred, 'label', '_pred')

        # 各客群 OOT AUC
        cus_aucs = {}
        for cus in cus_list:
            sub = df_oot_pred[df_oot_pred['user_type'] == cus]
            if len(sub) >= 2000 and sub['label'].nunique() == 2:
                _, auc_val = ks_auc_eval_auto(sub, 'label', '_pred')
                cus_aucs[cus] = auc_val

        # 全量样本逐月 AUC
        df_full = df.copy()
        df_full['pred'] = model.predict(df[fea_cols])
        cm = eval_per_cus_mon(df_full)
        cus_mon_map = {}
        for _, row in cm.iterrows():
            cus_mon_map[f"cus_mon_{row['user_type']}_{row['mon']}"] = row['auc']

        # 存储
        trial_data = {
            'trial_id': trial.number,
            'code': code,
            'num_leaves': num_leaves,
            'max_depth': max_depth,
            'lambda_l2': lambda_l2,
            'feature_fraction': feature_fraction,
            'best_iter': best_iter,
            'train_auc': train_auc,
            'overall_auc': overall_auc,
            'elapsed': round(elapsed, 1),
        }
        for cus, v in cus_aucs.items():
            trial_data[f'cus_auc_{cus}'] = v
        trial_data.update(cus_mon_map)
        all_trials.append(trial_data)

        # 保存 trial 模型 PKL
        trial_pkl = os.path.join(OUT_DIR, f"trial_{trial.number}_{code}.pkl")
        joblib.dump(model, trial_pkl)

        cus_str = ' | '.join([f"{k}={v:.4f}" for k, v in cus_aucs.items()])
        print(f"    [{elapsed:.0f}s] Train AUC={train_auc:.4f}, 整体 OOT AUC={overall_auc:.4f}")
        print(f"    各客群: {cus_str}")

        return overall_auc

    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=N_TRIALS)

    # ── 6. 输出结果 ──
    print(f"\n{'='*60}")
    print(f"  [6/6] 调参完成")
    print(f"{'='*60}")

    best = study.best_trial
    best_params = best.params
    print(f"\n  最佳参数: {param_code(best_params)}")
    print(f"    num_leaves={best_params['num_leaves']}, max_depth={best_params['max_depth']}, "
          f"lambda_l2={best_params['lambda_l2']}, feature_fraction={best_params['feature_fraction']}")
    print(f"    整体 OOT AUC = {best.value:.4f}")

    # Top5（去重后）
    print(f"\n  Top-5 参数组合（去重后）:")
    seen_codes = set()
    unique_sorted = []
    for t in sorted(all_trials, key=lambda x: x['overall_auc'], reverse=True):
        if t['code'] not in seen_codes:
            seen_codes.add(t['code'])
            unique_sorted.append(t)
    for i, t in enumerate(unique_sorted[:5], 1):
        print(f"    {i}. {t['code']}: AUC={t['overall_auc']:.4f}, "
              f"train={t['train_auc']:.4f}, best_iter={t['best_iter']}")

    # ── HTML 报告 ──
    html = build_html(all_trials, cus_list, all_mons,
                      datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                      len(fea_cols))
    html_path = os.path.join(OUT_DIR, "tuning_bayes_report.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"\n  HTML 报告: {html_path}")

    # ── CSV 明细 ──
    csv_path = os.path.join(OUT_DIR, "tuning_bayes_detail.csv")
    detail_df = pd.DataFrame(all_trials)
    detail_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  CSV 明细: {csv_path}")

    # ── 元数据 JSON（供 --rebuild 使用）──
    meta = {'cus_list': cus_list, 'all_mons': all_mons, 'fea_count': len(fea_cols)}
    meta_path = os.path.join(OUT_DIR, "tuning_bayes_meta.json")
    with open(meta_path, 'w') as f:
        json.dump(meta, f)
    print(f"  元数据: {meta_path}")

    # ── 保存最佳模型 ──
    print(f"\n  训练最佳模型并保存...")
    best_params_full = BASE_PARAMS.copy()
    for k, v in best_params.items():
        best_params_full[k] = v
    dtrain_full = lgb.Dataset(df_train[fea_cols], df_train['label'])
    doot_full = lgb.Dataset(df_oot[fea_cols], df_oot['label'])
    best_model = lgb.train(
        best_params_full, dtrain_full,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dtrain_full, doot_full],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS)],
    )
    model_path = os.path.join(OUT_DIR, "tuning_best_model.pkl")
    joblib.dump(best_model, model_path)
    print(f"  最佳模型已保存: {model_path}")

    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 调参完成")


def rebuild_report():
    """从缓存重新生成 HTML 报告，无需重新训练模型"""
    print("===== 从缓存重建 HTML 报告 =====")

    meta_path = os.path.join(OUT_DIR, "tuning_bayes_meta.json")
    csv_path = os.path.join(OUT_DIR, "tuning_bayes_detail.csv")

    if not os.path.exists(csv_path):
        print(f"[错误] 未找到缓存: {csv_path}")
        return
    if not os.path.exists(meta_path):
        print(f"[错误] 未找到元数据: {meta_path}")
        return

    with open(meta_path, 'r') as f:
        meta = json.load(f)
    cus_list = meta['cus_list']
    all_mons = meta['all_mons']
    fea_count = meta.get('fea_count', '?')

    detail_df = pd.read_csv(csv_path)
    # 转回 dict 列表，NaN → np.nan
    all_trials = []
    for _, row in detail_df.iterrows():
        d = row.dropna().to_dict()
        # 数值列恢复类型
        for col in ['trial_id', 'best_iter', 'num_leaves', 'max_depth',
                     'lambda_l2', 'elapsed']:
            if col in d:
                d[col] = int(d[col])
        for col in ['train_auc', 'overall_auc']:
            if col in d:
                d[col] = float(d[col])
        # cus_auc_* 和 cus_mon_* 恢复 float
        for k in list(d.keys()):
            if k.startswith('cus_'):
                d[k] = float(d[k])
        all_trials.append(d)

    html = build_html(all_trials, cus_list, all_mons,
                      datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                      fea_count)
    html_path = os.path.join(OUT_DIR, "tuning_bayes_report.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"HTML 报告已重新生成: {html_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == '--rebuild':
        rebuild_report()
    else:
        main()
