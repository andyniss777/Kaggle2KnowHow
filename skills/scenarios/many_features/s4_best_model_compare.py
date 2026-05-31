"""最优特征集（尝试3）的总体 vs 分客群单独建模对比

先用尝试3_去高PSI 的特征集，然后：
  1. 总体建模：全量 train → 全量 OOT，记录各客群 OOT AUC
  2. 各客群单独建模：样本量 > 3w 的客群各自独立建模→该客群 OOT AUC
  3. 指标1：对比 6 个模型在全量 OOT 上的 AUC（哪个模型最优）
  4. 指标2：每个客群下，总体模型 vs 单独模型的 OOT AUC 差异

输出:
  1. 控制台对比
  2. CSV 明细
  3. HTML 报告（含逐月 AUC 热力矩阵 + 对比表）
  4. metric2 结果表（匹配 reference/model_report.xlsx 多特征建模尝试 demo）

用法:
    nohup python3 -u skills/scenarios/many_features/best_model_compare.py &
"""

import os
import sys
import warnings
import joblib
from datetime import datetime

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn import metrics

warnings.filterwarnings('ignore')

# ── 路径 ──────────────────────────────────────────────
DATA_PATH = os.environ.get("DATA_PATH", "reference/多个特征建模数据/merge_data_test")

_PROJECT = os.environ.get('PROJECT_NAME', 'default')
_REPORT_DIR = f"report/{_PROJECT}"

PSI_DETAIL_PATH = os.path.join(_REPORT_DIR, "psi_detail.csv")
OUT_DIR = _REPORT_DIR
os.makedirs(OUT_DIR, exist_ok=True)

# ── 参数 ──────────────────────────────────────────────
PSI_THRESHOLD = 0.15
PSI_MIN_UT = 3
MIN_CUS_SAMPLES = 30000

LGB_PARAMS = {
    'boosting_type': 'gbdt',
    'objective': 'binary',
    'metric': 'auc',
    'num_leaves': 7,
    'max_depth': 3,
    'learning_rate': 0.02,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'min_data_in_leaf': 50,
    'lambda_l2': 5,
    'nthread': 32,
    'verbosity': -1,
}

NUM_BOOST_ROUND = 600
EARLY_STOPPING_ROUNDS = 150


# ── 工具函数 ──────────────────────────────────────────

def ks_auc_eval_df(df, label, score_name, corr='pos'):
    if len(df) < 500 or df[label].nunique() < 2:
        return None, None
    if corr == 'neg':
        fpr, tpr, _ = metrics.roc_curve(df[label], -df[score_name])
    else:
        fpr, tpr, _ = metrics.roc_curve(df[label], df[score_name])
    ks = round(max(tpr - fpr), 4)
    auc_val = round(metrics.auc(fpr, tpr), 4)
    return ks, auc_val


def ks_auc_eval_auto(df, label, score_name):
    """自动判断正负相关方向后计算 AUC/KS（解决跨客群预测方向翻转）"""
    if len(df) < 500 or df[label].nunique() < 2:
        return None, None
    corr_val = df[[label, score_name]].corr(method='spearman').iloc[0, 1]
    return ks_auc_eval_df(df, label, score_name, corr='pos' if corr_val >= 0 else 'neg')


def load_data():
    df = pd.read_parquet(DATA_PATH)
    fea_cols = [c for c in df.columns if c.startswith("R340")]
    print(f"  Shape: {df.shape}, 特征数: {len(fea_cols)}")

    # 划分 train/oot
    if 'tag' not in df.columns:
        print("  未找到 tag 列，使用 train_oot_skill 自动划分...")
        from skills.common import train_oot_skill
        ctx = train_oot_skill.run(
            {'df': df, 'seg_col': 'user_type', 'mon_col': 'mon'},
            config={'min_samples': 2000, 'oot_min_ratio': 0.1},
        )
        df = ctx['df']
    else:
        print(f"  使用已有 tag 列: train={(df['tag']=='train').sum()}, oot={(df['tag']=='oot').sum()}")

    return df, fea_cols


def load_high_psi_features():
    detail = pd.read_csv(PSI_DETAIL_PATH)
    pairs = detail[['var', 'cus', 'mon1', 'mon2', 'psi']].drop_duplicates()
    high = pairs[pairs['psi'] > PSI_THRESHOLD]
    ut_count = high.groupby('var')['cus'].nunique()
    flagged = ut_count[ut_count >= PSI_MIN_UT].index.tolist()
    return set(flagged)


def train_lgb(df_train, df_val, fea_cols):
    dtrain = lgb.Dataset(df_train[fea_cols], df_train['label'])
    dval = lgb.Dataset(df_val[fea_cols], df_val['label'])
    model = lgb.train(
        LGB_PARAMS, dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dtrain, dval],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS)],
    )
    # 训练集 AUC
    df_train['_pred'] = model.predict(df_train[fea_cols])
    _, train_auc = ks_auc_eval_auto(df_train, 'label', '_pred')
    return {
        'model': model,
        'best_iteration': model.best_iteration,
        'train_auc': train_auc,
    }


def load_or_train(model_name, df_train, df_val, fea_cols):
    """优先加载已有 PKL，否则重新训练并保存"""
    model_path = os.path.join(OUT_DIR, f"{model_name}.pkl")
    if os.path.exists(model_path):
        print(f"  加载已有模型: {model_path}")
        model = joblib.load(model_path)
        df_t = df_train.copy()
        df_t['_pred'] = model.predict(df_train[fea_cols])
        _, train_auc = ks_auc_eval_auto(df_t, 'label', '_pred')
        print(f"  加载完成, best_iter={model.best_iteration}, Train AUC={train_auc:.4f}")
        return {
            'model': model,
            'best_iteration': model.best_iteration,
            'train_auc': train_auc,
        }
    else:
        result = train_lgb(df_train, df_val, fea_cols)
        model_path = os.path.join(OUT_DIR, f"{model_name}.pkl")
        joblib.dump(result['model'], model_path)
        print(f"  模型已保存: {model_path}")
        return result


def eval_per_cus_mon(df, pred_col='pred', label_col='label'):
    """按 (user_type, mon) 计算 AUC，最小样本 2000"""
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


# ── HTML 报告 ─────────────────────────────────────────

def _heatmap_color(val, vmin=0.5, vmax=0.8):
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


def build_html(overall_results, cus_results, metric1_df, metric2_df,
               cus_mon_result_overall, cus_mon_results_cus, cus_list,
               fea_count, ts, oot_mons=None):
    """生成完整 HTML 报告"""
    lines = []
    lines.append('<!DOCTYPE html><html><head><meta charset="utf-8">')
    lines.append('<title>总体 vs 分客群建模对比</title><style>')
    lines.append("""
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #f0f4f8; color: #2d3748; font-size: 14px; padding: 24px; }
.container { max-width: 1440px; margin: 0 auto; }
h1 { font-size: 26px; font-weight: 800; color: #1a365d; margin-bottom: 4px; }
h2 { font-size: 18px; font-weight: 700; color: #2d3748; margin: 28px 0 12px; }
h3 { font-size: 15px; font-weight: 700; color: #2d3748; margin: 16px 0 10px; }
.section { background: #fff; border-radius: 12px; padding: 20px 24px;
           margin-bottom: 16px; box-shadow: 0 1px 4px rgba(0,0,0,.07); }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { background: #edf2f7; padding: 7px 10px; text-align: left;
     border-bottom: 2px solid #cbd5e0; font-weight: 700; }
td { padding: 5px 10px; border-bottom: 1px solid #edf2f7; text-align: center; }
tr:hover { background: #f7fafc; }
.table-wrap { overflow-x: auto; }
.table-wrap table { min-width: max-content; }
.heatmap-table { border-collapse:collapse; font-size:11px; }
.heatmap-table th, .heatmap-table td { padding:5px 8px; border:1px solid #e2e8f0; text-align:center; min-width:58px; }
.heatmap-table th { background:#edf2f7; font-weight:700; }
.badge-good { display:inline-block; padding:2px 8px; border-radius:10px;
              font-size:12px; font-weight:600; background:#c6f6d5; color:#276749; }
.badge-bad  { display:inline-block; padding:2px 8px; border-radius:10px;
              font-size:12px; font-weight:600; background:#fed7d7; color:#c53030; }
""")
    lines.append('</style></head><body><div class="container">')
    lines.append(f'<h1>总体 vs 分客群建模对比</h1>')
    lines.append(f'<p style="color:#718096;margin-bottom:20px;font-size:13px;">'
                 f'生成时间: {ts} | 特征数: {fea_count} （尝试3_去高PSI）'
                 f' | 客群: {len(cus_list)} 个</p>')

    # ── 指标1: 各模型在全量 OOT 上的 AUC ──
    lines.append('<h2>指标1：各模型在全量 OOT 的表现</h2><div class="section"><div class="table-wrap"><table>')
    lines.append('<tr><th>模型</th><th>训练范围</th><th>早停轮数</th><th>Train AUC</th><th>整体 OOT AUC</th><th>整体 OOT KS</th>')
    for cus in cus_list:
        lines.append(f'<th>{cus}</th>')
    lines.append('</tr>')

    # 总体模型第一行
    row0 = overall_results[overall_results['model_type'] == '总体模型'].iloc[0]
    lines.append(f'<tr><td><strong>总体模型</strong></td><td>全量数据</td>'
                 f'<td>{row0["best_iter"]}</td><td>{row0["train_auc"]:.4f}</td>'
                 f'<td><strong>{row0["oot_auc"]:.4f}</strong></td>'
                 f'<td><strong>{row0["oot_ks"]:.4f}</strong></td>')
    for cus in cus_list:
        val = row0.get(f'oot_auc_{cus}', np.nan)
        lines.append(f'<td>{val:.4f}</td>' if not pd.isna(val) else '<td>-</td>')
    lines.append('</tr>')

    # 各客群模型
    for _, row in overall_results[overall_results['model_type'] != '总体模型'].iterrows():
        cus_name = row['model_type'].replace('单独模型_', '')
        lines.append(f'<tr><td>单独模型_{cus_name}</td><td>仅 {cus_name}</td>'
                     f'<td>{row["best_iter"]}</td><td>{row["train_auc"]:.4f}</td>'
                     f'<td>{row["oot_auc"]:.4f}</td><td>{row["oot_ks"]:.4f}</td>')
        for cus in cus_list:
            val = row.get(f'oot_auc_{cus}', np.nan)
            if not pd.isna(val):
                highlight = ' 🏆' if cus == cus_name else ''
                lines.append(f'<td>{val:.4f}{highlight}</td>')
            else:
                lines.append('<td>-</td>')
        lines.append('</tr>')

    lines.append('</table></div></div>')

    # ── 指标2: 每个客群 总体 vs 单独建模 ──
    lines.append('<h2>指标2：客群层面 总体 vs 单独建模对比</h2><div class="section"><div class="table-wrap"><table>')
    lines.append('<tr><th>客群</th><th>总体模型 OOT AUC</th>'
                 '<th>该客群单独建模 OOT AUC</th><th>Diff</th><th>结论</th></tr>')
    for _, row in metric2_df.iterrows():
        diff = row['diff']
        if diff > 0.01:
            badge = '<span class="badge-good">总体更优</span>'
        elif diff < -0.01:
            badge = '<span class="badge-bad">单独更优</span>'
        else:
            badge = '<span class="badge-good">差异不大</span>'
        lines.append(f'<tr><td><strong>{row["user_type"]}</strong></td>'
                     f'<td>{row["总体模型oot_auc"]:.4f}</td>'
                     f'<td>{row["该客群单独建模oot_auc"]:.4f}</td>'
                     f'<td>{diff:+.4f}</td><td>{badge}</td></tr>')
    lines.append('</table></div></div>')

    # ── 逐月 AUC 矩阵（平表，匹配 reference 格式） ──
    lines.append('<h2>逐月 AUC 矩阵</h2><div class="section"><div class="table-wrap"><table class="heatmap-table">')

    # 收集所有月份（从 OOT 全量数据，确保不缺月份）
    if oot_mons is not None:
        all_mons = sorted(oot_mons)
    else:
        all_mons = set()
        for m in cus_mon_result_overall['mon'].unique():
            all_mons.add(m)
        for cm in cus_mon_results_cus.values():
            for m in cm['mon'].unique():
                all_mons.add(m)
        all_mons = sorted(all_mons)

    def mon_fmt(m):
        # m 格式为 'YYYY-MM' 字符串，转为 'YYYY-MM-01'
        return f"{m}-01"


    # 表头
    lines.append('<tr><th>user_type</th><th>model_name</th><th>train</th><th>oot</th>')
    for m in all_mons:
        lines.append(f'<th>{mon_fmt(m)}</th>')
    lines.append('</tr>')

    # 总体模型行（每个客群一行）
    overall_row = metric1_df[metric1_df['model_type'] == '总体模型'].iloc[0]
    overall_train = overall_row['train_auc']

    for cus in cus_list:
        oot_val = overall_row.get(f'oot_auc_{cus}', np.nan)
        lines.append(f'<tr><td><strong>{cus}</strong></td><td>总体模型</td>'
                     f'<td>{overall_train:.4f}</td>'
                     f'<td>{oot_val:.4f}</td>')
        for m in all_mons:
            sub = cus_mon_result_overall[(cus_mon_result_overall['user_type'] == cus) & (cus_mon_result_overall['mon'] == m)]
            if not sub.empty:
                style = _heatmap_color(sub['auc'].iloc[0])
                lines.append(f'<td style="{style}">{sub["auc"].iloc[0]:.4f}</td>')
            else:
                lines.append('<td style="background:#000;color:#f1f1f1;">-</td>')
        lines.append('</tr>')

    # 各单独模型行（每个客群 × 每个单独模型）
    for cus in cus_list:
        for model_cus in sorted(cus_mon_results_cus.keys()):
            model_name = f'单独模型_{model_cus}'
            model_row = metric1_df[metric1_df['model_type'] == model_name]
            if model_row.empty:
                continue
            model_row = model_row.iloc[0]
            train_val = model_row['train_auc']
            oot_val = model_row.get(f'oot_auc_{cus}', np.nan)

            lines.append(f'<tr><td><strong>{cus}</strong></td><td>{model_name}</td>'
                         f'<td>{train_val:.4f}</td>'
                         f'<td>{oot_val:.4f}</td>')
            cm = cus_mon_results_cus[model_cus]
            for m in all_mons:
                sub = cm[(cm['user_type'] == cus) & (cm['mon'] == m)]
                if not sub.empty:
                    style = _heatmap_color(sub['auc'].iloc[0])
                    lines.append(f'<td style="{style}">{sub["auc"].iloc[0]:.4f}</td>')
                else:
                    lines.append('<td style="background:#000;color:#f1f1f1;">-</td>')
            lines.append('</tr>')

    lines.append('</table></div></div>')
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
    print(f"[{ts}] ===== s4: 总体 vs 分客群建模 =====")
    df, all_feas = load_data()

    # 从 s3 产出的 best_features.json 读取最优特征集
    best_json = os.path.join(OUT_DIR, "best_features.json")
    if os.path.exists(best_json):
        import json
        with open(best_json, "r") as f:
            best_info = json.load(f)
        fea_cols = best_info["features"]
        print(f"  从 best_features.json 加载: {best_info['strategy']} ({len(fea_cols)} 个特征)")
    else:
        high_psi_set = load_high_psi_features()
        fea_cols = [f for f in all_feas if f not in high_psi_set]
        print(f"  [回退] 尝试3_去高PSI: {len(fea_cols)} 个特征")

    # 确定独立建模的客群（样本量 > 3w）
    cus_counts = df['user_type'].value_counts()
    model_cus_list = sorted(cus_counts[cus_counts > MIN_CUS_SAMPLES].index.tolist())
    print(f"  独立建模客群 (>={MIN_CUS_SAMPLES}): {model_cus_list}")

    df_train = df[df['tag'] == 'train'].copy()
    df_oot = df[df['tag'] == 'oot'].copy()
    cus_list = sorted(df['user_type'].unique())
    oot_mons = sorted(df['mon'].unique())
    print(f"  全量月份: {oot_mons}")

    # ════════════════════════════════════════════
    # 1) 总体建模
    # ════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("  1) 总体建模")
    print(f"{'='*60}")
    print(f"  [开始] 总体建模 (train={len(df_train)}, oot={len(df_oot)})...")
    t0 = datetime.now()
    overall_result = load_or_train('总体模型', df_train, df_oot, fea_cols)
    model_overall = overall_result['model']
    overall_best_iter = overall_result['best_iteration']
    overall_train_auc = overall_result['train_auc']
    t_overall = (datetime.now() - t0).total_seconds()

    df_oot_overall = df_oot.copy()
    df_oot_overall['pred'] = model_overall.predict(df_oot[fea_cols])

    # 总体模型在全量 OOT 和各客群 OOT 的 AUC
    overall_oot_ks, overall_oot_auc = ks_auc_eval_auto(df_oot_overall, 'label', 'pred')
    overall_per_cus = {}
    for cus in cus_list:
        sub = df_oot_overall[df_oot_overall['user_type'] == cus]
        if len(sub) >= 2000 and sub['label'].nunique() == 2:
            ks, auc_val = ks_auc_eval_auto(sub, 'label', 'pred')
            overall_per_cus[cus] = {'auc': auc_val, 'ks': ks}
    print(f"  [{t_overall:.0f}s] 整体 OOT AUC={overall_oot_auc:.4f}, KS={overall_oot_ks:.4f}")
    for cus, v in overall_per_cus.items():
        print(f"    {cus}: AUC={v['auc']:.4f}")

    # 总体模型在全量样本上的逐月 AUC（每个模型在整体样本打分，分客群逐月算 AUC）
    df_full_overall = df.copy()
    df_full_overall['pred'] = model_overall.predict(df[fea_cols])
    cus_mon_overall = eval_per_cus_mon(df_full_overall)

    # ════════════════════════════════════════════
    # 2) 各客群单独建模
    # ════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("  2) 各客群单独建模")
    print(f"{'='*60}")

    cus_results = {}
    cus_mon_results = {}
    cus_oot_scores = {}
    cus_train_stats = {}

    from tqdm import tqdm
    for cus in tqdm(model_cus_list, desc="  各客群单独建模"):
        df_cus = df[df['user_type'] == cus].copy()
        df_cus_train = df_cus[df_cus['tag'] == 'train']
        df_cus_oot = df_cus[df_cus['tag'] == 'oot']

        if len(df_cus_train) < 2000 or df_cus_train['label'].nunique() < 2:
            print(f"  [跳过] {cus}: train={len(df_cus_train)}")
            continue
        if len(df_cus_oot) < 500 or df_cus_oot['label'].nunique() < 2:
            print(f"  [跳过] {cus}: oot={len(df_cus_oot)}")
            continue

        print(f"  [开始] {cus} 单独建模 (train={len(df_cus_train)}, oot={len(df_cus_oot)})...")
        t0 = datetime.now()
        cus_result = load_or_train(f'单独模型_{cus}', df_cus_train, df_cus_oot, fea_cols)
        model = cus_result['model']
        cus_best_iter = cus_result['best_iteration']
        cus_train_auc = cus_result['train_auc']
        t_cus = (datetime.now() - t0).total_seconds()

        # 该模型在自己 OOT 上的表现
        df_cus_oot_pred = df_cus_oot.copy()
        df_cus_oot_pred['pred'] = model.predict(df_cus_oot[fea_cols])
        cus_ks, cus_auc = ks_auc_eval_auto(df_cus_oot_pred, 'label', 'pred')
        cus_oot_scores[cus] = {'auc': cus_auc, 'ks': cus_ks}
        cus_train_stats[cus] = {'best_iter': cus_best_iter, 'train_auc': cus_train_auc}
        print(f"  [{t_cus:.0f}s] {cus}: OOT AUC={cus_auc:.4f}, KS={cus_ks:.4f}")

        # 该模型在全量样本上的逐客群表现（指标1）
        df_oot_scored = df_oot.copy()
        df_oot_scored['pred'] = model.predict(df_oot[fea_cols])
        cus_results[cus] = df_oot_scored

        # 逐月 AUC（在全量样本上打分）
        df_full_scored = df.copy()
        df_full_scored['pred'] = model.predict(df[fea_cols])
        cus_mon_results[cus] = eval_per_cus_mon(df_full_scored)

    # ════════════════════════════════════════════
    # 指标1: 各模型在全量 OOT 上的 AUC 对比
    # ════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("  指标1: 各模型在全量 OOT 的表现")
    print(f"{'='*60}")

    metric1_rows = []
    # 总体模型
    row_overall = {'model_type': '总体模型', 'train_range': '全量数据',
                   'best_iter': overall_best_iter, 'train_auc': overall_train_auc,
                   'oot_auc': overall_oot_auc, 'oot_ks': overall_oot_ks}
    for cus in cus_list:
        v = overall_per_cus.get(cus, {})
        row_overall[f'oot_auc_{cus}'] = v.get('auc', np.nan)
    metric1_rows.append(row_overall)

    for cus in model_cus_list:
        if cus not in cus_results:
            continue
        ts = cus_train_stats.get(cus, {})
        df_scored = cus_results[cus]
        row = {'model_type': f'单独模型_{cus}', 'train_range': f'仅 {cus}',
               'best_iter': ts.get('best_iter'), 'train_auc': ts.get('train_auc')}

        # 该模型训练时的 validation OOT AUC（自己客群的 OOT）
        cs = cus_oot_scores.get(cus, {})
        row['oot_auc'] = cs.get('auc', np.nan)
        row['oot_ks'] = cs.get('ks', np.nan)

        for cus2 in cus_list:
            sub = df_scored[df_scored['user_type'] == cus2]
            if len(sub) >= 2000 and sub['label'].nunique() == 2:
                _, a = ks_auc_eval_auto(sub, 'label', 'pred')
                row[f'oot_auc_{cus2}'] = a
            else:
                row[f'oot_auc_{cus2}'] = np.nan
        metric1_rows.append(row)

    metric1_df = pd.DataFrame(metric1_rows)
    print(metric1_df.round(4).to_string())

    # ════════════════════════════════════════════
    # 指标2: 每个客群 总体模型 vs 单独建模
    # ════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("  指标2: 客群层面 总体 vs 单独建模 OOT AUC")
    print(f"{'='*60}")

    metric2_rows = []
    for cus in model_cus_list:
        overall_auc = overall_per_cus.get(cus, {}).get('auc', np.nan)
        cus_auc = cus_oot_scores.get(cus, {}).get('auc', np.nan)
        if pd.notna(overall_auc) and pd.notna(cus_auc):
            diff = overall_auc - cus_auc
            metric2_rows.append({
                'user_type': cus,
                '总体模型oot_auc': overall_auc,
                '该客群单独建模oot_auc': cus_auc,
                'diff': round(diff, 4),
            })

    metric2_df = pd.DataFrame(metric2_rows)
    print(metric2_df.round(4).to_string())

    # ── 输出 CSV ──
    metric1_df.to_csv(os.path.join(OUT_DIR, "best_model_metric1.csv"), index=False, encoding='utf-8-sig')
    metric2_df.to_csv(os.path.join(OUT_DIR, "best_model_metric2.csv"), index=False, encoding='utf-8-sig')
    print(f"\n  指标1 CSV: {os.path.join(OUT_DIR, 'best_model_metric1.csv')}")
    print(f"  指标2 CSV: {os.path.join(OUT_DIR, 'best_model_metric2.csv')}")

    # ── 写入 Excel（匹配 reference 格式） ──
    xlsx_path = os.path.join(OUT_DIR, "best_model_compare.xlsx")
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        metric2_df.to_excel(writer, sheet_name='多特征建模尝试', index=False)
    print(f"  Excel: {xlsx_path}")

    # ── HTML 报告 ──
    html = build_html(
        metric1_df, cus_results, metric1_df, metric2_df,
        cus_mon_overall, cus_mon_results, cus_list,
        len(fea_cols), datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        oot_mons=oot_mons,
    )
    html_path = os.path.join(OUT_DIR, "best_model_compare.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"\n  HTML: {html_path}")
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 全部完成")


if __name__ == "__main__":
    main()
