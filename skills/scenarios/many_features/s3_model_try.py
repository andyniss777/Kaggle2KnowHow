"""多特征场景：IV + PSI 筛选策略对比建模

3 种策略 + baseline，分别训练 LGBM，对比各 user_type 的 OOT AUC：

  尝试 1: 去掉低 IV（< P10）+ 高 PSI（覆盖>=3客群且>0.15）
  尝试 2: 只去掉低 IV
  尝试 3: 只去掉高 PSI

输出:
  1. 控制台汇总对比
  2. CSV 明细
  3. HTML 报告（含逐月 AUC 热力矩阵）

用法:
    nohup python3 -u skills/scenarios/many_features/model_try.py &
"""

import os
import sys
import warnings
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

IV_PATH = os.path.join(_REPORT_DIR, "df_iv.csv")
PSI_DETAIL_PATH = os.path.join(_REPORT_DIR, "psi_detail.csv")
OUT_DIR = _REPORT_DIR

os.makedirs(OUT_DIR, exist_ok=True)

# ── 参数 ──────────────────────────────────────────────
IV_PCT = 0.10
PSI_THRESHOLD = 0.15
PSI_MIN_UT = 3

LGB_PARAMS = {
    'boosting_type': 'gbdt',
    'objective': 'binary',
    'metric': 'auc',
    'num_leaves': 7,
    'max_depth': 3,
    'learning_rate': 0.02,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'min_data_in_leaf': 50,
    'lambda_l2': 5,
    'verbosity': -1,
}

NUM_BOOST_ROUND = 600
EARLY_STOPPING_ROUNDS = 150


# ── 工具函数 ──────────────────────────────────────────

def ks_auc_eval(df, label, score_name, corr='pos'):
    if corr == 'neg':
        fpr, tpr, _ = metrics.roc_curve(df[label], -df[score_name])
    else:
        fpr, tpr, _ = metrics.roc_curve(df[label], df[score_name])
    ks = round(max(tpr - fpr), 4)
    auc_val = round(metrics.auc(fpr, tpr), 4)
    return ks, auc_val


def load_data():
    df = pd.read_parquet(DATA_PATH)
    fea_cols = [c for c in df.columns if c.startswith("R340")]
    print(f"  Shape: {df.shape}, 特征数: {len(fea_cols)}")
    return df, fea_cols


def load_iv():
    iv = pd.read_csv(IV_PATH)
    return iv.groupby('var')['total_iv'].first()


def load_high_psi_features():
    detail = pd.read_csv(PSI_DETAIL_PATH)
    pairs = detail[['var', 'cus', 'mon1', 'mon2', 'psi']].drop_duplicates()
    high = pairs[pairs['psi'] > PSI_THRESHOLD]
    ut_count = high.groupby('var')['cus'].nunique()
    flagged = ut_count[ut_count >= PSI_MIN_UT].index.tolist()
    return set(flagged)


def build_model(df_train, df_oot, fea_cols):
    dtrain = lgb.Dataset(df_train[fea_cols], df_train['label'])
    doot = lgb.Dataset(df_oot[fea_cols], df_oot['label'])
    model = lgb.train(
        LGB_PARAMS, dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dtrain, doot],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS)],
    )
    return model


def eval_by_cus_mon(df, pred_col='pred', label_col='label'):
    """按 (user_type, mon) 计算 AUC/KS"""
    rows = []
    for cus in df['user_type'].unique():
        sub_cus = df[df['user_type'] == cus]
        for mon in sorted(sub_cus['mon'].unique()):
            sub = sub_cus[sub_cus['mon'] == mon]
            if len(sub) < 2000 or sub[label_col].nunique() < 2:
                continue
            ks, auc_val = ks_auc_eval(sub, label_col, pred_col)
            rows.append({'user_type': cus, 'mon': mon, 'auc': auc_val, 'ks': ks, 'n': len(sub)})
    return pd.DataFrame(rows)


# ── HTML 报告生成 ────────────────────────────────────

def _heatmap_color(val, vmin=0.5, vmax=0.8):
    """AUC 值 → 热力色（黄→红渐变，匹配 reference）"""
    if pd.isna(val) or val == 0:
        return "#000000"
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


def _kpi_card(val, lbl):
    return f'<div class="kpi-card"><div class="kpi-val">{val}</div><div class="kpi-lbl">{lbl}</div></div>'


def _build_html(strategy_names, cus_mon_results, overall_results, iv_info, psi_info, ts):
    """生成完整 HTML 报告"""
    cus_list = ['360_2512', '242b5', 'xiaohua_dq_202509_2507', 'fumin_蚂蚁_260327_mob2', 'fumin_借呗_260327_mob2']

    # ── 整体对比表 ──
    overall_pivot = overall_results.pivot_table(
        index='strategy', columns='user_type', values='oot_auc', aggfunc='first'
    )
    overall_pivot['avg_auc'] = overall_pivot.mean(axis=1)
    overall_pivot = overall_pivot.sort_values('avg_auc', ascending=False)

    # ── 各策略逐月矩阵 ──
    strategy_months = {}
    all_mons = sorted(set.union(*[
        set(r['mon'].unique()) for r in cus_mon_results.values()
    ]))

    for name in strategy_names:
        df_cm = cus_mon_results[name]
        pivot = df_cm.pivot_table(index='user_type', columns='mon', values='auc', aggfunc='first')
        # 补全缺失月份
        for m in all_mons:
            if m not in pivot.columns:
                pivot[m] = np.nan
        strategy_months[name] = pivot[all_mons]

    # ── 构造 HTML ──
    lines = []
    lines.append('<!DOCTYPE html><html><head><meta charset="utf-8">')
    lines.append('<title>多策略建模对比报告</title><style>')
    lines.append("""
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #f0f4f8; color: #2d3748; font-size: 14px; padding: 24px; }
.container { max-width: 1440px; margin: 0 auto; }
h1 { font-size: 26px; font-weight: 800; color: #1a365d; margin-bottom: 4px; }
h2 { font-size: 18px; font-weight: 700; color: #2d3748; margin: 28px 0 12px; }
h3 { font-size: 15px; font-weight: 700; color: #2d3748; margin: 16px 0 10px; }
h4 { font-size: 14px; font-weight: 700; color: #4a5568; margin: 10px 0 6px; }
.section { background: #fff; border-radius: 12px; padding: 20px 24px;
           margin-bottom: 16px; box-shadow: 0 1px 4px rgba(0,0,0,.07); }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px,1fr));
            gap: 12px; margin-bottom: 16px; }
.kpi-card { background: #fff; border: 2px solid #3182ce; border-radius: 10px;
            padding: 12px 18px; text-align: center; }
.kpi-val { font-size: 22px; font-weight: 800; color: #1a365d; }
.kpi-lbl { font-size: 11px; color: #718096; margin-top: 2px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { background: #edf2f7; padding: 7px 10px; text-align: left;
     border-bottom: 2px solid #cbd5e0; font-weight: 700; }
td { padding: 5px 10px; border-bottom: 1px solid #edf2f7; }
tr:hover { background: #f7fafc; }
.table-wrap { overflow-x: auto; -webkit-overflow-scrolling:touch; }
.table-wrap table { min-width: max-content; }
.heatmap-table { border-collapse:collapse; font-size:11px; }
.heatmap-table th, .heatmap-table td { padding:5px 8px; border:1px solid #e2e8f0;
                                        text-align:center; min-width:58px; }
.heatmap-table th { background:#edf2f7; font-weight:700; }
.tab-bar { display: flex; gap: 4px; margin-bottom: 16px; flex-wrap: wrap; }
.tab-btn { padding: 8px 16px; border: 1px solid #e2e8f0; border-radius: 8px;
           cursor: pointer; font-size: 13px; font-weight: 600;
           background: #fff; color: #4a5568; }
.tab-btn.active { background: #1a365d; color: #fff; border-color: #1a365d; }
.tab-btn:hover { background: #edf2f7; }
.tab-content { display: none; }
.tab-content.active { display: block; }
.badge { display:inline-block; padding:2px 8px; border-radius:10px;
         font-size:12px; font-weight:600; }
.badge-green  { background:#c6f6d5; color:#276749; }
.badge-yellow { background:#fefcbf; color:#975a16; }
.badge-red    { background:#fed7d7; color:#c53030; }
@media screen and (max-width: 768px) {
    body { padding: 8px; }
    .section { padding: 10px 12px; }
    .heatmap-table { font-size: 10px; }
    .heatmap-table th, .heatmap-table td { padding: 3px 4px; min-width: 40px; }
}
""")
    lines.append('</style></head><body><div class="container">')
    lines.append(f'<h1>多策略建模对比报告</h1>')
    lines.append(f'<p style="color:#718096;margin-bottom:20px;font-size:13px;">'
                 f'生成时间: {ts} | 策略: {", ".join(strategy_names)} | 客群: {len(cus_list)} 个</p>')

    # ── KPI ──
    df_all = pd.concat([cus_mon_results[n] for n in strategy_names])
    best_auc = df_all.groupby('strategy')['auc'].mean().max()
    lines.append('<div class="kpi-grid">')
    lines.append(_kpi_card(f'{df_all["user_type"].nunique()}', '客群数'))
    lines.append(_kpi_card(f'{len(all_mons)}', '月份数'))
    lines.append(_kpi_card(f'{len(strategy_names)}', '策略数'))
    lines.append(_kpi_card(f'{best_auc:.4f}', '最佳均线 AUC'))
    lines.append('</div>')

    # ── 策略汇总对比表 ──
    lines.append('<h2>策略汇总对比</h2><div class="section"><div class="table-wrap"><table>')
    lines.append('<tr><th>策略</th><th>特征数</th>')
    for cus in cus_list:
        lines.append(f'<th>{cus}</th>')
    lines.append('<th>平均 AUC</th></tr>')
    for name, row in overall_pivot.iterrows():
        n_feat = overall_results[overall_results['strategy'] == name]['n_feat'].iloc[0]
        lines.append(f'<tr><td><strong>{name}</strong></td><td>{n_feat}</td>')
        for cus in cus_list:
            val = row.get(cus, np.nan)
            lines.append(f'<td>{val:.4f}</td>' if not pd.isna(val) else '<td>-</td>')
        avg = row['avg_auc']
        best = overall_pivot['avg_auc'].max()
        marker = ' 🏆' if avg == best else ''
        lines.append(f'<td><strong>{avg:.4f}{marker}</strong></td></tr>')
    lines.append('</table></div></div>')

    # ── 逐月 AUC 矩阵 ──（每个客群一个 tab，每个 tab 内策略为行，月份为列）
    lines.append('<h2>逐月 AUC 矩阵</h2>')
    lines.append('<div class="section">')
    lines.append('<p style="font-size:13px;color:#718096;margin-bottom:12px;">'
                 '每个客群内：行=策略，列=月份，颜色越深 AUC 越高</p>')

    # Tab 导航
    lines.append('<div class="tab-bar">')
    for i, cus in enumerate(cus_list):
        active = ' active' if i == 0 else ''
        lines.append(f'<button class="tab-btn{active}" onclick="switchTab(\'mc-tab-{i}\')">{cus}</button>')
    lines.append('</div>')

    for i, cus in enumerate(cus_list):
        active = ' active' if i == 0 else ''
        lines.append(f'<div id="mc-tab-{i}" class="tab-content{active}"><div class="table-wrap">')

        # 收集该客群有数据的月份
        cus_mons = sorted(set.union(*[
            set(r[r['user_type'] == cus]['mon'].unique())
            for r in cus_mon_results.values()
        ]))

        lines.append('<table class="heatmap-table"><tr><th>策略</th>')
        for m in cus_mons:
            lines.append(f'<th>{m}</th>')
        lines.append('</tr>')

        for name in strategy_names:
            df_cm = cus_mon_results[name]
            sub = df_cm[df_cm['user_type'] == cus]
            lines.append(f'<tr><td><strong>{name}</strong></td>')
            for m in cus_mons:
                row = sub[sub['mon'] == m]
                if not row.empty:
                    auc_val = row['auc'].iloc[0]
                    style = _heatmap_color(auc_val)
                    lines.append(f'<td style="{style}">{auc_val:.4f}</td>')
                else:
                    lines.append('<td style="background:#000;color:#f1f1f1;">-</td>')
            lines.append('</tr>')

        lines.append('</table></div></div>')

    lines.append('</div>')

    # ── 筛选信息 ──
    lines.append('<h2>特征筛选明细</h2><div class="section">')
    lines.append(f'<p>IV 阈值: P{IV_PCT*100:.0f} = {iv_info["p10"]:.6f}，低 IV 特征: {iv_info["n_low"]} 个</p>')
    lines.append(f'<p>PSI 阈值: >{PSI_THRESHOLD} 且覆盖 ≥{PSI_MIN_UT} 客群，高 PSI 特征: {psi_info["n_high"]} 个</p>')
    if psi_info["feats"]:
        lines.append('<p><strong>被 PSI 剔除的特征:</strong> ' + ', '.join(psi_info["feats"]) + '</p>')
    lines.append('</div>')

    # ── JS ──
    lines.append("""
<script>
function switchTab(id) {
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.getElementById(id).classList.add('active');
    document.querySelector(`.tab-btn[onclick*="${id}"]`).classList.add('active');
}
</script>
""")
    lines.append('</div></body></html>')
    return '\n'.join(lines)


# ── 主流程 ────────────────────────────────────────────

def run_trial(name, fea_cols, df):
    print(f"\n{'='*60}")
    print(f"  策略: {name}  |  特征数: {len(fea_cols)}")
    print(f"{'='*60}")

    if len(fea_cols) < 5:
        print(f"  [跳过] 特征不足")
        return None, None

    df_train = df[df['tag'] == 'train']
    df_oot = df[df['tag'] == 'oot']

    t0 = datetime.now()
    model = build_model(df_train, df_oot, fea_cols)
    elapsed = (datetime.now() - t0).total_seconds()

    # 整体得分
    df_all = df.copy()
    df_all['pred'] = model.predict(df[fea_cols])

    # 逐客群 OOT
    oot_rows = []
    for cus in df['user_type'].unique():
        sub_oot = df_oot[df_oot['user_type'] == cus]
        if len(sub_oot) < 2000 or sub_oot['label'].nunique() < 2:
            continue
        sub_oot = sub_oot.copy()
        sub_oot['pred'] = model.predict(sub_oot[fea_cols])
        ks, auc_val = ks_auc_eval(sub_oot, 'label', 'pred')
        oot_rows.append({
            'strategy': name, 'user_type': cus,
            'n_feat': len(fea_cols),
            'oot_n': len(sub_oot), 'oot_ks': ks, 'oot_auc': auc_val,
        })

    # 逐月 AUC
    cus_mon = eval_by_cus_mon(df_all)
    cus_mon.insert(0, 'strategy', name)

    oot_df = pd.DataFrame(oot_rows)
    print(f"  [{elapsed:.0f}s] 整体 OOT AUC: {oot_df['oot_auc'].mean():.4f}")
    return oot_df, cus_mon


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
    print(f"[{ts}] ===== s3: 策略对比 =====")

    df, all_feas = load_data()
    iv_series = load_iv()
    high_psi_set = load_high_psi_features()

    iv_p10 = iv_series.quantile(IV_PCT)
    low_iv_feas = set(iv_series[iv_series < iv_p10].index.tolist())

    print(f"\n  IV P10={iv_p10:.6f}, 低 IV 特征: {len(low_iv_feas)} 个")
    print(f"  高 PSI 特征 (覆盖>={PSI_MIN_UT}客群): {len(high_psi_set)} 个")

    fea_sets = {
        "baseline_all": all_feas,
        "尝试1_去低IV+高PSI": [f for f in all_feas if f not in low_iv_feas and f not in high_psi_set],
        "尝试2_去低IV": [f for f in all_feas if f not in low_iv_feas],
        "尝试3_去高PSI": [f for f in all_feas if f not in high_psi_set],
    }

    all_overall = []
    all_cus_mon = {}
    from tqdm import tqdm
    for name, fea_list in tqdm(fea_sets.items(), desc="  策略对比进度"):
        oot_df, cm_df = run_trial(name, fea_list, df)
        if oot_df is not None and cm_df is not None:
            all_overall.append(oot_df)
            all_cus_mon[name] = cm_df

    if not all_overall:
        print("无有效结果")
        return

    # ── 汇总输出 ──
    overall = pd.concat(all_overall, ignore_index=True)
    pivot = overall.pivot_table(index='strategy', columns='user_type', values='oot_auc', aggfunc='first')
    pivot['avg_auc'] = pivot.mean(axis=1)
    pivot = pivot.sort_values('avg_auc', ascending=False)

    print(f"\n{'='*60}")
    print("  最终对比（各客群 OOT AUC）")
    print(f"{'='*60}")
    print(pivot.round(4).to_string())

    overall.to_csv(os.path.join(OUT_DIR, "model_try_summary.csv"), index=False, encoding='utf-8-sig')
    pivot.round(4).to_csv(os.path.join(OUT_DIR, "model_try_auc_compare.csv"), encoding='utf-8-sig')

    # ── 推荐最优特征集供下游 s4 使用 ──
    best_strategy = pivot.index[0]
    best_fea_list = fea_sets[best_strategy]
    import json
    with open(os.path.join(OUT_DIR, "best_features.json"), "w") as f:
        json.dump({"strategy": best_strategy, "features": best_fea_list}, f)
    print(f"\n  🏆 推荐策略: {best_strategy} (avg_auc={pivot.iloc[0]['avg_auc']:.4f})")
    print(f"     特征数: {len(best_fea_list)}, 已保存到 best_features.json")

    # ── HTML ──
    iv_info = {"p10": iv_p10, "n_low": len(low_iv_feas)}
    psi_info = {"n_high": len(high_psi_set), "feats": sorted(high_psi_set)[:10]}

    html = _build_html(
        list(fea_sets.keys()),
        all_cus_mon, overall,
        iv_info, psi_info,
        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    )

    html_path = os.path.join(OUT_DIR, "model_try_report.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"\n  HTML 报告: {html_path}")
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 全部完成")


if __name__ == "__main__":
    main()
