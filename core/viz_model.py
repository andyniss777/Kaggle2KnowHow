"""Modeling Agent 可视化报告生成 — HTML 报表

生成包含以下内容的 HTML：
  1. 各客群效果汇总（train/oot AUC + gap）
  2. 各客群逐月 AUC 热力图
  3. 特征重要性
  4. 十等频分箱分析（train / oot）— 带 Lift 色阶 + 单调性检查
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, List


# ========================================================================
# 颜色工具
# ========================================================================

def _hex_to_rgb(hex_color: str) -> tuple:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def _lerp_color(c1: tuple, c2: tuple, t: float) -> str:
    """线性插值两个 RGB 颜色"""
    t = max(0, min(1, t))
    r = int(c1[0] + (c2[0] - c1[0]) * t)
    g = int(c1[1] + (c2[1] - c1[1]) * t)
    b = int(c1[2] + (c2[2] - c1[2]) * t)
    return f"rgb({r},{g},{b})"


GREEN = _hex_to_rgb("#63BE7B")
WHITE = _hex_to_rgb("#FFFFFF")
RED = _hex_to_rgb("#F8696B")
LIGHT_YELLOW = _hex_to_rgb("#FFEB9C")


def _color_lift(val: float, vmin: float, vmax: float) -> str:
    """3 阶色阶: 低(绿) → 1.0(白) → 高(红)"""
    if vmax == vmin:
        return "background:#ffffff"
    # 以 1.0 为中点映射到 [0, 1]
    if val <= 1.0:
        t = (val - vmin) / max(1.0 - vmin, 0.001)
        t = max(0, min(1, t))
        bg = _lerp_color(GREEN, WHITE, t)
    else:
        t = (val - 1.0) / max(vmax - 1.0, 0.001)
        t = max(0, min(1, t))
        bg = _lerp_color(WHITE, RED, t)
    return f"background:{bg}"


def _color_auc(val: float) -> str:
    """AUC 色阶: 低(红) → 中(黄) → 高(绿)"""
    if val < 0.55:
        bg = _lerp_color(RED, LIGHT_YELLOW, val / 0.55)
    elif val < 0.65:
        t = (val - 0.55) / 0.10
        bg = _lerp_color(LIGHT_YELLOW, WHITE, t)
    elif val < 0.70:
        t = (val - 0.65) / 0.05
        bg = _lerp_color(WHITE, GREEN, t)
    else:
        t = min((val - 0.70) / 0.10, 1.0)
        bg = _lerp_color(GREEN, _hex_to_rgb("#1B5E20"), t)
    return f"background:{bg}"


def _color_gap(val: float) -> str:
    """Gap 色阶: 小(绿) → 大(红)"""
    if val < 0.02:
        return "background:#63BE7B;color:white"
    elif val < 0.05:
        return "background:#FFEB9C"
    elif val < 0.08:
        return "background:#F8696B;color:white"
    else:
        return "background:#B71C1C;color:white"


def _color_n(val: int) -> str:
    """样本量色阶"""
    if val >= 10000:
        return "background:#63BE7B;color:white"
    elif val >= 5000:
        return "background:#C6EFCE"
    elif val >= 2000:
        return "background:#FFEB9C"
    else:
        return "background:#F8696B;color:white"


def _fmt(val, decimals: int = 4) -> str:
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


# ========================================================================
# 十等频分箱分析
# ========================================================================

def decile_analysis(df: pd.DataFrame, pred_col: str, label_col: str,
                    n_deciles: int = 10) -> pd.DataFrame:
    """对预测值做等频分箱，计算每箱 bad_rate 和 lift

    Args:
        df: 数据
        pred_col: 预测得分列
        label_col: 标签列
        n_deciles: 分箱数

    Returns:
        DataFrame with columns: [decile, n, bad, bad_rate, lift]
    """
    df = df.dropna(subset=[pred_col, label_col]).copy()
    if len(df) < n_deciles:
        n_deciles = max(2, len(df))

    # rank 处理 ties，再用 qcut 等频分箱
    df["_rank"] = df[pred_col].rank(method="first")
    df["decile"] = pd.qcut(df["_rank"], n_deciles, labels=range(1, n_deciles + 1))
    df["decile"] = df["decile"].astype(int)

    overall_bad = df[label_col].mean()

    result = df.groupby("decile").agg(
        n=("label", "count"),
        bad=("label", "sum"),
    ).reset_index()
    result["bad_rate"] = result["bad"] / result["n"]
    result["lift"] = result["bad_rate"] / overall_bad if overall_bad > 0 else 0.0
    result["lift"] = result["lift"].round(4)

    # 确保 decile 顺序: 1=最低风险, 10=最高风险
    result = result.sort_values("decile").reset_index(drop=True)

    return result[["decile", "n", "bad", "bad_rate", "lift"]]


def check_strict_monotonic(decile_df: pd.DataFrame, col: str = "lift") -> tuple:
    """检查 lift/bad_rate 是否严格单调递增 (每箱均 > 上一箱)

    Returns:
        (is_monotonic, violations)
        is_monotonic: True=严格单调
        violations: 违反单调性的 (from_decile, to_decile) 列表
    """
    vals = decile_df[col].values
    violations = []
    for i in range(1, len(vals)):
        if vals[i] <= vals[i - 1]:
            violations.append((decile_df.iloc[i - 1]["decile"],
                               decile_df.iloc[i]["decile"]))
    return len(violations) == 0, violations


# ========================================================================
# 表格渲染
# ========================================================================

CSS = """
<style>
    body { font-family: -apple-system, 'Segoe UI', sans-serif; margin: 30px; background: #f5f6fa; color: #333; }
    h1 { color: #1F4E79; border-bottom: 3px solid #1F4E79; padding-bottom: 8px; font-size: 22px; }
    h2 { color: #2c3e50; margin-top: 30px; border-left: 4px solid #1F4E79; padding-left: 10px; }
    h3 { color: #34495e; margin-top: 20px; }
    .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 20px 0; }
    .summary-card { background: white; padding: 12px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center; }
    .summary-card .value { font-size: 22px; font-weight: bold; color: #1F4E79; }
    .summary-card .label { font-size: 11px; color: #666; margin-top: 4px; }
    table { background: white; border-collapse: collapse; font-size: 13px; font-family: monospace; margin-bottom: 20px; width: 100%; }
    th { background: #1F4E79; color: white; padding: 8px 10px; text-align: center; font-size: 12px; }
    td { padding: 6px 10px; text-align: center; border: 1px solid #e0e0e0; }
    tr:nth-child(even) { background: #f8f9fa; }
    .section { background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 20px 0; overflow-x: auto; }
    .mono { font-family: monospace; }
    .tag-ok { background: #e8f5e9; color: #2e7d32; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 12px; }
    .tag-warn { background: #fff3e0; color: #ef6c00; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 12px; }
    .tag-danger { background: #ffebee; color: #c62828; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 12px; }
    .decile-1 { background: #63BE7B; color: white; font-weight: bold; }
    .warning-box { background: #fff3e0; border: 2px solid #ef6c00; border-radius: 8px; padding: 12px 16px; margin: 10px 0; font-weight: bold; color: #c62828; font-size: 14px; }
    .ok-box { background: #e8f5e9; border: 2px solid #2e7d32; border-radius: 8px; padding: 12px 16px; margin: 10px 0; font-weight: bold; color: #2e7d32; font-size: 14px; }
    .sticky-header th { position: sticky; top: 0; z-index: 1; }
    .tip { background: #e3f2fd; border-left: 4px solid #1F4E79; padding: 8px 12px; margin: 10px 0; font-size: 13px; }
    a { color: #1F4E79; text-decoration: none; }
    a:hover { text-decoration: underline; }
</style>
"""


def _make_decile_table(decile_df: pd.DataFrame, title: str,
                       is_monotonic: bool, violations: list,
                       label: str = "lift") -> str:
    """渲染十等频分箱表"""
    parts = [f'<h3>{title}</h3>']

    # 单调性判断
    if not is_monotonic:
        v_str = ", ".join([f"箱{v[0]}→箱{v[1]}" for v in violations])
        parts.append(f'<div class="warning-box">⚠️ 注意！{label} 并不是严格单调（违反: {v_str}）</div>')
    else:
        parts.append(f'<div class="ok-box">✅ {label} 严格单调 ✓</div>')

    parts.append('<table><thead><tr>')
    for col in decile_df.columns:
        parts.append(f'<th>{col}</th>')
    parts.append('</tr></thead><tbody>')

    vmin = max(decile_df["lift"].min(), 0.5)
    vmax = min(decile_df["lift"].max(), 3.0)
    # 如果数据范围在合理区间内则用实际范围，否则截断
    lift_min = decile_df["lift"].min()
    lift_max = decile_df["lift"].max()

    for _, row in decile_df.iterrows():
        parts.append('<tr>')
        for col in decile_df.columns:
            val = row[col]
            if col == "decile":
                parts.append(f'<td class="decile-1">{int(val)}</td>')
            elif col == "n":
                parts.append(f'<td style="{_color_n(val)}">{int(val)}</td>')
            elif col == "bad":
                parts.append(f'<td>{int(val)}</td>')
            elif col == "bad_rate":
                parts.append(f'<td>{val:.4%}</td>')
            elif col == "lift":
                bg = _color_lift(val, lift_min, lift_max)
                parts.append(f'<td style="{bg};font-weight:bold">{val:.4f}</td>')
        parts.append('</tr>')

    parts.append('</tbody></table>')
    return "\n".join(parts)


def _make_feature_importance_table(fi_data: Dict[str, pd.DataFrame]) -> str:
    """渲染整体特征重要性（所有客群汇总）"""
    parts = ['<h3>3. 特征重要性（整体定版 CV 模型）</h3>']

    # 汇总所有客群的 gain: feature -> total_gain
    total_gain = {}
    n_seg_with_feature = {}
    for seg, fi_df in fi_data.items():
        for _, row in fi_df.iterrows():
            f = row["feature"]
            g = row["gain"]
            total_gain[f] = total_gain.get(f, 0) + g
            n_seg_with_feature[f] = n_seg_with_feature.get(f, 0) + 1

    # 按总 gain 降序排列
    ranked = sorted(total_gain.items(), key=lambda x: x[1], reverse=True)
    grand_total = sum(v for _, v in ranked) or 1

    parts.append('<table><thead><tr>'
                 '<th>rank</th><th>feature</th>'
                 '<th>total_gain</th><th>importance_pct</th>'
                 '<th>n_segments</th>'
                 '</tr></thead><tbody>')

    for rank, (feat, gain) in enumerate(ranked, 1):
        pct = gain / grand_total * 100
        n_seg = n_seg_with_feature[feat]
        # total_gain 色阶: 最高值绿色高亮，其余渐变
        if rank == 1:
            bg = "background:#1B5E20;color:white;font-weight:bold"
        elif pct > 20:
            bg = "background:#63BE7B;color:white;font-weight:bold"
        elif pct > 5:
            bg = "background:#C6EFCE"
        else:
            bg = ""
        parts.append(f'<tr>'
                     f'<td>{rank}</td>'
                     f'<td style="text-align:left;font-weight:bold">{feat}</td>'
                     f'<td style="{bg}">{gain:.0f}</td>'
                     f'<td>{pct:.1f}%</td>'
                     f'<td>{n_seg}/{len(fi_data)}</td>'
                     f'</tr>')

    parts.append('</tbody></table>')
    return "\n".join(parts)


# ========================================================================
# 主函数
# ========================================================================

def _make_shap_table(shap_importance: Dict[str, dict]) -> str:
    """渲染 SHAP 特征重要性（表格 + 方向性可视化）

    shap_importance: {feature: {mean_abs, mean_pos, mean_neg, pct_pos}}
    """
    parts = ['<h3>3.5 SHAP 特征解释性</h3>']
    parts.append('<div class="tip">SHAP values 基于 LightGBM Tree SHAP 计算，'
                 '反映每个特征对模型输出的边际贡献。'
                 '<b>正贡献</b>（→右）推高逾期概率，<b>负贡献</b>（←左）降低逾期概率。</div>')

    # ---- 统计表 ----
    grand_total = sum(v["mean_abs"] for v in shap_importance.values()) or 1
    parts.append('<table><thead><tr>'
                 '<th>rank</th><th>feature</th>'
                 '<th>mean(|SHAP|)</th><th>importance_pct</th>'
                 '<th>mean_pos</th><th>mean_neg</th>'
                 '</tr></thead><tbody>')

    for rank, (feat, v) in enumerate(shap_importance.items(), 1):
        pct = v["mean_abs"] / grand_total * 100
        if rank == 1:
            bg = "background:#1B5E20;color:white;font-weight:bold"
        elif pct > 20:
            bg = "background:#63BE7B;color:white;font-weight:bold"
        elif pct > 5:
            bg = "background:#C6EFCE"
        else:
            bg = ""
        parts.append(f'<tr>'
                     f'<td>{rank}</td>'
                     f'<td style="text-align:left;font-weight:bold">{feat}</td>'
                     f'<td style="{bg}">{v["mean_abs"]:.6f}</td>'
                     f'<td>{pct:.1f}%</td>'
                     f'<td style="color:#c62828">{v["mean_pos"]:.6f}</td>'
                     f'<td style="color:#1565c0">{v["mean_neg"]:.6f}</td>'
                     f'</tr>')

    parts.append('</tbody></table>')

    # ---- 方向性条形图（diverging bar chart）----
    parts.append('<h4 style="margin-top:16px">SHAP 正负贡献方向图</h4>')
    parts.append('<div class="tip">横向柱状图展示每个特征的正向（→逾期）和负向（→正常）贡献幅度。'
                 '柱体越长表示该方向影响越强。</div>')
    parts.append('<div style="overflow-x:auto;padding:10px 0">')

    max_abs = max(max(abs(v["mean_pos"]), abs(v["mean_neg"]))
                  for v in shap_importance.values()) or 1
    bar_max_px = 300  # 最大柱体宽度 px

    # 图例
    parts.append('<div style="margin-bottom:8px;font-size:12px;display:flex;gap:20px;align-items:center">'
                 '<span style="color:#1565c0;font-weight:bold">◄ 负贡献（降低逾期概率）</span>'
                 '<span style="color:#c62828;font-weight:bold">正贡献（增加逾期概率）►</span>'
                 f'<span style="color:#999">| 最大幅度: {max_abs:.6f}</span>'
                 '</div>')

    for feat, v in shap_importance.items():
        neg_w = abs(v["mean_neg"]) / max_abs * bar_max_px
        pos_w = abs(v["mean_pos"]) / max_abs * bar_max_px
        pct = v["pct_pos"] * 100

        parts.append(f'<div style="display:flex;align-items:center;margin:4px 0;height:28px">')
        # 特征名
        parts.append(f'<div style="width:100px;text-align:right;padding-right:8px;font-size:12px;'
                     f'font-weight:bold;white-space:nowrap">{feat}</div>')
        # 负向柱（左）
        if neg_w > 2:
            parts.append(f'<div style="width:{neg_w:.0f}px;height:20px;'
                         f'background:#1565c0;border-radius:3px 0 0 3px;'
                         f'margin-left:auto;margin-right:0"></div>')
        else:
            parts.append(f'<div style="margin-left:auto"></div>')
        # 中轴线
        parts.append(f'<div style="width:2px;height:24px;background:#333;flex-shrink:0"></div>')
        # 正向柱（右）
        if pos_w > 2:
            parts.append(f'<div style="width:{pos_w:.0f}px;height:20px;'
                         f'background:#c62828;border-radius:0 3px 3px 0;"></div>')
        # 标签: pos% + 幅度
        parts.append(f'<div style="font-size:11px;margin-left:6px;color:#666;white-space:nowrap">'
                     f'{pct:.0f}%→ | {v["mean_pos"]:.4f} / {v["mean_neg"]:.4f}'
                     f'</div>')
        parts.append('</div>')

    parts.append('</div>')

    # 额外说明
    parts.append('<div class="tip" style="margin-top:8px">'
                 '<b>Gain importance</b> 反映特征被选为分裂点的总信息增益，'
                 '<b>SHAP value</b> 反映特征对每个预测的边际贡献均值。'
                 '二者趋势一致表明模型对特征的依赖稳定可靠。</div>')
    return "\n".join(parts)


# ========================================================================
# 主函数
# ========================================================================

def build_modeling_html(
    eval_df: pd.DataFrame,
    monthly_data: Dict[str, pd.DataFrame],
    fi_data: Dict[str, pd.DataFrame],
    df: pd.DataFrame,
    pred_col: str,
    label_col: str,
    tag_col: str,
    features: List[str],
    segment_col: str = "user_type",
    phase1_params: Optional[Dict[str, dict]] = None,
    shap_importance: Optional[Dict[str, dict]] = None,
    save_path: Optional[str] = None,
) -> str:
    """生成建模 HTML 报告

    Args:
        eval_df: phase2_eval.csv (columns: segment, tag, ks, auc, gap)
        monthly_data: {segment: monthly_eval_df} (columns: segment, mon, ks, auc, n)
        fi_data: {segment: feature_importance_df} (columns: feature, gain)
        df: 全量数据（含 pred 列）
        pred_col: 预测列名 (如 "pred")
        label_col: 标签列名
        tag_col: 数据集划分列名
        features: 特征列表
        segment_col: 客群列名
        phase1_params: 环节一最优参数 {segment: {param: value}}
        save_path: HTML 保存路径

    Returns:
        HTML 字符串
    """
    feature_combo = "+".join(features)
    sections = []

    # ---- 标题 ----
    title = f"[{feature_combo}] 组合建模效果"
    sections.append(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>{CSS}</head>
<body>
<h1>{title}</h1>
<div class="tip" style="font-size:14px;margin-bottom:10px">
  <b>score_name</b>: {feature_combo} &nbsp;|&nbsp; <b>特征数</b>: {len(features)} &nbsp;|&nbsp; <b>特征列表</b>: {", ".join(features)}
</div>
""")

    # ---- 摘要卡片 ----
    pivot = eval_df.pivot_table(index="segment", columns="tag",
                                 values=["ks", "auc"]).round(4)
    pivot.columns = [f"{c[1]}_{c[0]}" for c in pivot.columns]
    oot_auc_col = "oot_auc" if "oot_auc" in pivot.columns else "oot_auc"
    n_segments = len(pivot)
    n_features = len(features)
    best_auc = pivot[oot_auc_col].max() if oot_auc_col in pivot.columns else 0
    best_seg = pivot[oot_auc_col].idxmax() if oot_auc_col in pivot.columns else "-"
    n_monthly = sum(1 for v in monthly_data.values() if not v.empty)

    summary_cards = f"""
    <div class="summary-grid">
        <div class="summary-card"><div class="value">{n_segments}</div><div class="label">客群数量</div></div>
        <div class="summary-card"><div class="value">{n_features}</div><div class="label">特征数量</div></div>
        <div class="summary-card"><div class="value">{best_auc:.4f}</div><div class="label">最佳 OOT AUC ({best_seg[:12]})</div></div>
        <div class="summary-card"><div class="value">{n_monthly}/{n_segments}</div><div class="label">客群含逐月评估</div></div>
    </div>
    """
    sections.append(summary_cards)

    # ---- 0. 环节一最优参数 ----
    sections.append('<div class="section">')
    sections.append(f'<h2>0. 环节一参数搜索结果</h2>'
                    f'<div class="tip">score_name: {feature_combo} — 各客群最优参数（按 OOT AUC − gap_weight × gap 排序选取）</div>')

    if phase1_params:
        # 收集所有参与搜索的参数列（排除基础参数如 feature_fraction, bagging_fraction 等）
        search_keys = ["num_leaves", "max_depth", "learning_rate", "min_data_in_leaf"]
        # 只看数据中实际存在的搜索参数
        param_cols = [k for k in search_keys
                      if any(k in p for p in phase1_params.values())]

        header_cells = ''.join(f'<th>{k}</th>' for k in param_cols)
        sections.append(f'<table><thead><tr>'
                        f'<th>segment</th>'
                        f'{header_cells}'
                        f'<th>score_name</th>'
                        f'</tr></thead><tbody>')
        for seg in sorted(phase1_params.keys()):
            params = phase1_params[seg]
            sections.append(f'<tr>'
                            f'<td style="text-align:left;font-weight:bold">{seg}</td>')
            for k in param_cols:
                v = params.get(k, "-")
                if isinstance(v, float):
                    sections.append(f'<td>{v:.4g}</td>')
                else:
                    sections.append(f'<td>{v}</td>')
            sections.append(f'<td style="font-size:11px;color:#666">{feature_combo}</td>')
            sections.append('</tr>')
        sections.append('</tbody></table>')
    else:
        sections.append('<p>环节一参数数据不可用</p>')
    sections.append('</div>')

    # ---- 1. 各客群效果汇总（含 score_name） ----
    sections.append('<div class="section">')
    sections.append('<h2>1. 各客群定版模型效果（环节二）</h2>'
                    f'<div class="tip">score_name: {feature_combo} — lgb.cv (nfold=5) 各客群 train / OOT 效果</div>')

    if oot_auc_col in pivot.columns and "train_auc" in pivot.columns:
        display_df = pivot.reset_index()
        display_df["gap"] = abs(display_df["train_auc"] - display_df["oot_auc"])

        sections.append('<table><thead><tr>'
                        '<th>segment</th><th>train_ks</th><th>train_auc</th>'
                        '<th>oot_ks</th><th>oot_auc</th><th>gap</th>'
                        '<th>score_name</th></tr></thead><tbody>')
        for _, row in display_df.iterrows():
            seg = row.get("segment", "")
            train_ks = row.get("train_ks", 0)
            train_auc = row.get("train_auc", 0)
            oot_ks = row.get("oot_ks", 0)
            oot_auc = row.get("oot_auc", 0)
            gap = row.get("gap", 0)
            sections.append(f'<tr>'
                            f'<td style="text-align:left;font-weight:bold">{seg}</td>'
                            f'<td>{_fmt(train_ks)}</td>'
                            f'<td style="{_color_auc(train_auc)}">{_fmt(train_auc)}</td>'
                            f'<td>{_fmt(oot_ks)}</td>'
                            f'<td style="{_color_auc(oot_auc)}">{_fmt(oot_auc)}</td>'
                            f'<td style="{_color_gap(gap)}">{_fmt(gap)}</td>'
                            f'<td style="font-size:11px;color:#666">{feature_combo}</td>'
                            f'</tr>')
        sections.append('</tbody></table>')
    sections.append('</div>')

    # ---- 1.5 组合效果全览（train_res 风格） ----
    sections.append('<div class="section">')
    sections.append('<h2>1.5 组合效果全览（train_res）</h2>'
                    f'<div class="tip">score_name: <b>{feature_combo}</b> — 各客群 Train / OOT / 逐月 AUC 全览，'
                    '方便对比不同特征组合在各客群的增益效果</div>')

    if oot_auc_col in pivot.columns and "train_auc" in pivot.columns:
        # 获取 train/oot 数据
        train_res = pivot.reset_index()
        train_res["gap"] = abs(train_res["train_auc"] - train_res["oot_auc"])

        # 收集所有月份
        all_months = set()
        for mdf in monthly_data.values():
            if not mdf.empty:
                for m in mdf["mon"].unique():
                    all_months.add(m)
        all_months = sorted(all_months)

        # 构建表头
        sections.append('<table><thead><tr>'
                        '<th>score_name</th><th>user_type</th>'
                        '<th>train_auc</th><th>oot_auc</th><th>gap</th>')
        for m in all_months:
            sections.append(f'<th>{m}</th>')
        sections.append('</tr></thead><tbody>')

        for _, row in train_res.iterrows():
            seg = row.get("segment", "")
            train_auc = row.get("train_auc", 0)
            oot_auc = row.get("oot_auc", 0)
            gap = row.get("gap", 0)
            sections.append('<tr>')
            sections.append(f'<td style="font-size:11px;color:#666">{feature_combo}</td>')
            sections.append(f'<td style="text-align:left;font-weight:bold">{seg}</td>')
            sections.append(f'<td style="{_color_auc(train_auc)}">{_fmt(train_auc)}</td>')
            sections.append(f'<td style="{_color_auc(oot_auc)}">{_fmt(oot_auc)}</td>')
            sections.append(f'<td style="{_color_gap(gap)}">{_fmt(gap)}</td>')
            # 逐月填充
            seg_monthly = monthly_data.get(seg)
            for m in all_months:
                if seg_monthly is not None and not seg_monthly.empty:
                    match = seg_monthly[seg_monthly["mon"] == m]
                    if not match.empty:
                        val = match.iloc[0]["auc"]
                        sections.append(f'<td style="{_color_auc(val)}">{val:.4f}</td>')
                    else:
                        sections.append('<td style="color:#ccc">-</td>')
                else:
                    sections.append('<td style="color:#ccc">-</td>')
            sections.append('</tr>')

        sections.append('</tbody></table>')
    sections.append('</div>')

    # ---- 2. 各客群逐月 AUC 热力图（含 score_name） ----
    sections.append('<div class="section">')
    sections.append('<h2>2. 各客群逐月 AUC</h2>'
                    f'<div class="tip">score_name: {feature_combo} — 各客群各月 AUC（逐月评估）</div>')

    if monthly_data:
        # 构建 pivot: segment × mon → auc
        all_monthly = []
        for seg, mdf in monthly_data.items():
            if mdf.empty:
                continue
            mdf = mdf.copy()
            all_monthly.append(mdf)

        if all_monthly:
            combined = pd.concat(all_monthly, ignore_index=True)
            heatmap = combined.pivot_table(index="segment", columns="mon",
                                           values="auc", aggfunc="first")
            # 月份列排序
            months = sorted(heatmap.columns)
            heatmap = heatmap[months]

            sections.append('<table><thead><tr><th>segment</th>')
            for m in months:
                sections.append(f'<th>{m}</th>')
            sections.append('</tr></thead><tbody>')

            for seg, row in heatmap.iterrows():
                sections.append(f'<tr><td style="text-align:left;font-weight:bold">{seg}</td>')
                for m in months:
                    val = row[m]
                    if pd.isna(val):
                        sections.append('<td style="color:#ccc">-</td>')
                    else:
                        bg = _color_auc(val)
                        sections.append(f'<td style="{bg}">{val:.4f}</td>')
                sections.append('</tr>')
            sections.append('</tbody></table>')

    sections.append('</div>')

    # ---- 3. 特征重要性 + SHAP ----
    sections.append('<div class="section">')
    if fi_data:
        sections.append(_make_feature_importance_table(fi_data))
    if shap_importance:
        sections.append(_make_shap_table(shap_importance))
    sections.append('</div>')

    # ---- 4. 十等频分析 — Train ----
    train_df = df[df[tag_col].str.contains("train|test", na=False)]
    oot_df = df[df[tag_col] == "oot"]

    sections.append('<div class="section">')
    sections.append('<h2>4. 十等频效果分析 — Train 集</h2>')
    if len(train_df) >= 10:
        decile_train = decile_analysis(train_df, pred_col, label_col)
        train_mono, train_violations = check_strict_monotonic(decile_train)
        sections.append(_make_decile_table(decile_train,
                                           f"Train 十等频分箱 (score_name: {feature_combo})",
                                           train_mono, train_violations))
    else:
        sections.append('<p>Train 集样本不足，无法做十等频分析</p>')
    sections.append('</div>')

    # ---- 5. 十等频分析 — OOT ----
    sections.append('<div class="section">')
    sections.append('<h2>5. 十等频效果分析 — OOT 集</h2>')
    if len(oot_df) >= 10:
        decile_oot = decile_analysis(oot_df, pred_col, label_col)
        oot_mono, oot_violations = check_strict_monotonic(decile_oot)
        sections.append(_make_decile_table(decile_oot,
                                           f"OOT 十等频分箱 (score_name: {feature_combo})",
                                           oot_mono, oot_violations))
    else:
        sections.append('<p>OOT 集样本不足，无法做十等频分析</p>')
    sections.append('</div>')

    sections.append('</body></html>')

    full_html = "\n".join(sections)

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(full_html)
        print(f"\n  📊 HTML 报告已生成: {save_path}")

    return full_html
