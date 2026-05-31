"""可视化报告生成 — HTML 报表"""

import os
import pandas as pd
import numpy as np
from typing import Optional


def _color_psi(val: float) -> str:
    """PSI 值着色: 绿(<0.05) → 黄(0.05-0.1) → 橙(0.1-0.15) → 红(>0.15)"""
    if val <= 0.05:
        return f'<span style="color:#2e7d32;font-weight:bold">{val:.6f}</span>'
    elif val <= 0.1:
        return f'<span style="color:#f9a825;font-weight:bold">{val:.6f}</span>'
    elif val <= 0.15:
        return f'<span style="color:#ef6c00;font-weight:bold">{val:.6f}</span>'
    else:
        return f'<span style="color:#c62828;font-weight:bold">{val:.6f}</span>'


def _color_iv(val: float) -> str:
    if val < 0.02:
        return f'<span style="color:#9e9e9e">{val:.6f}</span>'
    elif val < 0.1:
        return f'<span style="color:#f9a825">{val:.6f}</span>'
    elif val < 0.3:
        return f'<span style="color:#2e7d32;font-weight:bold">{val:.6f}</span>'
    elif val < 0.5:
        return f'<span style="color:#1565c0;font-weight:bold">{val:.6f}</span>'
    else:
        return f'<span style="color:#c62828;font-weight:bold">{val:.6f}</span>'


def _make_table(df: pd.DataFrame, title: str, col_colors: dict = None,
                max_rows: int = 50) -> str:
    """将 DataFrame 渲染为 HTML 表格"""
    html = f'<h3>{title}</h3>'
    html += '<table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;font-size:13px;font-family:monospace;margin-bottom:20px">'

    # 表头
    html += '<thead><tr style="background:#1F4E79;color:white">'
    for col in df.columns:
        html += f'<th>{col}</th>'
    html += '</tr></thead><tbody>'

    # 数据行
    for _, row in df.head(max_rows).iterrows():
        html += '<tr>'
        for col in df.columns:
            val = row[col]
            # 格式化
            if isinstance(val, float):
                display = f'{val:.6f}'
            elif isinstance(val, (list, tuple, np.ndarray)):
                display = ', '.join(str(v) for v in val[:3])
                if len(val) > 3:
                    display += '...'
            else:
                display = str(val)

            # 着色
            if col_colors and col in col_colors:
                color_fn = col_colors[col]
                display = color_fn(row[col]) if callable(color_fn) else display

            html += f'<td>{display}</td>'
        html += '</tr>'

    html += '</tbody></table>'
    return html


def build_eda_html(psi_detail_df: pd.DataFrame,
                   psi_summary_df: pd.DataFrame,
                   iv_df: pd.DataFrame,
                   eda_df: pd.DataFrame,
                   recommend_df: pd.DataFrame,
                   psi_high_risk_df: Optional[pd.DataFrame] = None,
                   title: str = "EDA Agent 数据探索报告",
                   save_path: Optional[str] = None) -> str:
    """生成完整的 EDA HTML 报告"""

    sections = []

    # ---- CSS ----
    css = """
    <style>
        body { font-family: -apple-system, 'Segoe UI', sans-serif; margin: 30px; background: #f5f6fa; color: #333; }
        h1 { color: #1F4E79; border-bottom: 3px solid #1F4E79; padding-bottom: 8px; }
        h2 { color: #2c3e50; margin-top: 30px; }
        h3 { color: #34495e; margin-top: 20px; }
        .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }
        .summary-card { background: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center; }
        .summary-card .value { font-size: 24px; font-weight: bold; color: #1F4E79; }
        .summary-card .label { font-size: 12px; color: #666; margin-top: 4px; }
        table { background: white; }
        th { padding: 8px 12px; text-align: left; }
        td { padding: 6px 12px; }
        tr:nth-child(even) { background: #f8f9fa; }
        .psi-matrix { font-size: 11px !important; }
        .psi-matrix td { min-width: 70px; text-align: center; }
        .section { background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 20px 0; }
        .tag-ok { background: #e8f5e9; color: #2e7d32; padding: 2px 8px; border-radius: 4px; font-weight: bold; }
        .tag-warn { background: #fff3e0; color: #ef6c00; padding: 2px 8px; border-radius: 4px; font-weight: bold; }
        .tag-danger { background: #ffebee; color: #c62828; padding: 2px 8px; border-radius: 4px; font-weight: bold; }
    </style>
    """

    # ---- 标题 + 摘要 ----
    total_features = len(eda_df) if eda_df is not None else 0
    n_recommended = recommend_df["recommended"].sum() if recommend_df is not None else 0
    n_unstable = len(psi_high_risk_df) if psi_high_risk_df is not None else 0

    summary_cards = f"""
    <div class="summary-grid">
        <div class="summary-card"><div class="value">{total_features}</div><div class="label">特征总数</div></div>
        <div class="summary-card"><div class="value">{n_recommended}</div><div class="label">推荐入模</div></div>
        <div class="summary-card"><div class="value">{n_unstable}</div><div class="label">PSI>0.15 风险特征</div></div>
        <div class="summary-card"><div class="value">{len(psi_detail_df)}</div><div class="label">PSI 逐月对比次数</div></div>
    </div>
    """

    sections.append(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>{css}</head>
<body>
<h1>{title}</h1>
{summary_cards}
""")

    # ---- 1. 特征推荐结果 ----
    sections.append('<div class="section">')
    if recommend_df is not None:
        # 着色
        rec_display = recommend_df.copy()
        rec_display["recommended"] = rec_display["recommended"].apply(
            lambda x: '<span class="tag-ok">✅ 推荐</span>' if x else '<span class="tag-danger">❌ 剔除</span>'
        )
        sections.append(_make_table(rec_display, "1. 特征推荐结果"))
    sections.append('</div>')

    # ---- 2. IV 排名 ----
    sections.append('<div class="section">')
    if iv_df is not None and not iv_df.empty:
        iv_display = iv_df.copy()
        sections.append(_make_table(iv_display, "2. IV 排名（按预测力排序）",
                                    col_colors={"iv": _color_iv}))
    sections.append('</div>')

    # ---- 3. EDA 数据描述 ----
    sections.append('<div class="section">')
    if eda_df is not None and not eda_df.empty:
        eda_display = eda_df.copy()
        # 保留关键列
        keep_cols = [c for c in ["feature", "dtype", "missing_pct", "unique",
                                 "mean", "std", "outlier_pct"] if c in eda_display.columns]
        if keep_cols:
            eda_display = eda_display[keep_cols].round(4)
        sections.append(_make_table(eda_display, "3. 数据描述（EDA）"))
    sections.append('</div>')

    # ---- 4. PSI 汇总 ----
    sections.append('<div class="section">')
    if psi_summary_df is not None and not psi_summary_df.empty:
        sections.append(_make_table(psi_summary_df, "4. PSI 汇总统计",
                                    col_colors={"mean": _color_psi, "max": _color_psi}))

        # PSI > 0.15 风险特征
        if psi_high_risk_df is not None and not psi_high_risk_df.empty:
            sections.append('<div style="margin-top:20px">')
            sections.append(_make_table(psi_high_risk_df, "⚠️ PSI > 0.15 风险特征分析"))
            sections.append('</div>')
        else:
            sections.append('<p style="color:#2e7d32;font-weight:bold">✅ 所有特征 PSI <= 0.15，无风险特征</p>')
    sections.append('</div>')

    # ---- 5. PSI 逐月矩阵（核心可视化） ----
    sections.append('<div class="section">')
    sections.append('<h2>5. PSI 逐月对比矩阵</h2>')

    if psi_detail_df is not None and not psi_detail_df.empty:
        for var in psi_detail_df["var"].unique():
            var_df = psi_detail_df[psi_detail_df["var"] == var]
            sections.append(f'<h3>特征: {var}</h3>')

            for cus in var_df["cus"].unique():
                cus_df = var_df[var_df["cus"] == cus]
                # 构建 pivot 表: 行=mon1, 列=mon2, 值=psi
                pivot = cus_df.pivot_table(index="mon1", columns="mon2",
                                            values="psi", aggfunc="first")
                if pivot.empty:
                    continue

                # 排序月份
                months = sorted(pivot.index.tolist(), reverse=True)
                pivot = pivot.reindex(index=months)
                pivot = pivot.reindex(columns=months[::-1])  # 列正序

                # 渲染为着色表格
                sections.append(f'<h4>客群: {cus}</h4>')
                sections.append('<table class="psi-matrix" border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse;margin-bottom:15px">')

                # 表头
                sections.append('<tr style="background:#1F4E79;color:white">')
                sections.append('<th>mon1\\mon2</th>')
                for col in pivot.columns:
                    sections.append(f'<th>{col}</th>')
                sections.append('</tr>')

                # 数据行
                for idx, row in pivot.iterrows():
                    sections.append('<tr>')
                    sections.append(f'<td style="font-weight:bold;background:#e3f2fd">{idx}</td>')
                    for col in pivot.columns:
                        val = row[col]
                        if pd.isna(val):
                            sections.append('<td>-</td>')
                        else:
                            sections.append(f'<td>{_color_psi(val)}</td>')
                    sections.append('</tr>')

                sections.append('</table>')
    else:
        sections.append('<p>PSI 明细数据为空</p>')

    sections.append('</div>')
    sections.append('</body></html>')

    full_html = '\n'.join(sections)

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(full_html)
        print(f"  HTML 报告已生成: {save_path}")

    return full_html
