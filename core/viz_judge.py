"""JudgeAgent 评审报告 HTML 渲染"""
import os
import json
import datetime


def build_judge_html(diff_result: dict, attribution_result: dict,
                     risk_result: dict, fusion_result: dict,
                     validation_result: dict, dev_report: dict,
                     kaggle_report: dict, save_path: str):
    """渲染裁判评审 HTML 报告"""

    # 风险仪表盘
    risks = risk_result.get("risks", [])
    risk_cards = ""
    for r in risks:
        color = {"red": "#e74c3c", "yellow": "#f39c12", "green": "#27ae60"}.get(r["level"], "#95a5a6")
        risk_cards += f"""
    <div class="risk-card" style="border-left:4px solid {color}">
      <strong style="color:{color}">[{r['type']}]</strong> {r['detail']}
    </div>"""

    # 性能对比表
    perf = diff_result.get("performance", {}).get("per_segment", {})
    perf_rows = ""
    for seg, vals in sorted(perf.items()):
        winner = "dev" if vals.get("dev_auc_oot", 0) > vals.get("kaggle_auc_oot", 0) else "kaggle"
        perf_rows += f"""
    <tr>
      <td>{seg}</td>
      <td>{vals.get('dev_auc_oot', 0):.4f}</td>
      <td>{vals.get('kaggle_auc_oot', 0):.4f}</td>
      <td>{vals.get('dev_gap', 0):.4f}</td>
      <td>{vals.get('kaggle_gap', 0):.4f}</td>
      <td>{'✅' if abs(vals.get('dev_auc_oot', 0) - vals.get('kaggle_auc_oot', 0)) < 0.02 else f'🏆 {winner}'}</td>
    </tr>"""

    # 特征差异
    feat = diff_result.get("features", {})
    kaggle_only = feat.get("kaggle_only", [])[:10]
    dev_only = feat.get("dev_only", [])[:10]
    both = feat.get("both_used", [])[:10]

    # 归因结果
    attr_items = attribution_result.get("items", [])
    attr_rows = ""
    for item in attr_items:
        cat = item.get("category", "?")
        cat_label = {"A": "Kaggle过于激进", "B": "dev过于保守", "C": "合理差异", "D": "值得深挖"}
        cat_color = {"A": "#e74c3c", "B": "#f39c12", "C": "#27ae60", "D": "#3498db"}
        attr_rows += f"""
    <tr>
      <td><span style="background:{cat_color.get(cat, '#95a5a6')};color:#fff;padding:2px 6px;border-radius:3px;font-size:11px">{cat_label.get(cat, cat)}</span></td>
      <td>{item.get('dimension', '')}</td>
      <td>{item.get('description', '')}</td>
      <td style="font-size:12px">{item.get('reason', '')}</td>
      <td style="font-size:12px">{item.get('suggestion', '')}</td>
    </tr>"""

    # 融合方案
    fusion_params = fusion_result.get("recommended_params", {})
    params_html = ""
    for k, v in fusion_params.items():
        params_html += f"<span class='param-badge'><b>{k}</b>: {v}</span>\n      "

    fusion_features = fusion_result.get("recommended_features", [])
    fusion_feat_html = ""
    for f in fusion_features:
        fusion_feat_html += f"<span class='feat-badge'>{f}</span>\n      "

    checkpoints = fusion_result.get("human_checkpoints", [])
    cp_html = ""
    for cp in checkpoints:
        cp_html += f"<li class='checkpoint-item'>{cp}</li>\n"

    summary = fusion_result.get("summary", "")
    validation = validation_result or {}
    val_html = ""
    if validation.get("validated"):
        val_html = f"""
    <div class="card">
      <h3>融合验证结果</h3>
      <table>
        <tr><th>指标</th><th>值</th></tr>
        <tr><td>Train AUC</td><td>{validation.get('train_auc', 'N/A')}</td></tr>
        <tr><td>OOT AUC</td><td>{validation.get('oot_auc', 'N/A')}</td></tr>
        <tr><td>Gap</td><td>{validation.get('gap', 'N/A')}</td></tr>
      </table>
    </div>"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>裁判评审报告 — Judge Report</title>
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:#f5f6fa; color:#2c3e50; padding:20px; }}
  .container {{ max-width:1200px; margin:0 auto; }}
  .header {{ background:linear-gradient(135deg,#667eea,#764ba2); color:#fff; padding:30px; border-radius:12px; margin-bottom:20px; }}
  .header h1 {{ font-size:24px; margin-bottom:5px; }}
  .header .subtitle {{ opacity:0.9; font-size:14px; }}
  .summary-bar {{ display:flex; gap:15px; margin-bottom:20px; }}
  .summary-item {{ flex:1; background:#fff; padding:20px; border-radius:10px; box-shadow:0 2px 8px rgba(0,0,0,0.08); text-align:center; }}
  .summary-item .value {{ font-size:28px; font-weight:bold; color:#2c3e50; }}
  .summary-item .label {{ font-size:12px; color:#95a5a6; margin-top:4px; }}
  .card {{ background:#fff; border-radius:10px; padding:20px; margin-bottom:16px; box-shadow:0 2px 8px rgba(0,0,0,0.08); }}
  .card h2 {{ font-size:16px; margin-bottom:12px; padding-bottom:8px; border-bottom:2px solid #f0f0f0; }}
  .card h3 {{ font-size:14px; margin-bottom:8px; color:#666; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; text-align:center; border-bottom:1px solid #f0f0f0; }}
  th {{ background:#f8f9fa; font-weight:600; color:#555; }}
  tr:hover {{ background:#f8f9fa; }}
  .risk-card {{ padding:10px 14px; margin-bottom:6px; border-radius:6px; background:#f8f9fa; font-size:13px; }}
  .feat-card {{ display:flex; flex-wrap:wrap; gap:8px; padding:10px; }}
  .feat-group {{ flex:1; min-width:200px; }}
  .feat-group h3 {{ font-size:12px; color:#666; margin-bottom:5px; }}
  .param-badge {{ display:inline-block; background:#e8f4fd; color:#2980b9; padding:2px 8px; border-radius:4px; margin:2px; font-size:12px; }}
  .feat-badge {{ display:inline-block; background:#f0f0f0; color:#555; padding:2px 8px; border-radius:4px; margin:2px; font-size:11px; }}
  .checkpoint-item {{ padding:8px 12px; margin:4px 0; background:#fff8e1; border-radius:4px; font-size:13px; list-style:none; }}
  .checkpoint-item::before {{ content:"🔔 "; }}
  .attribution-badge {{ display:inline-block; padding:2px 8px; border-radius:3px; font-size:11px; color:#fff; }}
  .summary-text {{ font-size:15px; padding:12px; background:#f0f8f0; border-radius:6px; margin-top:10px; }}
  @media (max-width:768px) {{ .summary-bar {{ flex-direction:column; }} .feat-card {{ flex-direction:column; }} }}
</style>
</head>
<body>
<div class="container">

<div class="header">
  <h1>📋 裁判评审报告</h1>
  <div class="subtitle">生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp; 对比 dev_agent vs kaggle_agent</div>
</div>

<div class="summary-bar">
  <div class="summary-item">
    <div class="value" style="color:#3498db">{diff_result.get('performance', {}).get('dev_overall_auc', 0):.4f}</div>
    <div class="label">dev_agent OOT AUC</div>
  </div>
  <div class="summary-item">
    <div class="value" style="color:#e67e22">{diff_result.get('performance', {}).get('kaggle_overall_auc', 0):.4f}</div>
    <div class="label">kaggle_agent OOT AUC</div>
  </div>
  <div class="summary-item">
    <div class="value" style="color:#27ae60">{len(diff_result.get('features', {}).get('both_used', []))}</div>
    <div class="label">共同特征数</div>
  </div>
  <div class="summary-item">
    <div class="value" style="color:#e74c3c">{risk_result.get('risk_count', 0)}</div>
    <div class="label">风险项</div>
  </div>
</div>

<div class="card">
  <h2>合并建议</h2>
  <div class="summary-text">{summary or '等待融合方案...'}</div>
</div>

<div class="card">
  <h2>1️⃣ 特征差异</h2>
  <div class="feat-card">
    <div class="feat-group">
      <h3>共同特征 ({feat.get('dev_count', 0)})</h3>
      {" ".join(f"<span class='feat-badge' style='background:#e8f8e8'>{f}</span>" for f in both)}
    </div>
    <div class="feat-group">
      <h3>kaggle_agent 独有 ({feat.get('kaggle_count', 0) - len(both)})</h3>
      {" ".join(f"<span class='feat-badge' style='background:#fde8e8'>{f}</span>" for f in kaggle_only)}
    </div>
    <div class="feat-group">
      <h3>dev_agent 独有 ({feat.get('dev_count', 0) - len(both)})</h3>
      {" ".join(f"<span class='feat-badge' style='background:#e8e8fd'>{f}</span>" for f in dev_only)}
    </div>
  </div>
</div>

<div class="card">
  <h2>2️⃣ 性能对比</h2>
  <table>
    <thead><tr><th>客群</th><th>dev AUC OOT</th><th>kaggle AUC OOT</th><th>dev Gap</th><th>kaggle Gap</th><th>对比</th></tr></thead>
    <tbody>{perf_rows}</tbody>
  </table>
</div>

<div class="card">
  <h2>3️⃣ 差异归因</h2>
  <table>
    <thead><tr><th>类别</th><th>维度</th><th>描述</th><th>原因</th><th>建议</th></tr></thead>
    <tbody>{attr_rows or '<tr><td colspan="5" style="color:#999">等待归因分析...</td></tr>'}</tbody>
  </table>
</div>

<div class="card">
  <h2>4️⃣ 风险仪表盘</h2>
  {risk_cards or '<p style="color:#999">等待风险检查...</p>'}
</div>

<div class="card">
  <h2>5️⃣ 融合方案</h2>
  <h3>推荐参数</h3>
  <div style="margin-bottom:12px">{params_html or '<span style="color:#999">等待融合方案...</span>'}</div>
  <h3>推荐特征</h3>
  <div style="margin-bottom:12px">{fusion_feat_html or '<span style="color:#999">等待融合方案...</span>'}</div>
  <h3>需要人工确认的点</h3>
  <ul>{cp_html or '<li style="color:#999">无</li>'}</ul>
</div>

{val_html}

</div>
</body>
</html>"""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(html)
