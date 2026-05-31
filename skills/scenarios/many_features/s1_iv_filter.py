"""多特征场景 IV 筛选

提供 IV 阈值筛选 + IV×PSI 交叉分析。
IV 和 PSI 是独立维度，不互为替代。

独立执行时保存 df_iv.csv 供下游 s3 消费。
"""

import os
import pandas as pd
from typing import Optional, Union

from skills.common import iv as iv_common
from skills.common import toad as toad_common


# ── 默认路径（优先取环境变量 DATA_PATH） ──
DEFAULT_DATA_PATH = os.environ.get(
    "DATA_PATH", "reference/多个特征建模数据/merge_data_test"
)


def get_out_dir() -> str:
    """取输出目录: report/{PROJECT_NAME}/，由 run_pipeline.py 注入"""
    project = os.environ.get('PROJECT_NAME', 'default')
    out_dir = f"report/{project}"
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def screen_by_iv(
    df: pd.DataFrame, features: list, label_col: str = 'label',
    iv_threshold: float = 0.02,
    out_dir: str = 'report',
) -> dict:
    """IV 筛选：计算 IV 并按阈值过滤

    Args:
        df: 含特征和 label 的数据
        features: 特征列表
        label_col: label 列名
        iv_threshold: IV 阈值, 默认 0.02
        out_dir: 输出目录

    Returns:
        dict:
          detail: IV 分箱明细
          summary: IV 汇总（按 total_iv 降序）
          passed: IV > 阈值的特征列表
          dropped: IV ≤ 阈值的特征列表
    """
    detail = iv_common.calc_iv(df, features, label_col=label_col, out_dir=out_dir)
    summary = iv_common.calc_iv_summary(detail)

    passed_df = iv_common.filter_by_iv(summary, threshold=iv_threshold)
    dropped_df = summary[summary['total_iv'] <= iv_threshold]

    return {
        'detail': detail,
        'summary': summary,
        'passed': passed_df['var'].tolist(),
        'dropped': dropped_df['var'].tolist(),
    }


def cross_iv_psi(
    iv_summary: pd.DataFrame,
    psi_high_risk: pd.DataFrame,
    iv_col: str = 'total_iv',
    var_col: str = 'var',
) -> pd.DataFrame:
    """IV × PSI 交叉分析：识别 IV 高但 PSI 不稳定的特征

    Args:
        iv_summary: IV 汇总（含 var, total_iv）
        psi_high_risk: PSI 高风险汇总（含 var, n_ut, n_mon）
        iv_col: IV 列名
        var_col: 特征列名

    Returns:
        DataFrame: 交叉分析结果
    """
    if psi_high_risk.empty:
        return pd.DataFrame(columns=[var_col, iv_col, 'n_ut', 'n_mon'])

    merged = iv_summary.merge(
        psi_high_risk[[var_col, 'n_ut', 'n_mon']],
        on=var_col, how='inner',
    )
    merged = merged.sort_values(iv_col, ascending=False).reset_index(drop=True)
    return merged


def main():
    from datetime import datetime
    import numpy as np
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    out_dir = get_out_dir()
    print(f"[{ts}] ===== s1: IV 计算与筛选 =====")
    print(f"  输出目录: {out_dir}/")

    # ── 1. 加载数据 ──
    print(f"\n[1/5] 加载数据: {DEFAULT_DATA_PATH}")
    df = pd.read_parquet(DEFAULT_DATA_PATH)

    # 特征列：优先从之前保存的 feature_columns.json 读取，否则默认按 R340 前缀
    fea_json = os.path.join(out_dir, "feature_columns.json")
    if os.path.exists(fea_json):
        import json
        with open(fea_json, "r") as f:
            all_feas = json.load(f)
        print(f"  从 feature_columns.json 加载 {len(all_feas)} 个特征")
    else:
        all_feas = [c for c in df.columns if c.startswith("R340")]
        print(f"  [默认] 按 R340 前缀匹配 {len(all_feas)} 个特征")
    print(f"  Shape: {df.shape}")

    # ── 2. TOAD 特征质量检测（第一步：看缺失率） ──
    print(f"\n[2/5] TOAD 特征质量检测...")
    t0 = datetime.now()
    detect_df = toad_common.run_detect(df, columns=all_feas)
    elapsed_toad = (datetime.now() - t0).total_seconds()
    print(f"  耗时: {elapsed_toad:.0f}s")
    # missing 列是 '8.27%' 格式 → 转数值
    detect_df['missing'] = detect_df['missing'].str.rstrip('%').astype(float) / 100

    # 2a. missing_rate 十分位分布
    miss_dist = detect_df['missing'].describe(
        percentiles=np.arange(0, 1.1, 0.1).tolist()
    ).reset_index()
    miss_dist.columns = ['percentile', 'missing_rate']
    print(f"\n  缺失率分布（describe）:")
    for _, row in miss_dist.iterrows():
        val = row['missing_rate']
        pct_keys = {'mean', 'std', 'min', 'max', '0%', '10%', '20%', '30%', '40%',
                    '50%', '60%', '70%', '80%', '90%', '100%'}
        if isinstance(val, (int, float)) and row['percentile'] in pct_keys:
            print(f"    {row['percentile']:>10s}: {val:.4%}")
        else:
            print(f"    {row['percentile']:>10s}: {val}")

    # 2b. 列出缺失率 > 99% 的特征
    high_miss = detect_df[detect_df['missing'] > 0.99].sort_values('missing', ascending=False)
    high_miss_list = high_miss.index.tolist()
    print(f"\n  缺失率 > 99%: {len(high_miss_list)} 个特征")
    for fea in high_miss_list[:20]:
        print(f"    {fea:20s} missing={detect_df.loc[fea, 'missing']:.2%}")
    if len(high_miss_list) > 20:
        print(f"    ... 还有 {len(high_miss_list) - 20} 个")
    # 同时打印缺失率最低的 5 个特征
    low_miss = detect_df.nsmallest(5, 'missing')
    print(f"\n  缺失率最低 5 个特征:")
    for fea, row in low_miss.iterrows():
        print(f"    {fea:20s} missing={row['missing']:.2%}")

    # ── 3. 去掉缺失率 > 99% 的特征 ──
    filtered_feas = [f for f in all_feas if f not in high_miss_list]
    dropped_by_miss = len(all_feas) - len(filtered_feas)
    print(f"\n[3/5] 去掉缺失率 > 99% 的特征: {dropped_by_miss} 个被剔除, 剩余 {len(filtered_feas)} 个特征")
    # 保存最终特征列供下游步骤使用
    import json
    with open(os.path.join(out_dir, "feature_columns.json"), "w") as f:
        json.dump(filtered_feas, f)
    print(f"  特征列已保存: {os.path.join(out_dir, 'feature_columns.json')}")

    # ── 4. 对剩余特征计算 IV ──
    print(f"\n[4/5] 计算 IV（剩余 {len(filtered_feas)} 个特征）...")
    result = screen_by_iv(df, filtered_feas, out_dir=out_dir)

    summary = result['summary']
    print(f"  IV 特征汇总: {len(summary)}")
    print(f"  IV > 0.02: {len(result['passed'])} 个特征通过")
    print(f"  IV ≤ 0.02: {len(result['dropped'])} 个特征被筛掉")

    # ── 5. 保存产出 ──
    print(f"\n[5/5] 保存产出...")

    # 5a. TOAD 检测
    toad_path = os.path.join(out_dir, "df_toad_detect.csv")
    detect_df.to_csv(toad_path, encoding='utf-8-sig')
    print(f"  TOAD 检测: {toad_path}")

    # 5b. missing_rate 十分位分布
    miss_dist_path = os.path.join(out_dir, "df_missing_distribution.csv")
    miss_dist.to_csv(miss_dist_path, index=False, encoding='utf-8-sig', float_format='%.6f')
    print(f"  缺失率分布: {miss_dist_path}")

    # 5c. IV 明细（scorecard 分箱输出）
    detail_path = os.path.join(out_dir, "df_iv_detail.csv")
    result['detail'].to_csv(detail_path, index=False, encoding='utf-8-sig')
    print(f"  IV 分箱明细: {detail_path} ({result['detail'].shape[0]:,} 行)")

    # 5d. IV 汇总
    iv_path = os.path.join(out_dir, "df_iv.csv")
    summary.to_csv(iv_path, index=False, encoding='utf-8-sig')
    print(f"  IV 特征汇总: {iv_path} ({summary.shape[0]} 个特征)")

    # 5e. IV 十份位分布
    iv_dist = summary['total_iv'].describe(
        percentiles=np.arange(0, 1.1, 0.1).tolist()
    ).reset_index()
    iv_dist.columns = ['percentile', 'total_iv']
    dist_path = os.path.join(out_dir, "df_iv_distribution.csv")
    iv_dist.to_csv(dist_path, index=False, encoding='utf-8-sig', float_format='%.6f')
    print(f"  IV 十份位分布: {dist_path}")
    print(f"\n  total_iv 分布:")
    for _, row in iv_dist.iterrows():
        print(f"    {row['percentile']:>10s}: {row['total_iv']:.6f}")


if __name__ == "__main__":
    main()
