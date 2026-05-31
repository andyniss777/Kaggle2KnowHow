"""多特征场景 PSI 筛选 — 从全量特征中过滤不稳定特征

先用 common/psi 计算 pairwise PSI，再用阈值筛选出高 PSI 特征。
与 IV 独立，不互为替代。

独立执行时保存 psi_detail.csv 供下游 s3/s4/s5/s6 消费。
"""
import os
import numpy as np
import pandas as pd

from skills.common import psi as psi_common


# ── 默认路径（优先取环境变量 DATA_PATH） ──
DEFAULT_DATA_PATH = os.environ.get(
    "DATA_PATH", "reference/多个特征建模数据/merge_data_test"
)

# ── PSI 筛选参数 ──
PSI_THRESHOLD = 0.15
PSI_MIN_UT = 3


def get_out_dir() -> str:
    """取输出目录: report/{PROJECT_NAME}/，由 run_pipeline.py 注入"""
    project = os.environ.get('PROJECT_NAME', 'default')
    out_dir = f"report/{project}"
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def screen_by_psi(
    df: pd.DataFrame, features: list,
    seg_col: str = "user_type",
    mon_col: str = "mon",
    n_bins: int = 10,
    month_min_count: int = 2000,
    top_n: int = 15,
    psi_threshold: float = 0.15,
) -> dict:
    """PSI 筛选：先计算全量 Pairwise PSI，再汇总高风险特征

    Args:
        df: 输入数据
        features: 全量特征列表
        seg_col: 客群字段
        mon_col: 月份字段
        n_bins: 分箱数
        month_min_count: 每个客群内月份最小样本量
        top_n: 取频数前 N 的客群
        psi_threshold: PSI 阈值, 默认 0.15

    Returns:
        dict:
          detail: 全量 PSI 明细 DataFrame
          high_risk: PSI > 阈值的特征汇总
          passed: PSI 稳定（未被标记为高风险）的特征列表
          flagged: 高风险特征列表
    """
    psi_detail_bin = psi_common.calc_psi_detail(
        df, features, seg_col=seg_col, mon_col=mon_col,
        n_bins=n_bins, month_min_count=month_min_count, top_n=top_n,
    )
    # 从 bin 明细 deduplicate 得到聚合 PSI（每 pair 一行，列名匹配下游 cus/mon1/mon2）
    psi_detail = psi_detail_bin[['var', 'cus', 'mon1', 'mon2', 'psi']].drop_duplicates()

    # psi_high_risk_summary 期望 user_type/mon_ref → 临时映射
    high_risk = psi_common.psi_high_risk_summary(
        psi_detail.rename(columns={'cus': 'user_type', 'mon1': 'mon_ref'}),
        threshold=psi_threshold,
    )

    flagged = high_risk['var'].tolist() if not high_risk.empty else []
    passed = [f for f in features if f not in flagged]

    return {
        'detail': psi_detail,
        'detail_bin': psi_detail_bin,
        'high_risk': high_risk,
        'passed': passed,
        'flagged': flagged,
    }


def main():
    from datetime import datetime
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    out_dir = get_out_dir()
    print(f"[{ts}] ===== s2: PSI 计算与筛选 =====")
    print(f"  输出目录: {out_dir}/")

    # 1. 加载数据
    print(f"\n[1/3] 加载数据: {DEFAULT_DATA_PATH}")
    df = pd.read_parquet(DEFAULT_DATA_PATH)

    # 特征列：优先从 s1 产出的 feature_columns.json 读取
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

    # 2. 计算 PSI（先客群 → 再月份 → 再特征）
    print(f"\n[2/3] 计算 PSI...")
    print(f"  客群: {df['user_type'].nunique()}, 月份: {df['mon'].nunique()}")
    print(f"  这步可能较慢（{len(all_feas)} 个特征 × pairwise 月份）...")
    t0 = datetime.now()
    result = screen_by_psi(df, all_feas)
    elapsed = (datetime.now() - t0).total_seconds()

    detail = result['detail']
    high_risk = result['high_risk']
    print(f"  PSI 明细行数: {len(detail)}")
    print(f"  高风险特征（PSI >= {PSI_THRESHOLD} 且 ≥{PSI_MIN_UT} 客群）: {len(high_risk)} 个")
    print(f"  稳定特征: {len(result['passed'])} 个")
    print(f"  耗时: {elapsed:.0f}s")

    # ── 高风险特征汇总（日志输出） ──
    if not high_risk.empty:
        print(f"\n  ⚠ 高风险特征（PSI >= {PSI_THRESHOLD}, 覆盖 ≥{PSI_MIN_UT} 客群）:")
        print(f"  {'特征':20s} {'覆盖客群':>6s} {'覆盖月份':>6s} {'Max PSI':>8s}")
        print(f"  {'-'*44}")
        for _, row in high_risk.head(15).iterrows():
            n_ut = int(row.get('n_ut', 0))
            n_mon = int(row.get('n_mon', 0))
            max_psi = row.get('max_psi', 0)
            print(f"  {row['var']:20s} {n_ut:6d} {n_mon:6d} {max_psi:8.4f}")
        if len(high_risk) > 15:
            print(f"  ... 还有 {len(high_risk) - 15} 个")
    else:
        print(f"  ✅ 无高风险特征")

    psi_detail_bin = result['detail_bin']

    # 3. 保存结果
    print(f"\n[3/3] 保存结果...")

    # 3a. PSI 明细（pairwise 聚合，从 bin 明细 dedup）
    detail_path = os.path.join(out_dir, "psi_detail.csv")
    detail.to_csv(detail_path, index=False, encoding='utf-8-sig')
    mb = os.path.getsize(detail_path) / 1024 / 1024 if os.path.exists(detail_path) else 0
    print(f"  PSI 明细: {detail_path} ({mb:.0f}MB)")

    # 3b. PSI 分箱明细（per-bin）
    detail_bin_path = os.path.join(out_dir, "psi_detail_bin.csv")
    psi_detail_bin.to_csv(detail_bin_path, index=False, encoding='utf-8-sig')
    mb_bin = os.path.getsize(detail_bin_path) / 1024 / 1024 if os.path.exists(detail_bin_path) else 0
    print(f"  PSI 分箱明细: {detail_bin_path} ({mb_bin:.0f}MB)")

    # 3c. PSI 高风险汇总
    high_risk_path = os.path.join(out_dir, "psi_high_risk.csv")
    if not high_risk.empty:
        high_risk.to_csv(high_risk_path, index=False, encoding='utf-8-sig')
        print(f"  PSI 高风险汇总: {high_risk_path}")
    else:
        print(f"  无高风险特征，跳过保存")

    # 3d. PSI >= PSI_THRESHOLD 特征的客群覆盖数分布
    high_psi_detail = detail[detail['psi'] >= PSI_THRESHOLD].copy()
    if not high_psi_detail.empty:
        gg = high_psi_detail.groupby('var').agg(
            cus=('cus', 'unique'),
            cus_nunique=('cus', 'nunique'),
        ).reset_index()

        cus_dist = gg['cus_nunique'].describe(
            percentiles=np.arange(0, 1.1, 0.1).tolist()
        ).reset_index()
        cus_dist.columns = ['stat', 'cus_nunique']
        print(f"\n  PSI >= {PSI_THRESHOLD} 特征数: {len(gg)}")
        print(f"  各特征覆盖客群数分布（describe）:")
        for _, row in cus_dist.iterrows():
            val = row['cus_nunique']
            if row['stat'] == 'count':
                print(f"    {row['stat']:>10s}: {int(val)}")
            elif row['stat'] in ('min', 'max') or '%' in row['stat']:
                print(f"    {row['stat']:>10s}: {val:.0f}")
            else:
                print(f"    {row['stat']:>10s}: {val:.4f}")

        desc_path = os.path.join(out_dir, "high_psi_describe.csv")
        cus_dist.to_csv(desc_path, index=False, encoding='utf-8-sig', float_format='%.4f')
        print(f"  高 PSI 客群覆盖数分布: {desc_path}")
    else:
        print(f"\n  无 PSI >= {PSI_THRESHOLD} 的特征")

    print(f"\n  ==== s2 完成 ====")


if __name__ == "__main__":
    main()
