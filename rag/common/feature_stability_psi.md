# 特征稳定性监控（PSI）

> 来源: 生产参考代码（reference/psi.py）| 行业 know-how

## 概述

PSI（Population Stability Index）衡量特征分布在参考月份和比较月份之间的偏移程度，是信贷风控中最重要的特征稳定性监控指标。

## 一、PSI 计算方法

### 标准 PSI 公式

```
PSI = Σ((P_comp_i - P_ref_i) * ln(P_comp_i / P_ref_i))
```

### 实现逻辑

参考 `reference/psi.py`，精确复现于 `skills/common/psi.py`：

1. 取频数前 `top_n`（默认 15）的客群分别计算
2. 每个客群内，只保留样本数 > `month_min_count`（默认 2000）的月份
3. 月份降序排列
4. 每个月份作为参考 → `pd.qcut(..., precision=1)` 分 `n_bins` 箱
5. 扩展边界 `[-inf, e0, e1, ..., en, +inf]`，对参考月份和比较月份分别用 `pd.cut` 重分箱
6. 固定参考月份分箱边界，应用到所有比较月份，计算每对 PSI（full pairwise，双向）

### 分箱细节

- 使用 `pd.qcut(retbins=True, duplicates='drop', precision=1)` 获取分箱边界
- 参考月份和比较月份都使用 `pd.cut(bins=[-inf, e0, ..., en, +inf])` 重分箱，保证边界一致
- 比较月份的 bin 分布对齐到参考月份的 bin 顺序，缺失 bin 补 0
- NaN 处理：对 `pd.cut` 结果 `fillna('-999')`，确保缺失值作为独立箱参与计算

### 逐 bin 明细输出

`calc_psi_detail()` 输出格式精确匹配 `reference/psi_tmp1.csv`，包含 13 列：

| 列 | 说明 |
|----|------|
| `code` | 分箱区间，如 `(0.5, 1.5]` |
| `cnt_x` | 参考月份该箱样本数 |
| `rate_x` | 参考月份该箱占比（0 值替换为 0.001） |
| `cnt_y` | 比较月份该箱样本数 |
| `rate_y` | 比较月份该箱占比（0 值替换为 0.001） |
| `y/x` | rate_y / rate_x |
| `ln(y/x)` | ln(rate_y / rate_x) |
| `value` | (rate_y - rate_x) * ln(rate_y / rate_x) |
| `psi` | 该 pair 所有 value 之和（即完整 PSI） |
| `mon1` | 参考月份 |
| `mon2` | 比较月份 |
| `var` | 特征名 |
| `cus` | 客群名 |

每个 (var, cus, mon1, mon2) pair 输出 n_bins+1 行（含缺失箱），psi 列在所有行中填充同一个值。

### 偏移方向分析

`psi_shift_direction()` 对每个高 PSI pair 判断根因方向：

| 方向 | 判断逻辑 |
|------|---------|
| 往低分段 | 低 1/3 bin 的 rate_y - rate_x 变化 > 高 1/3 |
| 往高分段 | 高 1/3 bin 的 rate_y - rate_x 变化 > 低 1/3 |
| 缺失驱动 | 缺失率变化 > 5% 且为主要贡献 |
| 均衡偏移 | 各段变化量均 < 2% |

返回列：`var`, `cus`, `mon1`, `mon2`, `psi`, `direction`, `low_change`, `high_change`, `miss_change`

## 二、相关函数

| 函数 | 说明 |
|------|------|
| `_calc_psi_pairwise_one_feat()` | 单特征 PSI 聚合（一行/pair） |
| `run_psi_cross()` | 批量 wrapper → DataFrame |
| `_calc_psi_detail_one_feat()` | 单特征逐 bin 明细（一行/bin） |
| `calc_psi_detail()` | 批量 wrapper → psi_tmp1.csv 格式 |
| `psi_high_risk_summary()` | PSI > 阈值的高风险特征汇总（含客群和月份明细） |
| `psi_shift_direction()` | 高 PSI pair 偏移方向分析（低分段/高分段/缺失驱动） |

## 三、参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_bins` | 10 | 分箱数 |
| `month_min_count` | 2000 | 每个客群内月份最小样本量（参考 2000） |
| `top_n` | 15 | 取频数前 N 的客群（参考 15） |
