# 量化交易 Kaggle 方法选择指南

## 决策树总览

1. 先看输出对象
   - 如果输出是 `action`：走交易筛选路线
   - 如果输出是 `Rank` 或以相关性为主：走横截面排序路线
   - 如果输出是连续 `target / responder`：走回归路线
   - 如果输出是 `allocation`：走仓位控制路线

2. 再看数据频率
   - 日频：优先做 regime、趋势、波动、仓位约束
   - 分钟/秒级：优先做窗口聚合、盘口和成交结构
   - 事件流：优先做事件窗口与资产映射

3. 再看评估指标
   - Sharpe / utility：模型后处理必须进入主流程
   - Pearson / rank：优先保证单调与截面排序
   - MAE / RMSPE / weighted R2：先保证点预测稳定，再分组校准

## 分支 A：action / utility 类

代表比赛：Jane Street 2020

- 特征：盘口状态、多窗口滚动、样本权重相关过滤
- 验证：purged time split
- 模型：加权回归或二分类
- 后处理：阈值搜索、极值裁剪、按日稳健化

## 分支 B：连续 responder 回归

代表比赛：Jane Street 2024

- 特征：匿名特征稳定性筛选、样本权重、时间块漂移特征
- 验证：expanding window
- 模型：weighted GBDT / MLP
- 后处理：零均值校准、分时段校准

## 分支 C：横截面排序

代表比赛：Ubiquant, JPX

- 特征：每期截面标准化、资产内 rolling、行业中性化
- 验证：按日期切分
- 模型：GBDT 回归 / ranking
- 后处理：rank、分位数组合、暴露控制

## 分支 D：微观结构

代表比赛：Optiver 2021, Optiver 2023

- 特征：spread、imbalance、wap、多窗口统计、auction 特征
- 验证：时间后推 + 分股票检查
- 模型：GBDT 回归
- 后处理：clip、group calibration

## 分支 E：新闻事件驱动

代表比赛：Two Sigma News

- 特征：事件窗口聚合 + 市场状态交互
- 验证：事件时间切分
- 模型：文本聚合特征 + GBDT
- 后处理：按资产/行业置信度校准

## 分支 F：多资产联动 / 仓位控制

代表比赛：G-Research, Hull Tactical

- 特征：资产内 lag + 跨资产联动 + regime 特征
- 验证：时间块 + regime 分层
- 模型：GBDT / 混合模型
- 后处理：allocation clipping、smoothing、波动目标控制

## 快速选型表

| 数据场景 | 推荐特征 | 推荐验证 | 推荐模型 | 必做后处理 |
|---|---|---|---|---|
| 高频 action | 盘口 + 多窗口 | purged split | 加权 GBDT | 阈值搜索 |
| 横截面 rank | 截面标准化 + rolling | 按日期切分 | GBDT | rank 化 |
| 波动率预测 | 微观结构聚合 | 时序后推 | GBDT/CatBoost | 极值裁剪 |
| 新闻事件 | 事件聚合 + 市场交互 | 事件切分 | GBDT | 置信度校准 |
| 多资产收益 | lag + cross-asset | time split | GBDT | rank/corr 后处理 |
| 仓位分配 | 市场 regime + 风险因子 | regime split | 回归模型 | clipping + smoothing |