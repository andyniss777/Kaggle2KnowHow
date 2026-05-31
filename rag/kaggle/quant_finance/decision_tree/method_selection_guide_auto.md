# 量化建模方法选择指南（自动版）

## 说明

本文档基于当前已抽取的量化 Kaggle Notebook 结果自动整理，用于把问题快速路由到更合适的验证、建模与执行框架。

## 先看输出对象

### 1. 输出是 action 或带阈值的交易决策

- 优先考虑 Jane Street 一类问题。
- 训练目标不能只盯住普通回归误差，要同时考虑 utility、sample weight、thresholding。
- 验证优先用时间切分或 purged split，避免把未来 market regime 泄漏进训练集。
- 执行层需要单独设计阈值、裁剪和仓位约束。

### 2. 输出是截面 rank 或每日股票排序

- 优先考虑 JPX、Ubiquant 一类问题。
- 建模可以从 LightGBM、XGBoost、Ridge 开始，但评价必须对齐 rank/pearson/spearman 类指标。
- 特征上优先做 lag、rolling、cross-sectional rank normalization。
- 后处理通常比单点预测更重要，尤其是排序稳定性和组合构建。

### 3. 输出是连续值回归或波动率预测

- 优先考虑 Optiver realized volatility、部分多资产回归任务。
- 先确认目标是价格、收益率、responder 还是 realized volatility。
- 验证建议保留严格时序切分，并检查窗口重叠带来的信息泄漏。
- 若是高频或 order book 数据，优先围绕 imbalance、spread、depth、rolling volatility 构特征。

### 4. 输出是 allocation / leverage / portfolio weight

- 优先考虑 Hull tactical market prediction 一类问题。
- 核心不是单点预测精度，而是收益风险比、回撤控制和仓位约束。
- 建模可用树模型、线性模型或小型神经网络，但必须把 post-processing 当成主流程的一部分。
- 验证中要记录策略级指标，而不是只看点预测误差。

## 再看数据形态

### 1. Order book / auction / trade 级数据

- 典型场景：Optiver 高频、收盘竞价问题。
- 首选特征：imbalance、matched size、bid/ask spread、rolling volatility、相邻时间差分。
- 模型以 LightGBM/XGBoost 为稳健基线，必要时再上神经网络。
- 首先排查的是时间重叠和微结构泄漏。

### 2. 多资产 panel 数据

- 典型场景：G-Research、JPX、Ubiquant。
- 需要同时处理时间维和截面维，不能只把它当静态表格回归。
- 推荐先做 asset 内 lag/rolling，再做横截面 rank、demean、z-score。
- 验证必须避免同一天或同窗口信息穿透。

### 3. News + market 混合数据

- 典型场景：Two Sigma Financial News。
- 先分清文本侧、事件侧、价格侧分别提供什么信号。
- 适合先搭 tabular baseline，再决定是否引入文本 embedding 或事件聚合。
- 最大风险是事件时间对齐错误和未来新闻泄漏。

## 最后看约束条件

### 1. 有在线推理 API

- 推理逻辑必须能增量更新。
- 训练时就要模拟线上只看到过去数据的状态。
- 特征工程避免依赖全局统计量，必要时改成 rolling/expanding 版本。

### 2. 有 sample weight / utility

- 训练、验证、阈值选择必须同时纳入权重。
- 如果只优化普通 RMSE/AUC，离线好看但线上常常错位。

### 3. 重点在执行层而非模型层

- 先把 rank normalization、clipping、thresholding、ensemble blending 跑顺。
- 量化比赛里，后处理经常比换更复杂模型更有效。

## 快速路由表

| 问题特征 | 首选路线 |
| --- | --- |
| action + sample weight + online API | Jane Street 风格：time split + weighted objective + thresholding |
| daily cross-sectional rank | JPX/Ubiquant 风格：截面特征 + 排序指标对齐 |
| 高频 order book 回归 | Optiver 风格：微结构特征 + 严格时序验证 |
| 多资产收益预测 | G-Research 风格：asset 内时序特征 + 截面标准化 |
| 组合权重/杠杆决策 | Hull 风格：策略指标 + 风险约束 + post-processing |

## 当前限制

- 本文档基于离线启发式抽取结果生成，适合做第一层决策，不替代后续人工精修。
- 如果后续补齐 API key，建议重跑 analyze/synthesize 流程获得更细粒度的方法归纳。