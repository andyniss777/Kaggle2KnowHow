# 理财/量化交易 Kaggle 比赛索引

整理时间：2026-05-31

本目录参照 raw 的用法，先沉淀比赛级原始索引，后续如果要扩展为 `collect.py -> analyze.py -> synthesize.py` 的自动流程，可以按本清单继续补 notebook 抓取与结构化分析。

## 比赛清单

### 1. Jane Street Market Prediction (2020)
- 主办方：Jane Street
- 任务：对每条交易机会预测是否执行交易，输出 `action in {0,1}`
- 数据形态：匿名化高频市场特征，行级交易机会，强时序
- 评估：utility score，直接反映风险调整后的累计交易效用
- 提醒：线上通过 time-series API 逐步喂数，核心约束是绝不能看未来
- 迁移价值：适合沉淀超短周期交易信号、阈值决策、在线推理与效用优化方法

### 2. Jane Street Real-Time Market Data Forecasting (2024)
- 主办方：Jane Street
- 任务：预测 `responder_6`
- 数据形态：真实生产衍生市场数据，样本带权重，时序非平稳
- 评估：sample weighted zero-mean R2
- 提醒：在线 forecasting 阶段用 evaluation API，训练与推理必须面向实时到达数据
- 迁移价值：适合沉淀实时回归、sample weight 建模、分布漂移稳健性方法

### 3. Two Sigma: Using News to Predict Stock Movements (2018)
- 主办方：Two Sigma
- 任务：基于市场数据 + 新闻文本/情绪信息预测未来 10 日 market-adjusted return 的 signed confidence
- 数据形态：多模态，股票面板 + 新闻事件流
- 评估：日度组合收益均值 / 标准差
- 提醒：是双阶段 code competition，第二阶段会在未来数据上重跑 kernel
- 迁移价值：适合沉淀新闻事件因子、文本情绪聚合、事件窗口对齐、组合层目标函数方法

### 4. Ubiquant Market Prediction (2022)
- 主办方：Ubiquant
- 任务：预测投资标的未来收益 `target`
- 数据形态：中国 A 股风格的匿名因子面板，按 `time_id` 分组
- 评估：每个 `time_id` 的 Pearson 相关均值
- 提醒：单值常数预测会被惩罚；核心是横截面排序和截面相关性
- 迁移价值：适合沉淀截面 alpha、分时/分批次归一化、因子去极值与 rank 学习方法

### 5. Optiver Realized Volatility Prediction (2021)
- 主办方：Optiver
- 任务：基于订单簿和成交明细预测未来 10 分钟实现波动率
- 数据形态：高频 order book / trade 微观结构数据，数亿行
- 评估：RMSPE
- 提醒：不是方向预测，而是条件波动率回归；对聚合窗口和 realized volatility 构造非常敏感
- 迁移价值：适合沉淀微观结构特征、滚动统计、异方差目标、内存与算力优化方法

### 6. Optiver Trading at the Close (2023)
- 主办方：Optiver
- 任务：预测收盘集合竞价前最后十分钟的价格变动
- 数据形态：订单簿 + auction book 联合数据
- 评估：MAE
- 提醒：关键不在全日行情，而在 close auction 前的供需失衡与撮合压力
- 迁移价值：适合沉淀 close auction imbalance、最后窗口特征、横截面与时间混合建模方法

### 7. G-Research Crypto Forecasting (2021)
- 主办方：G-Research
- 任务：预测 14 种加密货币未来 15 分钟残差收益
- 数据形态：多资产高频市场序列，强非平稳、相关结构快速变化
- 评估：weighted Pearson correlation
- 提醒：线上是真实未来 crypto 数据，过拟合和 regime shift 风险非常高
- 迁移价值：适合沉淀多资产联合建模、资产间 spillover、市场状态切换与稳健验证方法

### 8. JPX Tokyo Stock Exchange Prediction (2022)
- 主办方：Japan Exchange Group
- 任务：每日对约 2000 只股票排序，构建 long-short 组合
- 数据形态：多表股票面板，价格、财报、交易、期权等联合
- 评估：daily spread return 的 Sharpe ratio
- 提醒：提交的是 `Rank`，不是直接收益值；目标本质是组合排序质量
- 迁移价值：适合沉淀横截面排序、组合构造、财报与价格联合特征、多表时序融合方法

### 9. Hull Tactical - Market Prediction (2025)
- 主办方：Hull Tactical
- 任务：预测 S&P500 仓位，范围 0 到 2
- 数据形态：日频市场数据 + 专有特征，市场时机选择问题
- 评估：带波动率约束的 Sharpe 变体
- 提醒：不是纯预测收益，而是收益与风险约束下的 allocation learning
- 迁移价值：适合沉淀 market timing、allocation regression、风险约束目标设计与后处理方法

## 细分场景映射

### A. 超短周期交易机会筛选
- 代表比赛：Jane Street 2020, Jane Street 2024
- 核心建模对象：逐样本 action 或 responder 预测

### B. 横截面收益排序
- 代表比赛：Ubiquant 2022, JPX 2022
- 核心建模对象：同一时点不同资产的排序/相关性

### C. 微观结构与收盘撮合
- 代表比赛：Optiver 2021, Optiver 2023
- 核心建模对象：盘口、成交、auction imbalance 对短期波动/价格的影响

### D. 新闻与事件驱动选股
- 代表比赛：Two Sigma News 2018
- 核心建模对象：文本事件到资产收益的映射

### E. 多资产高频联动
- 代表比赛：G-Research Crypto 2021
- 核心建模对象：跨币种联动与 regime shift

### F. 市场时机与仓位控制
- 代表比赛：Hull Tactical 2025
- 核心建模对象：仓位、杠杆、风险约束下的动态配置