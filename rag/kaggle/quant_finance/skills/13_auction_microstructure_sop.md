# 收盘集合竞价与盘口微观结构建模方法论 (SOP)

> 来源：Optiver Realized Volatility Prediction 2021、Optiver Trading at the Close 2023、Jane Street 高频比赛综合沉淀
> 适用场景：收盘前价格预测、短周期波动率预测、订单簿不平衡建模

---

## 一、问题定义与目标

- **目标变量**：未来短窗口价格变化、未来 10 分钟 realized volatility、close auction 相关目标
- **评估指标**：MAE / RMSPE / 策略型 proxy
- **核心对象**：盘口和撮合机制本身，而不是传统日频 alpha 因子

---

## 二、数据采集与预处理

### 2.1 数据源矩阵

| 数据源 | 典型字段 | 信息价值 | 获取难度 |
|---|---|---|---|
| top-of-book | bid/ask price、size | ★★★★★ | 低 |
| depth book | 多档挂单量 | ★★★★★ | 中 |
| trade print | 成交价格、成交量、方向 | ★★★★ | 中 |
| auction book | matched size、imbalance、reference price | ★★★★★ | 中 |

### 2.2 预处理原则

- 统一时间桶，保证每个窗口统计完整
- 对停牌、无交易、极低流动性样本单独打标
- 对不同股票流动性差异做分组归一化

---

## 三、特征工程体系

### 3.1 价格与价差特征

- spread
- mid price
- wap
- microprice
- reference price gap

### 3.2 订单不平衡特征

- bid/ask size imbalance
- auction imbalance
- unmatched volume ratio
- side pressure change

### 3.3 动态变化特征

- last minus mean
- slope
- diff
- rolling std
- jump count

### 3.4 多窗口特征

- 10 秒
- 30 秒
- 60 秒
- 最后 5 分钟
- 全部最后 10 分钟

---

## 四、验证策略

- 时间后推验证
- 股票分组稳定性验证
- 流动性分层验证
- 高波 / 低波 regime 验证

---

## 五、模型配置

### 5.1 推荐基线

- 聚合成 tabular 后使用 LightGBM / CatBoost 回归
- 对不同股票组可使用 group-wise 参数

### 5.2 标签处理

- 对波动率类目标可做 log 变换
- 对极端价格跳动可做稳健裁剪

---

## 六、上线前检查点

1. auction 特征是否真实进入模型，而不是只用了 order book
2. 多窗口统计是否覆盖足够长短尺度
3. 不同股票流动性组表现是否一致
4. 极端行情日是否由极少数异常样本支配结果

---

## 七、常见陷阱

| 陷阱 | 后果 | 避免方法 |
|---|---|---|
| 只用单一窗口 | 对 regime 过拟合 | 多窗口并用 |
| 不分股票流动性 | 模型失真 | 分层验证 / 分组建模 |
| 忽略 auction 特征 | 错过主要 alpha | 显式加入 imbalance 与 match 信息 |
