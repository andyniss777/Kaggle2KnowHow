# 细分场景：微观结构与超短周期建模方法论

适用比赛：Jane Street 2020/2024, Optiver Realized Volatility 2021, Optiver Trading at the Close 2023

## 一、问题定义

这类任务的信号寿命极短，特征必须围绕订单簿、成交、撮合机制和最后窗口状态构造。

## 二、特征框架

1. 盘口静态：spread, mid, wap, microprice, imbalance
2. 盘口动态：diff, pct_change, slope, last-minus-mean
3. 成交行为：trade count, size imbalance, signed volume proxy
4. close auction：matched size, imbalance size, reference price gap
5. 多窗口：10s / 30s / 60s / 300s / full window

## 三、模型框架

- 聚合后 tabular GBDT 是高性价比基线
- 对不同股票或流动性组可做 group-wise 模型
- 对极值目标可做 log/clip 处理

## 四、验证框架

- 按时间后推验证
- 按股票、波动率分组检查稳定性
- 检查不同市场 regime 下性能是否翻转

## 五、关键提醒

- 这类任务最怕在窗口工程上偷懒
- 不同窗口统计往往比更复杂模型更有效
- 对 close auction 任务，auction book 特征通常是增量 alpha 的主要来源