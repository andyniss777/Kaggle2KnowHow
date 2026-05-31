# 细分场景：多资产联动与仓位配置方法论

适用比赛：G-Research Crypto Forecasting 2021, Hull Tactical - Market Prediction 2025

## 一、问题定义

这类任务不只是预测单一资产未来收益，还要求处理跨资产联动或直接输出仓位配置。

## 二、多资产联动

### 对 G-Research 的建议
1. 每个资产分别构造 lag/rolling 特征
2. 再加入跨资产 rolling corr、lead-lag、主流资产带动项
3. 以市场整体 regime 作为门控变量

## 三、仓位配置

### 对 Hull Tactical 的建议
1. 先预测市场预期 excess return 或 risk-adjusted score
2. 再映射到 0 到 2 的 allocation
3. 增加波动率目标约束、仓位平滑、最大变动限制

## 四、验证原则

- 看分数时必须同时看波动、回撤、换手
- allocation 模型不能只看方向对错，还要看仓位是否过于激进
- 不同市场 regime 下要分别评估：趋势市、震荡市、风险偏好切换期

## 五、推荐 baseline

- G-Research：多资产 tabular GBDT + rank / corr 后处理
- Hull Tactical：回归模型 + volatility targeting + clipping + smoothing