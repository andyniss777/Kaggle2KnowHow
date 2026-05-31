# 验证与回测

## 离线自动总结说明
当前环境缺少远端模型认证，本文档由本地结构化 JSON 自动汇总生成，适合先做知识沉淀与检索，不替代后续人工精修。

## 高频模式

### 任务类型
- allocation: 42
- regression: 25
- action: 17
- ranking: 12
- volatility: 2

### 数据频率
- mixed: 43
- minute: 36
- daily: 19

### 主流模型
- LightGBM: 71
- XGBoost: 38
- CatBoost: 21
- KerasNN: 19
- PyTorchNN: 15
- Ridge: 13
- LSTM: 4
- TabNet: 2

### 验证方式
- time_series_split: 59
- holdout: 39

### 集成方式
- ensemble: 49
- single_model: 49

## 代表性方案
- g-research-crypto-forecasting / 13th-place-final-sub
- g-research-crypto-forecasting / crypto-forecasting-using-lgbm
- g-research-crypto-forecasting / everything-you-can-do-with-a-time-series-stocks
- g-research-crypto-forecasting / exploring-time-series-plots-beginners-guide
- g-research-crypto-forecasting / inference-3rd-place-solution

## 实战准则
- 优先使用 time series split、purged split、embargo 等防泄漏验证。
- 指标必须与比赛评估完全对齐，不能只看通用回归误差。

## 速查表
| 维度 | 当前高频结论 |
| --- | --- |
| 任务 | allocation(42), regression(25), action(17) |
| 模型 | LightGBM(71), XGBoost(38), CatBoost(21) |
| 验证 | time_series_split(59), holdout(39) |
