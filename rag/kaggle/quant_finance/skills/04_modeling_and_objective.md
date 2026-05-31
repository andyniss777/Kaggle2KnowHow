# 量化交易模型与目标函数方法论

## 一、先对齐竞赛指标，再选模型

### 1. utility / Sharpe / 组合收益类
- 代表：Jane Street 2020, JPX 2022, Hull Tactical 2025
- 建议：
  1. 先用 pointwise 模型预测收益或 score
  2. 再用阈值、排序、仓位映射把预测变成策略输出
  3. 直接围绕 utility / Sharpe 做后处理搜索

### 2. Pearson / rank correlation 类
- 代表：Ubiquant, G-Research
- 建议：
  1. 模型输出保持单调性最重要
  2. label 做截面去均值或标准化通常更稳
  3. 后处理优先用 rank / percentile 而不是绝对数值

### 3. 点预测误差类
- 代表：Optiver 2021, Optiver 2023, Jane Street 2024
- 建议：
  1. LightGBM / XGBoost / CatBoost 是稳定基线
  2. 用 sample_weight、stock_id 分层、分组模型提高稳健性
  3. 对波动率标签优先考虑 log-transform 或比例误差友好目标

## 二、模型选型建议

### 树模型
- 优点：对表格和匿名特征强，训练快，易做特征重要性分析
- 适用：Jane Street, Ubiquant, JPX, Optiver 聚合后 tabular

### 神经网络
- 优点：适合高维匿名特征、跨资产共享表示、多模态输入
- 适用：Jane Street 2020/2024, Two Sigma News, G-Research
- 风险：在非平稳金融数据上更容易学到时段特异噪声

### 混合模型
- 适用：多模态或多频率任务
- 典型结构：
  1. tabular GBDT 做稳定主干
  2. 文本/时序子模型输出额外 alpha
  3. 最终再做 stacking 或 rank blend

## 三、目标函数设计原则

1. 若指标是相关性，优先保持单调关系而不是校准绝对值。
2. 若指标是 Sharpe / utility，必须把波动和仓位后处理纳入训练后搜索。
3. 若存在 sample weight，训练目标和验证目标都要使用一致权重。
4. 若是 allocation 任务，模型输出需要经过边界裁剪与平滑，否则策略波动会被放大。

## 四、推荐默认基线

- Jane Street / Ubiquant / JPX：LightGBM 回归 + 时间切分 + rank 后处理
- Optiver 系列：多窗口聚合 + LightGBM / CatBoost 回归
- Two Sigma News：事件聚合特征 + 市场特征 + GBDT
- G-Research：资产内 lag 特征 + 多资产联动特征 + LightGBM
- Hull Tactical：回归市场暴露 + volatility target 后处理