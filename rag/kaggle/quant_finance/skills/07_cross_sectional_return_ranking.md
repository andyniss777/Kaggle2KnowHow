# 细分场景：横截面收益排序建模方法论

适用比赛：Ubiquant Market Prediction 2022, JPX Tokyo Stock Exchange Prediction 2022

## 一、问题定义

目标不是预测“某只股票涨多少”，而是在每个时间切片中把更可能跑赢的资产排到前面。

## 二、推荐做法

1. 标签侧：
- 对原始收益做时间切片内去均值、标准化、rank 化

2. 特征侧：
- 同期截面 z-score / rank
- 资产内 rolling 因子
- 板块/行业/规模中性化残差

3. 验证侧：
- 按日期或 `time_id` 切分
- 直接算切片内 Pearson / Spearman 或组合 Sharpe proxy

4. 输出侧：
- 预测值最终转为 rank
- 对极端 rank 做裁剪，避免组合过度集中

## 三、推荐 baseline

- LightGBM 回归
- 训练标签为去均值后的未来收益
- 推理后按日期内 rank 排序

## 四、最常见失误

- 用全局标准化替代截面标准化
- 用随机切分替代按日期切分
- 直接优化 RMSE，而不看截面相关或组合表现