# 量化交易建模踩坑与反模式

## 1. 用随机 KFold 做时间序列验证
- 问题：未来信息泄漏，CV 虚高
- 受影响比赛：Jane Street、Ubiquant、JPX、G-Research、Hull Tactical

## 2. 只优化离线点预测误差，不优化组合指标
- 问题：RMSE 变好，Sharpe / utility 反而变差
- 受影响比赛：JPX、Hull Tactical、Jane Street 2020

## 3. 把全局标准化当成截面标准化
- 问题：横截面结构被污染，Pearson / rank 表现显著下降
- 受影响比赛：Ubiquant、JPX

## 4. 在新闻任务里只堆文本特征
- 问题：忽视事件窗口、资产映射和市场状态，信号不稳
- 受影响比赛：Two Sigma News

## 5. 微观结构任务里只做单窗口聚合
- 问题：抓到的是某个 regime 下的偶然噪声
- 受影响比赛：Optiver 2021, Optiver 2023

## 6. 忽略 sample weight
- 问题：训练目标与评测目标不一致
- 受影响比赛：Jane Street 2024 以及部分金融回归任务

## 7. 不把后处理纳入验证
- 问题：离线看的是 raw score，线上交付的是阈值后 action / rank / allocation，二者断裂

## 8. 不看 regime shift
- 问题：在单一市场状态上调出来的参数，在真实未来阶段直接失效
- 受影响比赛：全部，尤其 G-Research、Jane Street、Hull Tactical

## 9. 只看总分，不看按时间块分解
- 问题：容易把极少数好时段的超额表现误当成稳定 alpha

## 10. 用过度复杂模型掩盖标签和验证问题
- 问题：表面提升，实质上只是更强地记忆历史噪声

## 反模式总表

| 反模式 | 直接后果 | 正确替代 |
|---|---|---|
| 随机切分时序数据 | 线下虚高 | purged time split |
| 只调模型不调后处理 | 线上不稳 | 模型+执行联合验证 |
| 只做全局标准化 | 截面信息损坏 | 每期截面标准化 |
| 只追更复杂网络 | 训练不稳 | 先把标签、切分、后处理做对 |
| 不看 regime | 实盘崩溃 | 按时间块做稳定性分析 |