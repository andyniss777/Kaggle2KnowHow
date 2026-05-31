# 量化交易 Kaggle 比赛处理统计

生成时间：2026-05-31

## 比赛覆盖

- 总比赛数：9
- 主办方类型：做市商/量化基金/交易所/资管机构
- 核心任务形态：分类 1、回归 4、排序 2、仓位分配 1、新闻多模态 1
- 线上评测方式：9/9 均包含 forecasting 或 code competition 约束

## 按问题类型分布

### 逐样本交易决策
- Jane Street Market Prediction 2020

### 加权回归 / responder 预测
- Jane Street Real-Time Market Data Forecasting 2024

### 新闻事件驱动
- Two Sigma: Using News to Predict Stock Movements 2018

### 横截面收益排序
- Ubiquant Market Prediction 2022
- JPX Tokyo Stock Exchange Prediction 2022

### 微观结构与收盘撮合
- Optiver Realized Volatility Prediction 2021
- Optiver Trading at the Close 2023

### 多资产联动 / 市场仓位
- G-Research Crypto Forecasting 2021
- Hull Tactical - Market Prediction 2025

## 按评估指标分布

- 风险调整后收益 / utility / Sharpe 族：4
- 相关系数：2
- 点预测误差：2
- 加权 R2：1

## 数据形态分布

- 匿名 tabular / 因子面板：4
- 高频订单簿 / 成交明细：2
- 多表市场面板：1
- 市场+新闻多模态：1
- 日频配置序列：1

## 领域方法论重点

- 时序 API 驱动的离线-线上一致性
- 横截面标准化与 rank 学习
- 微观结构窗口聚合
- 样本权重与风险约束目标
- 非平稳市场中的稳健验证与后处理