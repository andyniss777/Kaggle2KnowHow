# 处理统计报告
生成时间：2026-05-17 13:29:38
总方案数：77（第一批 54 + 第二批 23）
总覆盖比赛数：12
---
## 各比赛处理情况
### amex-default-prediction
- Notebook数：12
- 来源：
  - amex-bruteforce-feature-engineering
  - amex-default-prediction-eda-lgbm-baseline
  - amex-eda-which-makes-sense
  - amex-features-the-best-of-both-worlds
  - amex-lgbm-dart-cv-0-7963
  - amex-lgbm-dart-cv-0-7977
  - amex-lightgbm-quickstart
  - amex-rank-ensemble
  - lag-features-are-all-you-need
  - rapids-cudf-feature-engineering-xgb
  - tuffline-amex-anotherfeaturelgbm
  - xgboost-starter-0-793

### home-credit-credit-risk-model-stability
- Notebook数：8
- 来源：
  - credit-risk-prediction-with-lightgbm-and-catboost
  - home-aftersubmissionsopen-3-11-2024-lb-567
  - home-credit-baseline
  - home-credit-crms-2024-eda-and-submission
  - home-credit-lgb-cat-ensemble
  - home-credit-lgb-more-robust
  - lgb-cat-ensemble-stacking
  - votingclassifier-home-credit

### home-credit-default-risk
- Notebook数：14
- 来源：
  - automated-feature-engineering-basics
  - automated-model-tuning
  - feature-selection-with-null-importances
  - fork-of-fork-lightgbm-with-simple-features-cee847
  - good-fun-with-ligthgbm
  - home-credit-complete-eda-feature-importance
  - home-credit-default-risk-extensive-eda
  - homecreditrisk-extensive-eda-baseline-0-772
  - intro-to-model-tuning-grid-and-random-search
  - introduction-to-feature-selection
  - introduction-to-manual-feature-engineering
  - lighgbm-with-selected-features
  - lightgbm-with-simple-features
  - start-here-a-gentle-introduction

### ieee-fraud-detection
- Notebook数：12
- 来源：
  - eda-and-models
  - extensive-eda-and-modeling-xgb-hyperopt
  - feature-engineering-lightgbm
  - fraud-complete-eda
  - gmean-of-low-correlation-lb-0-952x
  - ieee-fraud-detection-first-look-and-eda
  - ieee-fraud-xgboost-with-gpu-fit-in-40s
  - ieee-lgb-bayesian-opt
  - ieee-lgbm-with-groupkfold-cv
  - lgb-single-model-lb-0-9419
  - tackling-class-imbalance
  - xgb-fraud-with-magic-0-9600

### porto-seguro-safe-driver-prediction
- Notebook数：8
- 来源：
  - 2nd-place-lightgbm-solution
  - bayesian-optimization-of-xgboost-parameters
  - data-preparation-exploration
  - hyperparameter-grid-search-with-xgboost
  - interactive-porto-insights-a-plot-ly-tutorial
  - python-target-encoding-for-categorical-features
  - xgb-classifier-upsampling-lb-0-283
  - xgboost-cv-lb-284

## 方案维度统计
- CV方法分布：
  - StratifiedKFold: 10次
  - StratifiedKFold（分层K折交叉验证）: 3次
  - KFold: 2次
  - StratifiedKFold（分层K折）: 1次
  - 无（本Notebook仅后处理集成）: 1次
  - StratifiedKFold（分层5折交叉验证）: 1次
  - 未明确（推测为时序或随机划分）: 1次
  - 简单随机划分（Train/Validation）: 1次
  - KFold（随机划分）: 1次
  - StratifiedGroupKFold: 1次
  - 未明确使用（仅导入StratifiedGroupKFold）: 1次
  - StratifiedGroupKFold（声明但未在后续训练代码中体现，可能是框架预设）: 1次
  - 未知（Notebook仅进行EDA，未展示建模CV）: 1次
  - 时序交叉验证（TimeSeriesSplit based on WEEK_NUM）: 1次
  - 未见明确代码，推测使用时间序列切分或GroupKFold（因为WEEK_NUM列存在）: 1次
  - TimeSeriesSplit（时间序列交叉验证）: 1次
  - 未知（代码截断，未展示CV部分）: 1次
  - 未在Notebook中明确指定，常见实践为StratifiedKFold: 1次
  - K折交叉验证: 1次
  - 全数据训练（无交叉验证）: 1次
  - StratifiedKFold 分层5折: 1次
  - 未使用: 1次
  - ?: 1次
  - 未明确说明: 1次
  - 留出法（train_test_split）: 1次
  - 未明确指定（代码中导入train_test_split和KFold，但未在特征选择部分展示具体使用）: 1次
  - 未指定（Notebook仅进行特征工程，未涉及建模验证）: 1次
  - StratifiedKFold (分层K折交叉验证): 1次
  - 标准K折交叉验证（KFold）: 1次
  - 不详（笔记本未提及具体交叉验证方式）: 1次
  - 未明确指定（推测为时间序列划分或简单KFold）: 1次
  - 无（直接使用他人模型输出）: 1次
  - 时间序列交叉验证（建议，未实现）: 1次
  - None（全量训练）: 1次
  - GroupKFold: 1次
  - TimeSeriesSplit: 1次
  - 单次Hold-out验证: 1次
  - GroupKFold（由导入推断，但具体未在可见部分应用）: 1次
  - StratifiedShuffleSplit + 5折交叉验证（xgb.cv）: 1次
  - not specified in notebook: 1次
  - 未涉及: 1次
  - StratifiedKFold (5折交叉验证): 1次

- 集成方法分布：
  - : 39次
  - ?: 2次
  - 未使用集成，但提及可扩展为 ensemble: 1次
  - 简单平均（soft voting）: 1次
  - 加权平均和排名平均（rank-based ensemble）: 1次
  - 原本计划集成，但最终仅使用LightGBM单模型（因为lag特征使其性能超越集成）: 1次
  - 加权平均（概率与排名两种方式）后与主模型混合: 1次
  - 加权融合（Split 10折，调整最终融合权重）: 1次
  - VotingModel（预拟合模型投票平均）: 1次
  - 加权平均（或简单平均），权重由验证集AUC确定: 1次
  - Stacking（堆叠）: 1次
  - VotingClassifier（根据notebook标题推测，但未看到具体实现）: 1次
  - 混合集成：1)低平均相关性的6个模型几何平均(GMEAN1)；2)基于逆相关性加权的几何平均(GMEAN2)；3)按分数加权的top模型加权平均(top_mean)；最后将三者以0.3:0.2:0.5权重组合: 1次
  - 加权平均（1st place ensemble）: 1次
  - 每个种子内5折预测平均，再对16个种子的平均结果取平均: 1次

- 数据场景分布：
  - 多表: 9次
  - 单表: 9次
  - 时序: 2次
  - 多表（客户-时间序列）聚合为单表: 1次
  - 时序单表（原始为多时间点，本Notebook取每个客户最后一条记录变为单表）: 1次
  - 时序（多行记录单客户，聚合后变为单行）: 1次
  - 时序数据聚合为单表（每个客户一条记录）: 1次
  - 时序（每个客户多条记录）: 1次
  - 时序（每位客户多条账单记录）: 1次
  - 单表（预测结果表）: 1次
  - 时序（多行/客户）: 1次
  - 时序多行单表（每个客户多条交易记录）: 1次
  - 时序（每个客户多条记录，本Notebook仅取最后一个时间点）: 1次
  - 多表（主表+静态表+深度1/2子表）: 1次
  - 多表（base、static、credit_bureau等）: 1次
  - 多表（base、depth_0、depth_1、depth_2）: 1次
  - 多表（深度0/1/2的多张parquet表，通过case_id关联）: 1次
  - 多表（base + 多张静态/动态表）: 1次
  - 多表（application, bureau, previous等，经特征工程后合并为单表）: 1次
  - 多表（7张表）聚合为单表: 1次
  - 多表（原始比赛为多表，但本notebook使用了预处理后的子集）: 1次
  - 多表（application, bureau, bureau_balance, previous, cash, credit, installments）: 1次
  - 多表（application, bureau, previous_application, installment_payments, credit_card_balance等）: 1次
  - 多表（application、bureau、bureau_balance、previous_application、installments_payments、credit_card_balance）: 1次
  - 多表（7个数据源），本笔记本仅使用主表application_train/application_test: 1次
  - 多表（transaction和identity表）: 1次
  - 多表（交易表+身份表，通过TransactionID连接）: 1次
  - 多表（交易表与身份信息表通过TransactionID左合并）: 1次
  - 多表（transaction和identity，通过TransactionID连接）: 1次
  - 单表（仅使用其他模型输出概率）: 1次
  - 多表（交易表+身份表），时间序列（TransactionDT为时间增量）: 1次
  - 多表（交易表+身份表）合并: 1次
  - 多表（交易表与身份表通过TransactionID左连接合并）: 1次
  - 单表（经特征工程合并后的交易与身份信息）: 1次
  - 多表（交易表+身份表）合并为单表: 1次
  - 多表（交易表+身份表）: 1次
  - 多表（交易表与身份表左连接）: 1次


---
## 第二批新增（2026-05-17）

### santander-customer-transaction
- Notebook数：2
- 来源：
  - santander-eda-and-prediction
  - breaking-bank-santander-eda

### lending-club-risk
- Notebook数：3
- 来源：
  - lending-club-risk-analysis-and-metrics
  - lending-club-loan-defaulters-prediction
  - credit-risk-prediction-training-and-eda

### used-car-price
- Notebook数：3
- 来源：
  - car-price-prediction-linear-regression-rfe
  - car-price-prediction
  - data-cleaning-eda-used-cars-prediction-86

### loan-approval-s4e10
- Notebook数：5
- 来源：
  - loan-approval-prediction (ajaymanwani)
  - loan-approval-prediction (satyaprakashshukl)
  - eda-and-lgb-cat-xgb
  - loan-approval-eda-catboost-optuna
  - loan-approval-ensemble-nn-xgb-lgbm-cat

### loan-payback-s5e11
- Notebook数：3
- 来源：
  - s5e11-loan-payback-xgb-lgbm-ann
  - pg-s5e11-xgb-cv-0-92818-pb-0-92923
  - loan-payback

### loan-default-ai-bigdata
- Notebook数：5
- 来源：
  - loan-default-prediction (redpen12)
  - probability-of-default
  - kapturov-geekbrains-loan-default-prediction-comp
  - loan-default-prediction (pushpumkrishna)
  - credit-default-solution

### credit-risk-general
- Notebook数：3
- 来源：
  - german-credit-analysis-a-risk-perspective
  - credit-risk-evaluation
  - amex-credit-score-model

**第二批总计：24 个 Notebook**

---
## 新增加方法论文档

| 文件 | 内容 |
|---|---|
| skills/08_personal_credit_default_sop.md | 个人信贷违约模型构建 SOP（8 大模块） |
| skills/09_enterprise_default_data_sop.md | 企业违约数据构造 SOP（8 大模块） |
| skills/10_car_price_prediction.md | 汽车价格预测方法论（7 大模块） |
| skills/11_sample_scale_modeling.md | 不同数据量级建模策略（<1万 / 1万~100万 / >100万） |
| summary/cross_solution_summary_new.md | 第二批竞赛方案总结（6个新主题，23个Notebook） |
