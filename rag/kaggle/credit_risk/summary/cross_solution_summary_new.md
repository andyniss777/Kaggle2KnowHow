# 第二批竞赛方案总结（2026-05-17）

共分析 23 个 Notebook，覆盖 6 个新主题 + 1 个通用信贷风险补充。

---

## 一、Santander Customer Transaction Prediction

### 场景特点
Santander 客户交易预测，检测哪些交易是客户发起的 vs 那些是欺诈。匿名特征，纯数值。

### 提取 Notebook 数：1

【方案55】比赛:santander-customer-transaction | Notebook:santander-eda-and-prediction
  场景:（R Markdown 格式 Notebook，内容未完全结构化提取）
  数据类型:多表 | 样本量:大 | 不平衡:未知
  CV:未指定 | folds:0
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:0
  Tricks:0 | Pitfalls:0

---

## 二、Lending Club Risk Analysis and Metrics

### 场景特点
经典个人信贷数据集，特征维度丰富（利率、信用分、就业年限、贷款用途等），样本量 3 万~百万级。主要挑战是标签泄露（Current 样本未到期）和时间序列切分。

### 提取 Notebook 数：3

【方案56】比赛:lending-club-risk | Notebook:lending-club-risk-analysis-and-metrics
  场景:个人信贷违约二分类预测
  数据类型:单表 | 样本量:小（约3万条） | 不平衡:正负样本比例约4:1
  CV:StratifiedKFold | folds:5 | 切分:按目标变量分层
  LGB参数:{}
  XGB参数:{}
  集成:软投票/Stacking（PyCaret & AutoGluon） | AutoML自动尝试多种模型与集成策略
  特征策略数:7
  Tricks:3 | Pitfalls:3
    - [high] 使用AutoML（PyCaret & AutoGluon）快速筛选最优模型
    - [high] 缺失值处理与异常值删除（年龄>100、从业年限>50 删除）
    - [high] 特征编码策略：有序用标签编码，无序用独热编码
    - [medium] 数据泄露：填充缺失值时使用全局统计量
    - [medium] 忽略时间顺序
    - [medium] AutoML模型黑箱化导致可解释性差

【方案57】比赛:lending-club-risk | Notebook:lending-club-loan-defaulters-prediction
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:大 | 不平衡:约1:5至1:10
  CV:TimeSeriesSplit + StratifiedKFold | folds:5 | 切分:按issue_d月份切分
  LGB参数:{boosting_type: gbdt, num_leaves: 31, learning_rate: 0.05, feature_fraction: 0.8, bagging_fraction: 0.8, reg_alpha: 0.1, reg_lambda: 0.1}
  XGB参数:{max_depth: 6, learning_rate: 0.05, subsample: 0.8, colsample_bytree: 0.8, reg_lambda: 0.1, min_child_weight: 5, gamma: 0.1}
  集成:加权软投票（基于验证集AUC权重） | 不同模型互补提升泛化
  特征策略数:9
  Tricks:5 | Pitfalls:4
    - [high] 剔除标签泄漏样本：删除loan_status='Current'
    - [high] 目标编码（Target Encoding）高基数类别
    - [high] 交互特征：grade×term、dti×revol_util
    - [high] 缺失值处理（就业年限、循环利用率）
    - [high] 过采样/欠采样 + 类别权重
    - [medium] 泄露未来信息（贷后特征必须剔除如recoveries）
    - [medium] AUC虚高但实际正样本抓不住

【方案58】比赛:lending-club-risk | Notebook:credit-risk-prediction-training-and-eda
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:中 | 不平衡:未明确
  CV:推测为StratifiedKFold | folds:5
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:11
  Tricks:5 | Pitfalls:3
    - [high] missingno可视化缺失值分布
    - [high] 单变量分组统计
    - [high] 相关性热图
    - [high] 异常值处理
    - [high] AutoML（PyCaret & AutoGluon）
    - [medium] 贷款收入比与贷款金额共线
    - [medium] 年龄/就业年限极端值
    - [medium] 缺失值处理不当

---

## 三、Used Car Price Prediction

### 场景特点
回归问题，目标变量（价格）为右偏连续值。核心特征：年份、里程、品牌、车况。主要挑战是异常价格、缺失值填充、特征缩放。

### 提取 Notebook 数：3

【方案59】比赛:used-car-price | Notebook:car-price-prediction-linear-regression-rfe
  场景:二手车价格回归预测
  数据类型:单表 | 样本量:大 | 不平衡:无（回归）
  CV:未明确指定 | folds:0
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:8
  Tricks:3 | Pitfalls:3
    - [high] 利用odometer均值反向填充condition缺失
    - [high] 分位数截断目标变量和异常特征（price截断10%-90%）
    - [high] 前向填充处理有序类别特征
    - [medium] 前向填充可能引入顺序偏差
    - [medium] 未处理类别特征高基数问题（model有大量唯一值）
    - [medium] 未进行特征缩放（线性回归对尺度敏感）

【方案60】比赛:used-car-price | Notebook:car-price-prediction
  场景:二手车价格回归
  数据类型:单表 | 样本量:小（约200条） | 不平衡:无
  CV:简单留出验证 | folds:1
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:0
  Tricks:0 | Pitfalls:2
    - [medium] LabelEncoder可能引入顺序假象
    - [medium] 未进行特征选择或降维

【方案61】比赛:used-car-price | Notebook:data-cleaning-eda-used-cars-prediction-86
  场景:二手车价格回归
  数据类型:单表 | 样本量:大（约42万条） | 不平衡:不适用
  CV:未提及 | folds:0
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:6
  Tricks:2 | Pitfalls:3
    - [high] 利用里程数均值分段填充condition
    - [high] 基于价格分位数截断异常值（10%-90%）
    - [medium] 条件变量填充导致数据泄漏（全局均值）
    - [medium] 前向填充顺序偏差
    - [medium] 直接删除高缺失列可能丢失信息

---

## 四、Loan Approval Prediction (Playground S4E10)

### 场景特点
Kaggle Playground 系列，合成/半合成数据。重点在对抗验证（检测原始数据与竞赛数据分布差异）、多模型集成、自动调参。

### 提取 Notebook 数：5

【方案62】比赛:loan-approval-s4e10 | Notebook:loan-approval-prediction
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:中 | 不平衡:未知
  CV:StratifiedKFold | folds:10
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:0
  Tricks:2 | Pitfalls:2
    - [high] reduce_mem内存优化
    - [high] 融合原始数据集去除重复（数据增强）
    - [medium] 内存溢出风险
    - [medium] 重复数据影响

【方案63】比赛:loan-approval-s4e10 | Notebook:satyaprakashshukl-loan-approval-prediction
  场景:（内容未完全结构化提取）
  数据类型: | 样本量: | 不平衡:
  CV: | folds:0
  特征策略数:0
  Tricks:0 | Pitfalls:0

【方案64】比赛:loan-approval-s4e10 | Notebook:eda-and-lgb-cat-xgb
  场景:个人信贷违约二分类（贷款审批预测）
  数据类型:单表 | 样本量:中 | 不平衡:未知
  CV:Repeated Stratified K-Fold | folds:5 | 切分:分层抽样
  LGB参数:{}
  XGB参数:{}
  集成:加权平均（Nelder-Mead优化权重） | Averager类自动学习最优权重
  特征策略数:3
  Tricks:3 | Pitfalls:2
    - [high] Averager类自动权重优化
    - [high] 多编码器组合（Target Encoding、LeaveOneOut、WOE）
    - [high] EDA与可视化驱动特征选择
    - [medium] 过度依赖优化权重导致过拟合
    - [medium] 编码器使用不当引起数据泄露

【方案65】比赛:loan-approval-s4e10 | Notebook:loan-approval-eda-catboost-optuna
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:中 | 不平衡:大致均衡（约50%）
  CV:StratifiedKFold | folds:5
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:6
  Tricks:3 | Pitfalls:2
    - [high] 对抗验证（Adversarial Validation）检测分布偏移
    - [high] Optuna自动调参 + CatBoost
    - [high] 类别特征预处理：数值→字符串→category
    - [medium] 字符串转category丢失数值顺序信息
    - [medium] 缺失值用'None'填充后转为类别可能引入噪声

【方案66】比赛:loan-approval-s4e10 | Notebook:loan-approval-ensemble-nn-xgb-lgbm-cat
  场景:（内容未完全结构化提取）
  数据类型: | 样本量: | 不平衡:
  CV: | folds:0
  集成:VotingClassifier | 多个基础模型集成
  特征策略数:0
  Tricks:0 | Pitfalls:0

---

## 五、Predicting Loan Payback (Playground S5E11)

### 场景特点
Kaggle Playground Series，目标预测贷款是否偿还。重点技术：K折目标编码、多粒度分箱、双正则化+早停、频率编码。

### 提取 Notebook 数：3

【方案67】比赛:loan-payback-s5e11 | Notebook:s5e11-loan-payback-xgb-lgbm-ann
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:中 | 不平衡:轻微
  CV:StratifiedKFold + LGB原生cv | folds:10 | 切分:10折分层抽样
  LGB参数:{boosting_type: gbdt, num_leaves: 80, learning_rate: 0.03, subsample: 0.8, colsample_bytree: 0.8, feature_fraction: 0.85, bagging_fraction: 0.9, reg_alpha: 0.2, reg_lambda: 0.4, max_depth: 6}
  XGB参数:{}
  集成:无（仅LightGBM单模型）
  特征策略数:4
  Tricks:4 | Pitfalls:4
    - [high] K折目标编码 + 全局均值填充（防泄露）
    - [high] 多粒度分箱：5/10/15分位
    - [high] 频率编码 + 平均处理未见类别
    - [high] LightGBM cv早停确定最佳迭代数 + 额外100轮
    - [medium] 目标编码K折与模型CV种子一致可能双重泄露
    - [medium] 移除过多特征可能损失信息
    - [medium] qcut对常数列/少值列失败
    - [medium] 测试集填充均值可能不准确

【方案68】比赛:loan-payback-s5e11 | Notebook:pg-s5e11-xgb-cv-0-92818-pb-0-92923
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:中（约2万） | 不平衡:中等
  CV:StratifiedKFold | folds:5
  LGB参数:{}
  XGB参数:{booster: gbtree, objective: binary:logistic, eval_metric: auc}
  集成:
  特征策略数:6
  Tricks:3 | Pitfalls:3
    - [high] 多重特征交叉 + 目标编码（二元/三元交叉组合）
    - [high] 数字位分解 + 分箱
    - [high] 外部原始数据集用于目标编码（独立分布提供先验）
    - [medium] 特征维度爆炸（组合爆炸导致过拟合）
    - [medium] 目标编码依赖外部数据分布一致性
    - [medium] 分箱边界对测试集不适用

【方案69】比赛:loan-payback-s5e11 | Notebook:loan-payback
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:中（约10万行） | 不平衡:未明确
  CV:lgb.cv内置交叉验证 | folds:10
  LGB参数:{boosting_type: gbdt, num_leaves: 80, learning_rate: 0.03, subsample: 0.8, colsample_bytree: 0.8, feature_fraction: 0.85, bagging_fraction: 0.9, reg_alpha: 0.2, reg_lambda: 0.4, max_depth: 6}
  XGB参数:{}
  集成:
  特征策略数:4
  Tricks:4 | Pitfalls:3
    - [high] 目标编码 + K折防泄露
    - [high] 手动特征筛选（移除冗余/低效特征）
    - [high] 双正则化（L1+L2）+ 早停
    - [high] 数值特征分箱（5/10/15分位）
    - [medium] 测试集未见类别用全局均值填充有偏差
    - [medium] 分箱边界不一致导致测试集映射失效
    - [medium] 手动移除特征引入主观偏差

---

## 六、Loan Default Prediction (AI Big Data)

### 场景特点
违约预测竞赛，约20万样本。重点技术：CatBoost回归填充缺失值、缺失指示变量、多模型比较、Stacking集成、阈值优化。

### 提取 Notebook 数：5

【方案70】比赛:loan-default-ai-bigdata | Notebook:loan-default-prediction
  场景:个人信贷违约二分类（重点为缺失值填充）
  数据类型:单表 | 样本量:中（约20万行） | 不平衡:未知
  CV:简单随机切分 | folds:2
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:6
  Tricks:3 | Pitfalls:2
    - [high] CatBoost回归填充高缺失率数值特征（Credit Score, Annual Income）
    - [high] 缺失指示变量（isnan）
    - [high] 异常值替换（Current Loan Amount中的99999999换中位数）
    - [medium] 回归填充可能引入目标泄露
    - [medium] 填充后未验证分布一致性

【方案71】比赛:loan-default-ai-bigdata | Notebook:probability-of-default
  场景:个人信贷违约二分类（Probability of Default）
  数据类型:单表 | 样本量:中 | 不平衡:严重（违约约1.21%）
  CV:StratifiedKFold | folds:4 | 切分:先分40%测试集，后4折
  LGB参数:{}
  XGB参数:{}
  集成:StackingClassifier + 概率平均阈值优化 | 多模型平均降低方差，阈值搜索适应不平衡
  特征策略数:4
  Tricks:4 | Pitfalls:3
    - [high] 工作年限映射为有序数值
    - [high] 缺失值保守填充（数值填0，类别填'missing'）
    - [high] 多模型交叉验证比较（12种模型）
    - [high] 概率平均 + 阈值优化（搜索最优F1阈值）
    - [medium] 预处理参数泄露到验证集
    - [medium] 未对类别特征做频率/目标编码
    - [medium] Stacking基模型与元模型选择随机

【方案72】比赛:loan-default-ai-bigdata | Notebook:kapturov-geekbrains-loan-default-prediction-comp
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:小 | 不平衡:约1:4
  CV:未使用 | folds:1
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:7
  Tricks:5 | Pitfalls:5
    - [high] 相关性矩阵删除高相关特征（>0.7）
    - [high] 中位数填充缺失值
    - [high] 独热编码后删除训练集独有类别
    - [high] MinMaxScaler标准化
    - [high] 决策树限制最大深度（max_depth=5）
    - [medium] 未使用交叉验证或验证集
    - [medium] 直接删除高相关特征可能丢失信息
    - [medium] 所有特征统一中位数填充

【方案73】比赛:loan-default-ai-bigdata | Notebook:pushpumkrishna_loan-default-prediction_loan-default-prediction
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:中 | 不平衡:未明确
  CV:未在代码中体现 | folds:0
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:4
  Tricks:2 | Pitfalls:2
    - [high] 按目标变量分组填充缺失值（好客户vs坏客户不同策略）
    - [high] 处理训练集与测试集类别不一致
    - [medium] 仅填充好客户，坏客户缺失值未处理
    - [medium] 直接使用众数填充可能掩盖关联

【方案74】比赛:loan-default-ai-bigdata | Notebook:credit-default-solution
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:中 | 不平衡:未知
  CV:未体现 | folds:0
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:7
  Tricks:2 | Pitfalls:2
    - [high] CatBoost回归模型填充数值型缺失
    - [high] 缺失标志变量
    - [medium] 回归填充引入目标泄漏
    - [medium] 过度依赖简单填充（众数、0填充）

---

## 七、Credit Risk General（补充）

### 场景特点
经典German Credit + Amex风格信贷数据。重点：WOE/IV特征筛选、OptimalBinning分箱、下采样权重校准。

### 提取 Notebook 数：3

【方案75】比赛:credit-risk-general | Notebook:german-credit-analysis-a-risk-perspective
  场景:个人信贷违约二分类
  数据类型:时序多记录处理为单表 | 样本量:大 | 不平衡:负类下采样至5%
  CV:未指定 | folds:0
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:2
  Tricks:2 | Pitfalls:2
    - [high] WOE/IV特征筛选（OptimalBinning）
    - [high] 跨时间点聚合取最新记录
    - [medium] 仅取最新记录丢失时序趋势
    - [medium] IV筛选过度依赖单变量相关性

【方案76】比赛:credit-risk-general | Notebook:credit-risk-evaluation
  场景:个人信贷违约二分类
  数据类型:单表 | 样本量:小（1000条） | 不平衡:好700:坏300
  CV:未明确 | folds:0
  LGB参数:{}
  XGB参数:{}
  集成:未使用（仅单独比较各模型）
  特征策略数:1
  Tricks:2 | Pitfalls:3
    - [high] 年龄分箱（学生/青年/成人/老年）
    - [high] 多模型对比评估（RF, LR, DT, KNN, LDA, NB, SVM, XGB, LGBM）
    - [medium] 缺失值未处理
    - [medium] 样本量过小（1000条）
    - [medium] 类别不平衡未处理

【方案77】比赛:credit-risk-general | Notebook:amex-credit-score-model
  场景:个人信贷违约二分类（负类下采样5%）
  数据类型:时序处理为单表 | 样本量:大（百万级） | 不平衡:负类下采样至5%
  CV:未指定 | folds:0
  LGB参数:{}
  XGB参数:{}
  集成:
  特征策略数:2
  Tricks:3 | Pitfalls:3
    - [high] WOE/IV特征选择（OptimalBinning）
    - [high] 使用客户最新报表而非全量时序
    - [high] 负类下采样与权重调整（权重=20）
    - [medium] 忽略时序结构导致未来信息泄露
    - [medium] 下采样后不调整权重导致概率偏移
    - [medium] IV选择特征忽略交互作用

---

## 八、第二批整体经验总结

### 8.1 跨主题通用发现

1. **缺失值填充方法论升级**
   - 简单填充（均值/中位数）→ 回归填充（CatBoost预测缺失值）→ 按目标变量分组填充
   - 始终添加缺失指示变量

2. **目标编码成为标准配置**
   - 必须用 K 折交叉验证防止泄露
   - 测试集未见类别用全局均值/平滑处理
   - 外部独立数据做目标编码更稳健

3. **对抗验证用于数据质量诊断**
   - Loan Approval (S4E10) 使用对抗验证检测原始数据与竞赛数据分布差异
   - 决定是否合并外部数据的关键工具

4. **AutoML 工具在信贷场景的双刃剑**
   - PyCaret、AutoGluon 快速筛选模型
   - 但黑箱模型可解释性差，需保留可解释基线

### 8.2 与第一批的差异对比

| 维度 | 第一批（Amex/Home Credit/IEEE/Porto） | 第二批（6个新主题） |
|---|---|---|
| 数据类型 | 多表为主，需深度聚合 | 单表为主，特征工程更直接 |
| 特征工程重点 | 时序聚合（mean/std/min/max/last） | 目标编码+分箱+交叉组合 |
| 缺失值处理 | 前向填充+行业均值 | 回归填充+分组填充+指示变量 |
| CV策略 | StratifiedKFold 为主 | 开始使用对抗验证+外部数据编码 |
| 调参方法 | 手动+贝叶斯优化 | Optuna/CatBoost自动调参增多 |
| 常用模型 | LGB DART / XGB | LGB GBDT为主，CatBoost增加，ANN出现 |
| 集成方式 | 加权融合/Stacking | VotingClassifier/Averager自动权重优化 |

### 8.3 第二批独有技术亮点

1. **外部独立数据集做目标编码**（pg-s5e11）：使用比赛提供的额外原始数据计算目标均值，比 KFold 内部编码更稳健
2. **对抗验证**（loan-approval-s4e10）：量化训练/测试分布差异，指导数据合并决策
3. **多粒度分箱**（s5e11）：对数值做 5/10/15 三种分位箱，同时保留原始值
4. **CatBoost 回归填充**（loan-default-ai-bigdata）：将缺失值填充转化为监督学习任务
5. **Nelder-Mead 权重优化**（eda-and-lgb-cat-xgb）：Averager 类自动学习集成权重
6. **按目标变量分组填充**（pushpumkrishna）：好客户与坏客户采用不同缺失值策略
