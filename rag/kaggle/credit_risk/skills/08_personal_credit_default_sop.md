# 个人信贷违约模型构建方法论 (SOP)

> 来源：Kaggle 经典竞赛综合沉淀（Santander、Lending Club、Playground S4E10/S5E11、Home Credit 等）
> 适用场景：个人信贷/消费金融/信用卡的违约二分类预测

---

## 一、问题定义与目标

- **目标变量**: `default_flag` / `loan_status` / `bad_flag` (0=正常, 1=违约)
- **预测窗口**: 通常 12-24 个月（表现期），如 "贷后 12 个月内是否违约"
- **评估指标**: AUC (优先) / KS / Gini / LogLoss
- **样本结构**: 申请样本（拒绝推断）+ 存量样本 + 贷后表现

---

## 二、数据采集与预处理

### 2.1 数据源矩阵

| 数据源 | 典型字段 | 信息价值 | 获取难度 |
|---|---|---|---|
| 申请表 | 年龄、收入、学历、婚姻、住房、工作年限 | ★★★ | 低 |
| 征信报告 | 逾期次数、负债率、征信查询次数、信贷产品数 | ★★★★★ | 中 |
| 交易流水 | 月均消费、转账频率、收入波动 | ★★★★ | 高 |
| 设备信息 | 设备ID、IP、GPS、通讯录 | ★★ | 中 |
| 外部数据 | 多头借贷、黑名单、社保公积金 | ★★★★ | 高 |

### 2.2 缺失值处理

> 缺失值策略见 skills/kaggle/personal_credit.py 的 `get_missing_strategy()`

### 2.3 异常值处理

- 收入、贷款金额等右偏分布 → 对数变换 `log1p`
- 超出 3σ 或 99.5% 分位数 → 分位数截断（winsorize）
- 业务规则过滤（如年龄 < 18 或 > 100 视为异常）

---

## 三、特征工程体系

### 3.1 基础特征（必做）

| 特征类别 | 构造方法 | 案例 |
|---|---|---|
| 比率特征 | 两两相除 | `dti = debt / income`, `loan_to_income` |
| 差值特征 | 两两相减 | `age - emp_length`, `credit_limit - balance` |
| 分箱特征 | 等频分箱 / 等距分箱 | `age_bin = pd.qcut(age, q=10)` |
| 交叉特征 | 高 Cardinality 组合 | `grade + subgrade → new_category` |
| 统计聚合 | groupby 均值/标准差 | 按职业计算平均收入、按地区计算平均负债率 |

### 3.2 高级特征

> 目标编码实现见 skills/kaggle/eda.py 的 `target_encoding_cv()`

### 3.3 Kaggle 竞赛级特征技巧

| 技巧 | 做法 | 适用场景 |
|---|---|---|
| 数字位提取 | 从 ID 字段提取前缀/后缀数字 | 部分 ID 含排序信息 |
| 风险评分组合 | 多维度交叉生成风险评分 | 强特征组合 |
| 行为序列特征 | 对时序字段做 shift/diff/rolling | 含行为序列数据 |
| 外部数据聚合 | 征信多笔记录聚合为统计量 | 征信多表数据 |

---

## 四、验证策略

### 4.1 时间序列切分（推荐）

> 验证切分见 skills/kaggle/cv.py 的 `get_cv_split(method='timeseries')`

### 4.2 分层 K 折交叉验证（无时间标签时）

> 代码实现见 skills/kaggle/cv.py 的 `stratified_kfold_split()`

### 4.3 Kaggle 最佳实践

- **RepeatedStratifiedKFold**：5 折重复 3 次，15 个模型取平均，降低单次划分的方差
- **对抗验证**：训练一个分类器区分 train/test，检测特征偏移
- **Purged CV**：在时序 K 折中，在折间留出缓冲区间防止数据穿越

---

## 五、模型配置

### 5.1 LightGBM 推荐配置

> 代码实现见 skills/kaggle/personal_credit.py 的 `get_params()`

### 5.2 XGBoost 推荐配置

> 代码实现见 skills/kaggle/personal_credit.py 的 `get_params(model_type='xgb')`

### 5.3 调参顺序（按敏感度）

1. **num_leaves / max_depth** → 控制模型复杂度
2. **min_data_in_leaf / min_child_weight** → 控制叶节点最小样本
3. **subsample / colsample_bytree** → 行/列采样防过拟合
4. **reg_alpha / reg_lambda** → 正则化强度
5. **learning_rate + n_estimators** → 最终拟合（固定 lr=0.02 后用 early_stopping）

---

## 六、融合策略

| 方法 | 说明 | 信贷适用性 |
|---|---|---|
| 简单平均 / 加权平均 | 多模型概率取平均 | ★★★★★ 最推荐 |
| Stacking | 一级模型 + 二级 Meta Learner | ★★★ 注意过拟合 |
| Rank Average | 各模型分数排序后平均 | ★★★ 排序稳定性好 |
| 软投票 | 概率加权投票 | ★★★★ |
| 多 seed 融合 | 同模型不同 seed 取平均 | ★★★★ 降 gap |

> **信贷风控注意**: 融合不宜过复杂，简单平均往往在 OOT 上最稳健。

---

## 七、模型评估与监控

### 7.1 离线评估

> 评估标准参考 skills/kaggle/prod_modeling.py 的 `get_eval_checklist()`

### 7.2 分布监控（PSI）

> PSI 计算见 skills/common/psi.py 的 `run_psi_cross()`

### 7.3 业务验证

- **排序性检验**：按模型分数分档，违约率应单调递减
- **Bad Rate 校验**：各分数档的坏账率波动是否在预期范围内
- **敏感度分析**：关键特征的变化对分数的影响是否符合业务直觉

---

## 八、常见陷阱

| 陷阱 | 后果 | 避免方法 |
|---|---|---|
| 时间穿越 | OOT 表现虚高 | 严格按时间切分 |
| 未来信息泄露 | 特征包含未来信息 | 检查每个特征的生成时间 |
| 拒绝偏差 | 只有通过审批的样本有表现 | 拒绝推断（Heckman/模糊扩展） |
| 过度融合 | OOT 不稳定 | 限制融合模型数量 ≤ 5 |
| 不平衡过采样 | 破坏真实分布 | 用 scale_pos_weight / is_unbalance 而非 SMOTE |
