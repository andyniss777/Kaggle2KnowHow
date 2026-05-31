# 不同数据量级建模方法论

> 适用场景：信贷风控 / 通用表格数据的建模策略选择
> 覆盖范围：< 1 万 → 1 万~100 万 → > 100 万

---

## 一、样本量 < 1 万（小样本）

### 1.1 核心挑战

| 挑战 | 表现 | 严重程度 |
|---|---|---|
| 过拟合 | 训练 AUC 极高 (0.99+)，OOT AUC 低 | ★★★★★ |
| 高方差 | 不同折之间 AUC 差异 > 0.1 | ★★★★ |
| 标签稀疏 | 违约样本可能只有几十个 | ★★★★★ |
| 参数敏感 | 同参数不同 seed 结果差异大 | ★★★★ |
| 无法复杂验证 | 5 折后每折只有几千个样本 | ★★★ |

### 1.2 建模策略

```
策略一：极端简单模型（推荐）

层级              模型                   适用条件
────────────────────────────────────────────────────
Level 1    逻辑回归 + WOE 编码         任何小样本（最稳健）
Level 2    决策树 (max_depth=3)        需要可解释性
Level 3    LGB DART (超强正则)         有经验调参者
Level 4    XGB (max_depth=2)           需要自动交互
────────────────────────────────────────────────────
```

### 1.3 LGB DART 小样本模板

> 代码实现见 skills/kaggle/scale_modeling.py 的 `get_strategy(n_samples=5000)`

**关键参数直觉**:
- `num_leaves=4`: 极端受限 → 模型只能学到最粗粒度的模式
- `dart`: 每棵树只使用一部分叶子，类似 Dropout 防过拟合
- `colsample_bytree=0.6`: 每次只用 60% 特征，减少过拟合
- `early_stopping(30)`: 30 轮无改善即停止（而非 100）

### 1.4 XGB 小样本模板

> 小样本 XGB 参数见 skills/kaggle/scale_modeling.py 的 `get_strategy()`

### 1.5 验证策略

> 小样本 CV 策略见 skills/kaggle/scale_modeling.py — `cv_folds=3`

### 1.6 特征工程限制

```
小样本不能做的：
❌ 复杂的交叉特征（交互组合 >> 样本量）
❌ 高基数的目标编码（过拟合风险极大）
❌ 自动特征选择（高方差）

小样本应该做的：
✅ 业务先验强特征（已知有区分度的变量 3-5 个）
✅ Single Value Decomposition 降维
✅ 简单比率/差值特征
✅ 缺失值指示器
```

### 1.7 实战清单

```markdown
□ 模型是否足够简单？（优先逻辑回归）
□ 是否使用 DART？（减轻过拟合）
□ num_leaves 是否 ≤ 8？（强制简化）
□ 是否做了列采样？（colsample_bytree ≤ 0.6）
□ 验证方式是否稳定？（3-fold CV or Bootstrap）
□ 不同 seed 结果是否一致？（跑 5 个 seed 看方差）
□ 特征数量是否 > 样本量？（减少特征或加正则）
□ OOT gap 是否 < 0.05？（否则继续简化）
```

---

## 二、样本量 1 万~100 万（中大规模）

### 2.1 策略选择

这是最"正常"的范围，大多数 Kaggle 比赛落在此区间。

| 子区间 | 策略 | 代表场景 |
|---|---|---|
| 1 万~5 万 | 参考小样本方案但放宽正则 | 企业信贷、细分客群 |
| 5 万~20 万 | 标准 LGB/XGB + 适度调参 | 个人信贷、保险定价 |
| 20 万~100 万 | 可增加复杂度 + 特征工程 | 信用卡、消费金融 |

### 2.2 LGB 标准模板（5 万~20 万）

> 代码实现见 skills/kaggle/scale_modeling.py 的 `get_strategy(n_samples=50000)`

### 2.3 LGB 进阶模板（20 万~100 万）

> 代码实现见 skills/kaggle/scale_modeling.py 的 `get_strategy(n_samples=500000)`

### 2.4 验证策略

> CV 配置见 skills/kaggle/scale_modeling.py 的 `get_strategy()` — `cv_folds` 字段

### 2.5 特征工程

可做全量特征工程，但需注意：

> 特征工程建议见 skills/kaggle/scale_modeling.py 的 `get_strategy()` — `feature_eng_do` 字段

---

## 三、样本量 > 100 万（大规模）

### 3.1 核心挑战

| 挑战 | 表现 | 解决方案 |
|---|---|---|
| 训练时间 | 单模型训练 > 1 小时 | 数据采样 + 分布式训练 |
| 内存 | 特征矩阵 > 32GB | 稀疏存储 + 下采样 |
| 调参成本 | 单次调参需数小时 | Bayesian Optimization |
| 标签不平衡 | 百万样本中违约仍少 | scale_pos_weight |

### 3.2 采样策略

> 采样策略见 skills/kaggle/scale_modeling.py 的 `get_sampling_strategy()`

### 3.3 训练配置

> 代码实现见 skills/kaggle/scale_modeling.py 的 `get_strategy(n_samples=2_000_000)`

> XGBoost 大规模配置

### 3.4 验证策略

> 大规模验证见 skills/kaggle/scale_modeling.py — `cv_folds=1~3`

### 3.5 特征工程管理

```
# 大规模特征工程管理原则

1. 特征先粗后细
   - 第一轮只用基础特征跑 baseline
   - 逐步添加高级特征，监控边际收益

2. 自动化特征筛选
   - 删除零 importance 特征
   - 删除高相关特征对 (corr > 0.95)
   - IV 值筛选

3. 线上推理效率
   - 控制特征总数 < 500
   - 避免需要 JOIN 多表的衍生特征
   - 预计算特征值（特征存储而非实时计算）
```

---

## 四、不同量级参数速查表

| 参数 | < 1 万 | 1 万~10 万 | 10 万~100 万 | > 100 万 |
|---|---|---|---|---|
| **boosting_type** | dart | gbdt | gbdt | gbdt/goss |
| **num_leaves** | 4~8 | 15~31 | 31~63 | 63~255 |
| **max_depth** | 3 | 4~6 | 6~8 | 8~12 |
| **min_data_in_leaf** | 50~100 | 30~50 | 20~50 | 100~200 |
| **learning_rate** | 0.02 | 0.02 | 0.02 | 0.02 |
| **subsample** | 0.8 | 0.8 | 0.8 | 0.6 |
| **colsample_bytree** | 0.6 | 0.8 | 0.8 | 0.6 |
| **reg_alpha** | 1.0 | 0.1 | 0.05 | 0.01 |
| **reg_lambda** | 3.0 | 0.1 | 0.05 | 0.01 |
| **early_stopping** | 30 | 50 | 100 | 50 |
| **n_estimators** | 500 | 1000 | 2000 | 2000+ |
| **CV folds** | 3 | 5 | 5 | 1~3 |

---

## 五、决策树：样本量 -> 策略选择

```mermaid
graph TD
    A[样本量 N] --> B{N < 1万?}
    B -->|是| C[小样本策略]
    C --> C1[逻辑回归 / DART]
    C --> C2[num_leaves ≤ 8]
    C --> C3[3-fold CV]
    C --> C4[强正则]
    
    B -->|否| D{N < 100万?}
    D -->|是| E[中大规模策略]
    E --> E1[LGB GBDT / XGB]
    E --> E2[num_leaves=31~63]
    E --> E3[5-fold CV]
    E --> E4[全量特征工程]
    
    D -->|否| F[大规模策略]
    F --> F1[采样 / GOSS]
    F --> F2[简化验证]
    F --> F3[num_leaves=63~255]
    F --> F4[分布式训练]
```
