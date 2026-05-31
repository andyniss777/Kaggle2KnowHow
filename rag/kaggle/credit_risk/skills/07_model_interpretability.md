# 模型可解释性：SHAP 值与特征可视化（信贷风控场景）

> 面向 Kaggle 信贷风控竞赛最佳实践，聚焦 LightGBM / XGBoost 树模型的可解释性分析。

---

## 1. SHAP 基础用法

### 1.1 安装与导入 shap

```bash
pip install shap
```

### 1.2 用 LightGBM / XGBoost 模型计算 SHAP 值

> 代码实现见 skills/kaggle/shap.py 的 `run()` — 自动 TreeExplainer + 二分类处理

### 1.3 TreeExplainer vs KernelExplainer 的选择

| 解释器 | 适用模型 | 特点 | 信贷风控推荐 |
|--------|----------|------|--------------|
| **TreeExplainer** | 树模型（LightGBM, XGBoost, RandomForest, CatBoost） | 基于树结构快速精确计算，支持特征交互、依赖关系 | **首选**，速度快且理论上精确 |
| **KernelExplainer** | 任意模型（神经网络、线性模型等） | 基于核的近似方法，计算慢，不稳定 | 仅在非树模型时使用，且需大量采样 |
| **DeepExplainer** | 深度学习模型 | 基于深度学习梯度近似 | 不适用于树模型 |

> ⚠️ **注意事项**：  
> 在信贷风控中几乎总是使用 **TreeExplainer**。如果模型是 LightGBM 或 XGBoost，请勿误用 KernelExplainer，否则计算极慢且不准确。

---

## 2. 全局特征重要性可视化

### 2.1 SHAP Summary Plot（蜂群图）

- **展示内容**：特征按重要性排序（y轴），每个点代表一个样本的特征 SHAP 值（x轴），颜色表示特征值高低（红高蓝低）。
- **用途**：快速识别最重要的特征及其影响方向。

> 代码实现见 skills/kaggle/shap.py 的 `shap_summary()`

#### 信贷风控解读示例
- 若特征 `loan_amnt` 的 SHAP 值随特征值增加而升高（红点集中在右侧），说明贷款金额越大，违约概率越高。
- 若特征 `payment_history` 的 SHAP 值随特征值增加而降低（蓝点集中在右侧），说明良好还款历史降低风险。

### 2.2 SHAP Bar Plot（平均绝对 SHAP 值）

- **展示内容**：每个特征的平均绝对 SHAP 值，即特征对模型输出的平均影响力大小。
- **用途**：严格的特征重要性排序。

> 代码实现见 skills/kaggle/shap.py 的 `shap_importance()`

#### ⚠️ 信贷风控注意事项
- Bar plot 忽略了方向性，Summary plot 更加全面。
- 对于拒绝原因分析，通常要结合方向信息（即正负 SHAP 值）。

### 2.3 代码实现：同时输出两种图

> 代码实现见 skills/kaggle/shap.py 的 `run()` — 自动输出重要性 DataFrame

---

## 3. 特征依赖与交互

### 3.1 SHAP Dependence Plot（单特征依赖图）

- **展示内容**：某个特征的值（x轴）与该特征的 SHAP 值（y轴）的关系。每个点代表一个样本。
- **用途**：观察特征的单调性、非线性关系（如 U 型、阈值效应）。

> 使用 shap.dependence_plot() 分析单特征依赖关系

### 3.2 二阶交互：在依赖图中用第二特征着色

- **方法**：设置 `interaction_index` 为另一个特征，自动发现最强的交互效应。
- **用途**：检测特征间的协同作用（如：高贷款金额 + 低收入 → 违约风险更高）。

> 使用 shap.dependence_plot() 分析特征交互效应

#### 信贷风控场景具体解释
- 如果图中呈现明显的颜色分层，说明两个特征存在交互效应。
- 例如：`loan_amnt` 对 SHAP 值的影响在高 `income` 组（浅色）和低 `income` 组（深色）中斜率不同，可发现“高负债收入比”组合风险更高。

#### ⚠️ 注意事项
- 交互效应的业务解释必须谨慎。信贷审批中常见的交互：**贷款金额 × 收入**、**年龄 × 信用历史长度**、**负债率 × 贷款用途**。
- 多项式或离散特征同样适用，但需注意特征编码方式。

---

## 4. 个体预测解释（风控场景关键）

### 4.1 SHAP Force Plot / Waterfall Plot

- **用途**：展示单个客户的违约预测是如何拆解的——每个特征推高或拉低了违约概率。
- **场景**：
  - **拒绝原因分析**：为何 A 客户被拒绝？哪些特征贡献最大？
  - **审批解释**：向客户或监管方解释“为什么此申请被批准/拒绝”。
  - **模型调试**：检查模型是否在某个特征上出现不合理的高贡献。

> 使用 `shap.plots.waterfall()` 或 `shap.force_plot()` 进行个体预测解释

### 4.2 信贷审批解释示例

假设模型输出违约概率（`shap.expected_value` 的基值为 0.12），一个客户的 `loan_amnt=50000` 将其 SHAP 值拉高 +0.18，`income=20000` 将其拉高 +0.05，而 `payment_history=good` 将其拉低 -0.03。最终预测概率 ≈ 0.12 + 0.18 + 0.05 - 0.03 = 0.32。

- **拒绝理由可提炼为**：“贷款金额过高（50,000元）且收入较低（20,000元），导致还款能力不足。”
- **注意**：需将 SHAP 值映射回业务语言，避免直接输出模型数学值。

---

## 5. 批量解释与监控

### 5.1 SHAP 值矩阵保存与聚合

> 代码实现见 skills/kaggle/shap.py 的 `shap_importance()`

### 5.2 按时间窗口统计 SHAP 均值变化（特征稳定性监控）

> 按时间窗口聚合 SHAP 实现特征稳定性监控

### 5.3 信贷风控模型上线后的可解释性监控

| 监控项 | 方法 | 预警阈值 | 行动 |
|--------|------|----------|------|
| 特征重要性漂移 | 计算每期 top-10 特征与训练期的一致性 | 排序变化率>30% | 重新训练或特征诊断 |
| 个体解释异常 | 某个特征 SHAP 值出现极端值（如贷款金额贡献>0.5） | 超过历史 99% 分位数 | 人工审核该样本 |
| 模型决策偏移 | 窗口内预测概率分布与训练期对比 | KS 检验 p<0.05 | 触发重训练流程 |
| 拒绝原因分布 | 统计被拒绝样本中 top-3 贡献特征组合 | 组合频率大幅变化 | 调整风控策略或规则 |

---

## 6. 信贷风控可解释性注意事项 ⚠️

### 6.1 SHAP 依赖假设 vs 实际业务逻辑的差异

- **SHAP 的线性可加假设**：SHAP 将预测分解为特征的独立贡献，但业务中特征间存在非线性交互。TreeExplainer 可以捕捉交互，但 SHAP 值本身仍然假设要素贡献可加，不能反映“超过某个阈值产生突变”的非连续性。
- **信贷建议**：对于关键阈值（如 FICO 分数 660 分界线）应结合分箱分析或决策树可视化来验证。

### 6.2 高度相关特征时的 SHAP 值解释风险

- **问题**：当两个特征高度相关（例如 `income` 和 `loan_amnt` 的比值）、且模型自动选择其中一个分裂时，SHAP 值会随机分配给其中一个特征，导致重要性 波动。
- **解决方法**：
  - 在建模时手动创造组合特征（如 `debt_to_income_ratio`），减少冗余。
  - 观察 SHAP 交互图，判断是否存在特征替代关系。
  - 使用 `shap.utils.hclust` 对特征聚类后展示。

> 使用 `shap.utils.hclust` 特征聚类避免冗余影响解释

### 6.3 SHAP 用于模型审计和合规的实践

- **Basel / IFRS 9 合规**：监管要求模型决策有可解释的证据链。SHAP 可作为辅助工具，但需注意：
  - 仅解释模型预测，不代表因果关系。
  - 对连续特征（如年龄）的 SHAP 值需分段解释，避免歧视性主张。
  - 输出结果需存储审计日志：包含样本ID、每个特征的 SHAP 值、基础值、最终预测。

- **公平性检测**：使用 SHAP 监测受保护特征（如性别、种族）的贡献是否异常。如果 SHAP 值为 0 或接近 0，表明模型未使用该特征；若非零但合规允许（如职业相关），需记录理由。

---

## 7. SHAP 使用速查表

| 任务 | 代码 | 输出 |
|------|------|------|
| 计算 SHAP 值（Tree模型） | `explainer = shap.TreeExplainer(model); shap_values = explainer.shap_values(X)` | 数组 (n_samples, n_features) |
| 全局特征重要性（蜂群图） | `shap.summary_plot(shap_values, X, plot_type="dot")` | 散点图 |
| 全局平均重要性（条形图） | `shap.plots.bar(shap_values)` | 水平条形图 |
| 单个特征依赖图 | `shap.dependence_plot("feature_name", shap_values, X)` | 散点图 |
| 特征依赖+交互 | `shap.dependence_plot("feat1", shap_values, X, interaction_index="feat2")` | 着色散点图 |
| 单样本瀑布图 | `shap.plots.waterfall(shap.Explanation(values=s, base_values=exp, data=d, feature_names=f))` | 瀑布图 |
| 单样本力推图 | `shap.force_plot(explainer.expected_value, shap_values[i], X.iloc[i])` | 力推图 |
| 保存 SHAP 值 | `pd.DataFrame(shap_values, columns=features).to_csv("shap.csv")` | CSV |
| 特征聚类聚合条形图 | `shap.plots.bar(shap_values, clustering=shap.utils.hclust(X, y))` | 带聚类的条形图 |
| 交互强度矩阵 | `shap_interaction = explainer.shap_interaction_values(X)` | 三维数组 (n, f, f) |
| 交互强度热图 | `shap.plots.heatmap(shap_interaction[:100])` | 热力图 |
| 输出预测概率拆解 | 使用 `explanation = shap.Explanation(values=..., base_values=..., data=...)` | Explanation 对象 |

---

> **最佳实践提示**：  
> 在信贷风控竞赛或实际项目中，建议先绘制蜂群图 + 瀑布图组合，快速定位模型行为。  
> 对拒绝决策进行逐条解释时，优先使用 Waterfall Plot，因其更直观且适合打印报送。  
> 监控上线模型时，每周计算 SHAP 值矩阵并评估特征稳定性，是降低模型衰减风险的有效手段。
>
> 全部代码实现见 skills/kaggle/shap.py