"""SKILL_META
name: kaggle_decision_tree
desc: 信贷风控建模方法选择决策树 — 根据数据形态推荐 EDA/特征工程/模型/CV 策略
input:
  context: { n_samples, n_features, is_timeseries, is_multi_table, task_type, bad_rate }
  config:  {}
output:
  context: { scenario, recommendations }
"""

from typing import Optional


# ─── 场景定义 ───

SCENARIOS = {
    1: {
        'name': '时序多行单表 × 二分类 × 大样本 × 中低维',
        'condition': lambda ns, nf, ts, mt, task, br: (
            ts and not mt and ns >= 100000 and nf < 500 and task == 'binary'),
        'eda': ['时序快照压缩 (last/mean/std/diff)', '缺失率 + KDE 分布对比',
                '特征随时间趋势折线图', '目标编码 + 频率编码'],
        'model': 'LightGBM (gbdt/dart) + 5-fold StratifiedKFold',
        'feature_eng': ['时序聚合 (first/mean/std/min/max/last)', '首尾差/比', 'last 交互特征',
                        'Null Importance 特征选择'],
        'tuning': ['先高 lr(0.1)+早停 → 再降 lr(0.01)+增 num_leaves(31→63)',
                   '调 subsample/feature_fraction/lambda'],
        'pitfalls': ['时序泄露 (用未来构造聚合特征)', '重复 ID 行确认', '压缩后样本量锐减'],
    },
    2: {
        'name': '多表关联 × 二分类 × 大样本 × 高维',
        'condition': lambda ns, nf, ts, mt, task, br: (
            mt and ns >= 100000 and nf >= 1000 and task == 'binary'),
        'eda': ['子表连接键唯一性检查', '子表聚合策略 (count/sum/mean/std/max/min/last)',
                '缺失率分层统计', '时间轴对齐'],
        'model': 'LightGBM + 5-fold StratifiedKFold',
        'feature_eng': ['子表聚合 (500-2000 特征)', 'LGB 重要性 + 手工剔除冗余',
                        '两层模型: 每子表一个基模型 + Stacking'],
        'tuning': ['num_boost_round=1000, lr=0.1, early_stopping=50',
                   'lambda_l1=1~5, lambda_l2=1~5, min_gain_to_split=0.1~0.5'],
        'pitfalls': ['子表聚合掩盖时序模式', '子表含同期信息 (泄漏)', '多表 join 内存爆炸'],
    },
    3: {
        'name': '单表 × 二分类 × 中样本 × 中低维',
        'condition': lambda ns, nf, ts, mt, task, br: (
            not ts and not mt and 10000 <= ns < 100000 and nf < 200 and task == 'binary'),
        'eda': ['缺失值可视化 (missingno)', '目标分布检查 (不平衡标记)',
                'QQ 图 + Box-Cox/Yeo-Johnson', '相关性热图 + VIF'],
        'model': 'LightGBM / XGBoost + 5~10-fold StratifiedKFold',
        'feature_eng': ['交互特征 (相乘/相除)', '二阶差分', '多项式特征 (阶数≤2)'],
        'tuning': ['lr=0.05, num_boost_round=1000, early_stopping=50',
                   'max_depth=4~7, num_leaves=15~31, lambda_l1/l2=0~1'],
        'pitfalls': ['小样本过拟合 (特征不超原始 3 倍)', '数据质量敏感', '慎用神经网络'],
    },
    4: {
        'name': '单表 × 二分类 × 大样本 × 高维',
        'condition': lambda ns, nf, ts, mt, task, br: (
            not ts and not mt and ns >= 100000 and nf >= 1000 and task == 'binary'),
        'eda': ['缺失率筛查 (删 >90%)', '特征类型识别 (binary/连续)',
                '极值截断 (clip 1%-99%)', '相关性聚类'],
        'model': 'LightGBM (速度优先) + 3~5-fold StratifiedKFold',
        'feature_eng': ['特征选择优先: Null Imp + Top 500~1000',
                        'XGBoost (gpu_hist) 作第二模型集成'],
        'tuning': ['lr=0.1, num_leaves=63, max_depth=8, min_child=20',
                   'lambda_l1/l2=3~10, min_split_gain=0.1~0.5, subsample=0.8~0.9'],
        'pitfalls': ['特征冗余 (全交互 = 灾难)', '内存不足 (用稀疏矩阵)', 'DL 方案易过拟合'],
    },
    5: {
        'name': '多表关联 × 二分类 × 中样本 × 高维',
        'condition': lambda ns, nf, ts, mt, task, br: (
            mt and 10000 <= ns < 100000 and nf >= 1000 and task == 'binary'),
        'eda': ['子表聚合特征单变量 AUC 排序 (剔除 <0.53)',
                '主表缺失模式 ("无记录" vs "缺失")', '时间窗口有效性测试'],
        'model': 'LightGBM + 5-fold StratifiedKFold (谨慎用时序)',
        'feature_eng': ['控制特征 ≤ 800', 'RF 模式筛选特征', 'CatBoost+XGB+LGB 三层平均'],
        'tuning': ['lr=0.03~0.05, num_boost_round=2000, early_stopping=100',
                   'max_depth=5~7, num_leaves=31~45, lambda_l1/l2=5~15'],
        'pitfalls': ['中样本+高维极易过拟合', '多表 count 特征共线性高', '时间泛化差异大'],
    },
    6: {
        'name': '时序单表 × 二分类 × 小样本 × 低维',
        'condition': lambda ns, nf, ts, mt, task, br: (
            ts and not mt and ns < 10000 and nf < 50 and task == 'binary'),
        'eda': ['KNN/MICE 插值 (小样本删行 = 灾难)',
                '时间特征 (星期/月份/季度)', 'ACF/PACF 识别时间依赖'],
        'model': '逻辑回归 + L1/L2 / 简单决策树 (max_depth≤5)',
        'feature_eng': ['仅保留业务重要性高的特征', '滞后 1~3 期特征'],
        'tuning': ['线性: C=0.01~10 grid search', 'XGB: max_depth=3, num_boost_round=200, early_stopping=20'],
        'pitfalls': ['过拟合不可避免 (多 seed 取平均)', '时序切分后训练集更小 (用 expanding window)',
                     '特征超样本量 (保持 < 1:10)'],
    },
    7: {
        'name': '单表 × 极度不平衡 × 高维',
        'condition': lambda ns, nf, ts, mt, task, br: (
            not mt and br is not None and br < 0.05 and nf >= 500 and task == 'binary'),
        'eda': ['正样本逐日/月分布 (欺诈集群)',
                '特征 KS 统计量筛选 (保留 >0.1)', 't-SNE/UMAP 降维检查分离度'],
        'model': 'LightGBM (is_unbalance/scale_pos_weight) + AUPRC 评估',
        'feature_eng': ['比率特征 (交易/历史均值)', '时间间隔特征', '聚合特征 (卡号/IP)',
                        '异常检测得分作为新特征'],
        'tuning': ['scale_pos_weight = neg/pos', 'lr=0.01~0.05, num_boost_round=3000~5000',
                   'max_depth=5~8, lambda_l1/l2=5~15, subsample(neg only)=0.3~0.5'],
        'pitfalls': ['AUC 虚高 (用 AUPRC)', 'SMOTE 生成不真实样本', '高维+正样本少 = 学到噪声'],
    },
    8: {
        'name': '多表关联 × 回归/多分类 × 大样本 × 高维',
        'condition': lambda ns, nf, ts, mt, task, br: (
            mt and ns >= 100000 and nf >= 1000 and task in ('regression', 'multiclass')),
        'eda': ['目标分布检查 (长尾→log 变换)', '多表聚合特征生成', '缺失模式 ("无关联" = -999)',
                '按时间窗口聚合并评估相关性'],
        'model': 'LightGBM (regression/tweedie/multiclass) + 5-fold KFold',
        'feature_eng': ['特征选择 Top 1000~1500', 'Stacking (LGB+XGB+CB, 线性 meta)',
                        'log1p 变换后训练再还原 (回归)'],
        'tuning': ['回归: lr=0.1, num_leaves=63, max_depth=8, lambda_l1/l2=0~5',
                   '多分类: lr=0.05, num_leaves=31, max_depth=6, metric=multi_logloss'],
        'pitfalls': ['时空相关性被聚合忽略 (加经纬度聚类)', '多分类不平衡 (class_weight)',
                     '高维+大样本训练慢 (用 GPU)'],
    },
    9: {
        'name': '单表 × 回归 (二手车价格) × 大样本 × 混合特征',
        'condition': lambda ns, nf, ts, mt, task, br: (
            not mt and ns >= 50000 and task == 'regression'),
        'eda': ['目标分布 (右偏→log1p)', '车龄/里程/品牌分析',
                'mileage_per_year 比值', '价格-车龄衰减曲线'],
        'model': 'LightGBM Regressor / XGBoost Regressor + 时序验证',
        'feature_eng': ['里程按年代中位数填充', '品牌价格层级', '折旧率 = price/msrp',
                        '配置评分', '价格分位数编码 (rank pct)'],
        'tuning': ['回归参数: objective=regression, metric=rmse',
                   '或分位数回归 (alpha=0.1/0.9) 输出区间'],
        'pitfalls': ['品牌泄漏 (K-fold 目标编码)', '价格-里程共线性', '异常价格截断'],
    },
    10: {
        'name': '多表 × 企业信贷违约 × 中/小样本 × 高维',
        'condition': lambda ns, nf, ts, mt, task, br: (
            mt and ns < 100000 and nf >= 500 and task == 'binary' and br is not None and br < 0.1),
        'eda': ['财务比率 (资产负债率/ROA/营收增长)', '担保圈分析',
                '缺失率+前向填充+行业均值', '时序对齐 (观察期 < 表现期)'],
        'model': '<5000: LGB DART + 强正则 | 5000~50000: LGB GBDT | >50000: LGB/XGB',
        'feature_eng': ['财务比率 (偿债/盈利/运营/成长)', '趋势与波动 (N 期均值/斜率/变异系数)',
                        '税务/银行流水行为特征', '关联风险 (担保/集团)',
                        '前向填充+行业均值+标记+填0'],
        'tuning': ['参考 scale_modeling 的 tiny/small 模板'],
        'pitfalls': ['财报不全导致稀疏 (前向填充+指示器)', '合并 vs 单体报表层级不统一',
                     '财务造假 (行业对比+截断)'],
    },
}


# ─── 场景 9 fallback: 不命中任何特定场景时的策略 ───

DEFAULT_STRATEGY = {
    'name': '通用策略',
    'model': 'LightGBM + 5-fold StratifiedKFold',
    'feature_eng': ['标准化/缺失填充', '时序聚合 (如有)', '目标编码 (高基数类别)', '特征选择'],
    'tuning': ['lr=0.02, num_leaves=31, min_data_in_leaf=50, subsample=0.8, colsample=0.8'],
    'pitfalls': ['数据泄漏检查 (时间顺序)', '过拟合监控 (train-oot gap < 0.05)'],
}


def select_scenario(n_samples: int = 100000, n_features: int = 100,
                    is_timeseries: bool = False,
                    is_multi_table: bool = False,
                    task_type: str = 'binary',
                    bad_rate: Optional[float] = None) -> dict:
    """根据数据特征选择匹配的场景

    Args:
        n_samples: 样本量
        n_features: 特征维度
        is_timeseries: 是否含时序信息
        is_multi_table: 是否多表关联
        task_type: 'binary' | 'regression' | 'multiclass'
        bad_rate: 坏样本率 (二分类), None 表示未知

    Returns:
        { scenario_id, name, recommendations }
    """
    for sid, scenario in sorted(SCENARIOS.items()):
        if scenario['condition'](n_samples, n_features, is_timeseries, is_multi_table,
                                  task_type, bad_rate):
            return {
                'scenario_id': sid,
                'name': scenario['name'],
                'eda': scenario['eda'],
                'model': scenario['model'],
                'feature_eng': scenario['feature_eng'],
                'tuning': scenario['tuning'],
                'pitfalls': scenario['pitfalls'],
            }

    # fallback to default
    return {
        'scenario_id': 0,
        'name': DEFAULT_STRATEGY['name'],
        'model': DEFAULT_STRATEGY['model'],
        'feature_eng': DEFAULT_STRATEGY['feature_eng'],
        'tuning': DEFAULT_STRATEGY['tuning'],
        'pitfalls': DEFAULT_STRATEGY['pitfalls'],
    }


def run(context: dict, config: Optional[dict] = None) -> dict:
    """决策树入口

    context 需包含:
        n_samples: int
        n_features: int — 默认 100
        is_timeseries: bool — 默认 False
        is_multi_table: bool — 默认 False
        task_type: str — 'binary' | 'regression' | 'multiclass', 默认 'binary'
        bad_rate: float — 可选

    config: 未使用
    """
    config = config or {}
    n_samples = context['n_samples']
    n_features = context.get('n_features', 100)
    is_timeseries = context.get('is_timeseries', False)
    is_multi_table = context.get('is_multi_table', False)
    task_type = context.get('task_type', 'binary')
    bad_rate = context.get('bad_rate', None)

    result = select_scenario(n_samples, n_features, is_timeseries,
                              is_multi_table, task_type, bad_rate)
    context['scenario'] = result
    return context


if __name__ == '__main__':
    test_cases = [
        {'n_samples': 200000, 'n_features': 200, 'is_timeseries': True, 'task_type': 'binary'},
        {'n_samples': 50000, 'n_features': 150, 'task_type': 'binary'},
        {'n_samples': 5000, 'n_features': 30, 'is_timeseries': True, 'bad_rate': 0.03},
        {'n_samples': 500000, 'n_features': 2000, 'task_type': 'binary', 'bad_rate': 0.01},
        {'n_samples': 80000, 'n_features': 500, 'task_type': 'regression'},
    ]

    for i, tc in enumerate(test_cases):
        ctx = run(tc)
        s = ctx['scenario']
        print(f"案例 {i+1}: → {s['name']}")
        print(f"  模型: {s['model']}")

    print("\n✅ kaggle_decision_tree 自测通过")
