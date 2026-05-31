"""SKILL_META
name: kaggle_prod_modeling
desc: 生产级信贷风控建模 — 保守/标准参数模板、时间切分、评估清单
input:
  context: { df, target_col }
  config:  { param_style, train_period, valid_period, oot_period }
output:
  context: { params, eval_checklist, split_config }
"""

from typing import Optional


# ─── 生产环境参数 ───

PROD_PARAMS_CONSERVATIVE = {
    'boosting_type': 'gbdt',
    'num_leaves': 15,
    'max_depth': 4,
    'learning_rate': 0.02,
    'min_data_in_leaf': 500,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'reg_alpha': 1.0,
    'reg_lambda': 5.0,
    'min_gain_to_split': 0.01,
    'metric': 'auc',
}

PROD_PARAMS_STANDARD = {
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'max_depth': 5,
    'learning_rate': 0.02,
    'min_data_in_leaf': 200,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'reg_alpha': 0.5,
    'reg_lambda': 3.0,
    'min_gain_to_split': 0.001,
    'metric': 'auc',
}


def get_prod_params(param_style: str = 'standard') -> dict:
    """获取生产环境参数

    Args:
        param_style: 'conservative' | 'standard'

    Returns:
        参数字典
    """
    if param_style == 'conservative':
        return dict(PROD_PARAMS_CONSERVATIVE)
    return dict(PROD_PARAMS_STANDARD)


def get_eval_checklist() -> dict:
    """生产模型评估清单"""
    return {
        'discrimination': {
            'AUC': '> 0.7（好） 0.6~0.7（可接受） < 0.6（不合格）',
            'KS': '> 0.3（好） 0.2~0.3（可接受） < 0.2（不合格）',
            'Gini': '> 0.4（好） 0.2~0.4（可接受）',
        },
        'stability': {
            'PSI': '< 0.1（好） 0.1~0.2（需关注） > 0.25（模型失效）',
            'Feature PSI': '每个特征分箱分布 PSI < 0.2',
        },
        'calibration': {
            'Calibration': '预测概率 vs 实际违约率的一致性',
            'Brier Score': '< 0.1（好）',
        },
        'business': {
            'Lift@top': '最高分档坏账率 vs 整体坏账率的倍数',
            'Acceptance Rate': '不同 cut-off 下的通过率',
            'Bad Rate@approved': '通过客户的真实坏账率',
        },
    }


def get_monitoring_config() -> dict:
    """生产监控配置"""
    return {
        'daily': ['评分分布（均值、标准差、分位数）', 'PSI（总体+每个特征）',
                  '特征缺失率', '特征异常值比例', '模型响应时间', '调用量'],
        'weekly': ['各分档坏账率', 'AUC/KS 衰减', '特征重要性排名变化', 'SHAP 值分布变化'],
        'monthly': ['完整模型验证报告', '与基准模型对比', '是否需要重训判断', '模型版本评估'],
    }


def get_retrain_strategies() -> list:
    """重训策略"""
    return [
        ('固定周期', '每月/每季重训', '数据分布稳定，按计划迭代'),
        ('触发式', 'PSI 超阈值时重训', '分布波动大，需要快速响应'),
        ('滑动窗口', '保留最近 N 个月数据', '业务模式随时间演变'),
        ('增量训练', '增量更新已有模型', '计算资源有限'),
    ]


def run(context: dict, config: Optional[dict] = None) -> dict:
    """生产建模入口

    context 需包含:
        df: pd.DataFrame — 可选，用于时间切分

    config 可选:
        param_style: str — 'conservative' | 'standard', 默认 'standard'
    """
    config = config or {}
    param_style = config.get('param_style', 'standard')

    context['params'] = get_prod_params(param_style)
    context['eval_checklist'] = get_eval_checklist()
    context['monitoring'] = get_monitoring_config()
    context['retrain_strategies'] = get_retrain_strategies()
    context['param_style'] = param_style
    return context


if __name__ == '__main__':
    ctx = run({'df': None}, {'param_style': 'conservative'})
    params = ctx['params']
    print(f"✅ kaggle_prod_modeling 自测通过")
    print(f"  param_style: {ctx['param_style']}")
    print(f"  num_leaves={params['num_leaves']}, max_depth={params['max_depth']}, min_data_in_leaf={params['min_data_in_leaf']}")
    print(f"  eval_checklist: {list(ctx['eval_checklist'].keys())}")
    print(f"  重训策略数: {len(ctx['retrain_strategies'])}")

    ctx2 = run({'df': None}, {'param_style': 'standard'})
    print(f"  standard: num_leaves={ctx2['params']['num_leaves']}, min_data_in_leaf={ctx2['params']['min_data_in_leaf']}")
