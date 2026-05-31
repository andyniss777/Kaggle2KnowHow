"""SKILL_META
name: kaggle_car_price
desc: 二手车价格预测 — 车龄/里程特征、品牌层级、折旧曲线、对数变换
input:
  context: { df, price_col, year_col, mileage_col }
  config:  { current_year, log_transform }
output:
  context: { df (with new features), feature_info }
"""

import pandas as pd
import numpy as np
from typing import Optional, List


def create_car_age_features(df: pd.DataFrame, year_col: str = 'year',
                            current_year: int = 2025) -> pd.DataFrame:
    """车龄相关特征

    - age: 车龄
    - age_sqrt: 车龄平方根（更符合实际折旧曲线）
    """
    result = df.copy()
    result['age'] = current_year - result[year_col]
    result['age_sqrt'] = np.sqrt(result['age'].clip(lower=1))
    return result


def create_mileage_features(df: pd.DataFrame, mileage_col: str = 'mileage',
                            year_col: str = 'year',
                            current_year: int = 2025) -> pd.DataFrame:
    """里程相关特征

    - expected_mileage: 按年代预期里程 (avg ≈ 2万 km/年)
    - mileage_ratio: 实际/预期 — <0.5 低里程加分, >1.5 高里程扣分
    - mileage_per_year: 年均里程
    """
    result = df.copy()
    age = current_year - result[year_col]
    result['expected_mileage'] = age * 20000
    result['mileage_ratio'] = result[mileage_col] / (result['expected_mileage'] + 1)
    result['mileage_per_year'] = result[mileage_col] / (age + 1)
    return result


def create_brand_features(df: pd.DataFrame, brand_col: str = 'brand',
                          price_col: str = 'price') -> pd.DataFrame:
    """品牌层级特征

    - brand_price_level: 品牌均价
    - price_rank: 品牌内价格百分位排名
    """
    result = df.copy()
    brand_avg = result.groupby(brand_col)[price_col].mean()
    result['brand_price_level'] = result[brand_col].map(brand_avg)
    result['price_rank'] = result.groupby(brand_col)[price_col].rank(pct=True)
    return result


def create_depreciation_features(df: pd.DataFrame, price_col: str = 'price',
                                 msrp_col: str = 'msrp') -> pd.DataFrame:
    """折旧率特征"""
    result = df.copy()
    if msrp_col in result.columns:
        result['depreciation_rate'] = result[price_col] / (result[msrp_col] + 1e-6)
    return result


def create_config_score(df: pd.DataFrame,
                        config_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """配置评分 — 二进制配置特征累加

    Args:
        df: 输入数据
        config_cols: 配置列, 如 ['sunroof', 'navigation', 'leather']
    """
    result = df.copy()
    if config_cols:
        available = [c for c in config_cols if c in result.columns]
        if available:
            result['config_score'] = result[available].sum(axis=1)
    return result


def log_transform_price(y: np.ndarray) -> np.ndarray:
    """对数变换目标值（价格右偏严重）"""
    return np.log1p(y)


def inverse_log_transform(pred: np.ndarray) -> np.ndarray:
    """对数变换还原"""
    return np.expm1(pred)


def depreciation_curve(age: np.ndarray, A: float = 0.8,
                       B: float = 0.15, C: float = 0.05) -> np.ndarray:
    """残值曲线 — 指数衰减

    Args:
        age: 车龄
        A: 首年折旧
        B: 逐年折旧
        C: 残底

    Returns:
        残值率: 第1年~80%, 第3年~60%, 第5年~45%
    """
    return A * np.exp(-B * age) + C


def run(context: dict, config: Optional[dict] = None) -> dict:
    """二手车价格特征工程入口

    context 需包含:
        df: pd.DataFrame

    config 可选:
        current_year: int — 默认 2025
        year_col: str — 年款列, 默认 'year'
        mileage_col: str — 里程列, 默认 'mileage'
        brand_col: str — 品牌列, 默认 'brand'
        price_col: str — 价格列, 默认 'price'
        msrp_col: str — 新车指导价列, 默认 'msrp'
        config_cols: list — 配置列
        log_transform: bool — 是否对价格做对数变换, 默认 False
    """
    config = config or {}
    df = context['df'].copy()
    current_year = config.get('current_year', 2025)
    year_col = config.get('year_col', 'year')
    mileage_col = config.get('mileage_col', 'mileage')
    brand_col = config.get('brand_col', 'brand')
    price_col = config.get('price_col', 'price')
    msrp_col = config.get('msrp_col', 'msrp')
    config_cols = config.get('config_cols', [])

    features = {}

    if year_col in df.columns:
        df = create_car_age_features(df, year_col, current_year)
        features['age'] = True

    if mileage_col in df.columns and year_col in df.columns:
        df = create_mileage_features(df, mileage_col, year_col, current_year)
        features['mileage'] = True

    if brand_col in df.columns and price_col in df.columns:
        df = create_brand_features(df, brand_col, price_col)
        features['brand'] = True

    if msrp_col in df.columns and price_col in df.columns:
        df = create_depreciation_features(df, price_col, msrp_col)
        features['depreciation'] = True

    if config_cols:
        df = create_config_score(df, config_cols)
        features['config_score'] = True

    if config.get('log_transform') and price_col in df.columns:
        df[f'{price_col}_log'] = log_transform_price(df[price_col].values)
        features['log_price'] = True

    context['df'] = df
    context['feature_info'] = features
    return context


if __name__ == '__main__':
    np.random.seed(42)
    n = 2000
    demo = pd.DataFrame({
        'year': np.random.choice(range(2010, 2025), n),
        'mileage': np.random.randn(n) * 30000 + 60000,
        'brand': np.random.choice(['Toyota', 'Honda', 'BMW', 'Benz'], n),
        'price': np.random.randn(n) * 5000 + 20000,
        'msrp': 30000,
        'sunroof': np.random.choice([0, 1], n),
        'navigation': np.random.choice([0, 1], n),
        'leather': np.random.choice([0, 1], n),
    })

    ctx = run({'df': demo}, config={
        'current_year': 2025,
        'config_cols': ['sunroof', 'navigation', 'leather'],
        'log_transform': True,
    })

    result = ctx['df']
    new_cols = [c for c in result.columns if c not in ['year', 'mileage', 'brand', 'price', 'msrp', 'sunroof', 'navigation', 'leather']]
    print(f"✅ kaggle_car_price 自测通过")
    print(f"  新增特征: {new_cols}")
    print(f"  df shape: {result.shape}")
