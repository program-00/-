import pandas as pd
import numpy as np
import logging
from statsmodels.tsa.stattools import adfuller, acf, pacf
from typing import Tuple, Dict, Any

logger = logging.getLogger(__name__)

class StatisticsAnalyzer:
    def __init__(self):
        pass
    
    def adf_test(self, series: pd.Series) -> Dict[str, Any]:
        logger.info("执行ADF平稳性检验")
        result = adfuller(series.dropna())
        
        output = {
            'test_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'is_stationary': result[1] < 0.05
        }
        
        logger.info(f"ADF检验结果: Test Statistic={output['test_statistic']:.4f}, p-value={output['p_value']:.4f}, 是否平稳={output['is_stationary']}")
        return output
    
    def calculate_acf(self, series: pd.Series, nlags: int = 40) -> np.ndarray:
        logger.info(f"计算ACF, 滞后阶数: {nlags}")
        acf_values = acf(series.dropna(), nlags=nlags)
        return acf_values
    
    def calculate_pacf(self, series: pd.Series, nlags: int = 40) -> np.ndarray:
        logger.info(f"计算PACF, 滞后阶数: {nlags}")
        pacf_values = pacf(series.dropna(), nlags=nlags)
        return pacf_values
    
    def recommend_ar_order(self, pacf_values: np.ndarray, significance_level: float = 0.05) -> Tuple[int, int]:
        nlags = len(pacf_values) - 1
        confidence_interval = 1.96 / np.sqrt(len(pacf_values))
        
        significant_lags = []
        for i in range(1, nlags + 1):
            if abs(pacf_values[i]) > confidence_interval:
                significant_lags.append(i)
        
        if not significant_lags:
            min_p, max_p = 0, 2
        else:
            min_p = 1
            max_p = min(max(significant_lags) + 1, 5)
        
        logger.info(f"推荐AR阶数范围: p ∈ [{min_p}, {max_p}]")
        return min_p, max_p
    
    def recommend_ma_order(self, acf_values: np.ndarray, significance_level: float = 0.05) -> Tuple[int, int]:
        nlags = len(acf_values) - 1
        confidence_interval = 1.96 / np.sqrt(len(acf_values))
        
        significant_lags = []
        for i in range(1, nlags + 1):
            if abs(acf_values[i]) > confidence_interval:
                significant_lags.append(i)
        
        if not significant_lags:
            min_q, max_q = 0, 2
        else:
            min_q = 1
            max_q = min(max(significant_lags) + 1, 5)
        
        logger.info(f"推荐MA阶数范围: q ∈ [{min_q}, {max_q}]")
        return min_q, max_q
    
    def difference(self, series: pd.Series, order: int = 1) -> pd.Series:
        logger.info(f"进行{order}阶差分")
        diff_series = series.copy()
        for _ in range(order):
            diff_series = diff_series.diff().dropna()
        logger.info(f"{order}阶差分完成")
        return diff_series
    
    def determine_d_value(self, series: pd.Series, max_d: int = 2) -> int:
        logger.info("自动确定差分阶数d")
        
        result = self.adf_test(series)
        if result['is_stationary']:
            logger.info("原始序列已平稳, d=0")
            return 0
        
        for d in range(1, max_d + 1):
            diff_series = self.difference(series, d)
            result = self.adf_test(diff_series)
            if result['is_stationary']:
                logger.info(f"{d}阶差分后序列平稳, d={d}")
                return d
        
        logger.info(f"达到最大差分阶数{max_d}, 使用d={max_d}")
        return max_d
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        logger.info("开始统计分析")
        
        results = {}
        
        results['basic_stats'] = df['close'].describe().to_dict()
        
        results['adf_original'] = self.adf_test(df['close'])
        
        acf_values = self.calculate_acf(df['close'])
        pacf_values = self.calculate_pacf(df['close'])
        results['acf_values'] = acf_values
        results['pacf_values'] = pacf_values
        
        results['p_range'] = self.recommend_ar_order(pacf_values)
        results['q_range'] = self.recommend_ma_order(acf_values)
        results['d_value'] = self.determine_d_value(df['close'])
        
        results['first_diff'] = self.difference(df['close'], 1)
        results['second_diff'] = self.difference(df['close'], 2)
        
        if len(results['first_diff']) > 0:
            results['adf_first_diff'] = self.adf_test(results['first_diff'])
        if len(results['second_diff']) > 0:
            results['adf_second_diff'] = self.adf_test(results['second_diff'])
        
        logger.info("统计分析完成")
        return results