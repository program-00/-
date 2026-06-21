import pandas as pd
import numpy as np
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

class ResidualExtractor:
    def __init__(self):
        pass
    
    def extract_residuals(self, actual: pd.Series, predicted: pd.Series) -> pd.Series:
        logger.info("提取残差序列")
        
        residuals = actual - predicted
        
        logger.info(f"残差提取完成, 残差均值: {residuals.mean():.4f}, 标准差: {residuals.std():.4f}")
        return residuals
    
    def analyze_residuals(self, residuals: pd.Series) -> dict:
        logger.info("分析残差统计特征")
        
        analysis = {
            'mean': residuals.mean(),
            'std': residuals.std(),
            'min': residuals.min(),
            'max': residuals.max(),
            'median': residuals.median(),
            'skew': residuals.skew(),
            'kurtosis': residuals.kurtosis(),
            'abs_mean': np.abs(residuals).mean(),
            'positive_count': (residuals > 0).sum(),
            'negative_count': (residuals < 0).sum(),
            'zero_count': (residuals == 0).sum()
        }
        
        logger.info(f"残差分析完成: 均值={analysis['mean']:.4f}, 标准差={analysis['std']:.4f}")
        return analysis
    
    def split_residuals_for_lstm(self, residuals: pd.Series, window_size: int) -> Tuple[np.ndarray, np.ndarray]:
        logger.info(f"准备LSTM输入数据, 窗口大小: {window_size}")
        
        X, y = [], []
        residuals_array = residuals.values
        
        for i in range(window_size, len(residuals_array)):
            X.append(residuals_array[i-window_size:i])
            y.append(residuals_array[i])
        
        X = np.array(X)
        y = np.array(y)
        
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        logger.info(f"LSTM输入数据准备完成, X形状: {X.shape}, y形状: {y.shape}")
        return X, y