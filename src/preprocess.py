import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self):
        pass
    
    def check_data_quality(self, df: pd.DataFrame) -> dict:
        logger.info("开始数据质量检查")
        results = {}
        
        results['missing_values'] = df.isnull().sum().to_dict()
        results['missing_percentage'] = (df.isnull().sum() / len(df) * 100).to_dict()
        
        Q1 = df['close'].quantile(0.25)
        Q3 = df['close'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df['close'] < lower_bound) | (df['close'] > upper_bound)]
        results['outlier_count'] = len(outliers)
        results['outlier_percentage'] = len(outliers) / len(df) * 100
        
        results['duplicate_count'] = df.duplicated().sum()
        results['duplicate_percentage'] = df.duplicated().sum() / len(df) * 100
        
        logger.info(f"数据质量检查完成: 缺失值={results['missing_values']}, 异常值={results['outlier_count']}, 重复值={results['duplicate_count']}")
        return results
    
    def handle_missing_values(self, df: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
        logger.info(f"处理缺失值, 方法: {method}")
        df_copy = df.copy()
        
        if method == 'interpolate':
            df_copy = df_copy.set_index('date')
            df_copy['close'] = df_copy['close'].interpolate(method='time')
            df_copy = df_copy.reset_index()
        elif method == 'forward_fill':
            df_copy['close'] = df_copy['close'].ffill()
        elif method == 'backward_fill':
            df_copy['close'] = df_copy['close'].bfill()
        elif method == 'mean':
            df_copy['close'] = df_copy['close'].fillna(df_copy['close'].mean())
        
        df_copy = df_copy.dropna()
        logger.info(f"缺失值处理完成, 剩余记录数: {len(df_copy)}")
        return df_copy
    
    def handle_outliers(self, df: pd.DataFrame, method: str = 'cap') -> pd.DataFrame:
        logger.info(f"处理异常值, 方法: {method}")
        df_copy = df.copy()
        
        Q1 = df_copy['close'].quantile(0.25)
        Q3 = df_copy['close'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        if method == 'cap':
            df_copy['close'] = np.where(df_copy['close'] < lower_bound, lower_bound, df_copy['close'])
            df_copy['close'] = np.where(df_copy['close'] > upper_bound, upper_bound, df_copy['close'])
        elif method == 'remove':
            df_copy = df_copy[(df_copy['close'] >= lower_bound) & (df_copy['close'] <= upper_bound)]
        
        logger.info(f"异常值处理完成")
        return df_copy
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("去除重复值")
        initial_count = len(df)
        df_copy = df.drop_duplicates()
        removed_count = initial_count - len(df_copy)
        logger.info(f"去除重复值完成, 移除 {removed_count} 条重复记录")
        return df_copy
    
    def calculate_rolling_stats(self, df: pd.DataFrame, window: int = 30) -> pd.DataFrame:
        logger.info(f"计算滚动统计量, 窗口大小: {window}")
        df_copy = df.copy()
        df_copy['rolling_mean'] = df_copy['close'].rolling(window=window).mean()
        df_copy['rolling_std'] = df_copy['close'].rolling(window=window).std()
        df_copy['rolling_min'] = df_copy['close'].rolling(window=window).min()
        df_copy['rolling_max'] = df_copy['close'].rolling(window=window).max()
        logger.info("滚动统计量计算完成")
        return df_copy
    
    def split_train_test(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        logger.info(f"划分训练集和测试集, 测试集比例: {test_size}")
        split_idx = int(len(df) * (1 - test_size))
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]
        logger.info(f"训练集: {len(train_df)} 条, 测试集: {len(test_df)} 条")
        return train_df, test_df
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("开始数据预处理")
        df = self.remove_duplicates(df)
        df = self.handle_missing_values(df)
        df = self.handle_outliers(df)
        df = self.calculate_rolling_stats(df)
        logger.info("数据预处理完成")
        return df