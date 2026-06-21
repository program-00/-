import pandas as pd
import logging
import os
from typing import Optional
from config.config import DataConfig

logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, config: DataConfig):
        self.config = config
    
    def fetch_data(self) -> pd.DataFrame:
        local_file = f"{self.config.stock_name}近3年收盘价.csv"
        if os.path.exists(local_file):
            logger.info(f"发现本地数据文件: {local_file}")
            df = pd.read_csv(local_file, parse_dates=['date'])
            df['close'] = pd.to_numeric(df['close'], errors='coerce')
            logger.info(f"从本地加载数据完成, 共 {len(df)} 条记录")
            return df
        
        logger.warning("未找到本地数据文件")
        raise FileNotFoundError(f"未找到本地数据文件: {local_file}")
    
    def save_raw_data(self, df: pd.DataFrame, filename: Optional[str] = None) -> None:
        if filename is None:
            filename = f"{self.config.stock_name}_raw.csv"
        filepath = f"{self.config.raw_data_path}{filename}"
        df.to_csv(filepath, index=False, encoding="utf-8")
        logger.info(f"原始数据已保存到: {filepath}")
    
    def load_raw_data(self, filename: Optional[str] = None) -> pd.DataFrame:
        if filename is None:
            filename = f"{self.config.stock_name}_raw.csv"
        filepath = f"{self.config.raw_data_path}{filename}"
        df = pd.read_csv(filepath, parse_dates=['date'])
        logger.info(f"从 {filepath} 加载数据, 共 {len(df)} 条记录")
        return df
    
    def save_processed_data(self, df: pd.DataFrame, filename: str) -> None:
        filepath = f"{self.config.processed_data_path}{filename}"
        df.to_csv(filepath, index=False, encoding="utf-8")
        logger.info(f"处理后数据已保存到: {filepath}")
    
    def load_processed_data(self, filename: str) -> pd.DataFrame:
        filepath = f"{self.config.processed_data_path}{filename}"
        df = pd.read_csv(filepath, parse_dates=['date'])
        logger.info(f"从 {filepath} 加载处理后数据, 共 {len(df)} 条记录")
        return df