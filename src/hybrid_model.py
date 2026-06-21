import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, Any
from src.sarima_model import SARIMAModel
from src.lstm_model import LSTMModel
from src.residual_extractor import ResidualExtractor
from config.config import HybridConfig, LSTMConfig

logger = logging.getLogger(__name__)

class HybridModel:
    def __init__(self, sarima_model: SARIMAModel, lstm_model: LSTMModel, 
                 residual_extractor: ResidualExtractor, config: HybridConfig):
        self.sarima_model = sarima_model
        self.lstm_model = lstm_model
        self.residual_extractor = residual_extractor
        self.config = config
    
    def train(self, train_data: pd.Series) -> Dict[str, Any]:
        logger.info("训练混合模型")
        
        self.lstm_model.load_best_params()
        
        sarima_summary = self.sarima_model.train(train_data)
        
        sarima_pred_train = self.sarima_model.predict(start=0, end=len(train_data)-1)
        
        residuals = self.residual_extractor.extract_residuals(train_data, sarima_pred_train)
        
        lstm_config = LSTMConfig()
        X, y = self.residual_extractor.split_residuals_for_lstm(residuals, lstm_config.window_size)
        
        split_idx = int(len(X) * (1 - lstm_config.validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        self.lstm_model.build_model(input_shape=(X_train.shape[1], 1))
        lstm_summary = self.lstm_model.train(X_train, y_train, X_val, y_val)
        
        return {
            'sarima_summary': sarima_summary,
            'lstm_summary': lstm_summary,
            'residuals_stats': self.residual_extractor.analyze_residuals(residuals)
        }
    
    def predict(self, data: pd.Series, forecast_days: int = None) -> Dict[str, Any]:
        if forecast_days is None:
            forecast_days = self.config.forecast_days
        
        logger.info(f"混合模型预测, 预测天数: {forecast_days}")
        
        sarima_pred, sarima_conf_int = self.sarima_model.get_forecast_with_confidence(forecast_days)
        
        residuals = self.sarima_model.get_residuals()
        
        lstm_config = LSTMConfig()
        X_residuals, _ = self.residual_extractor.split_residuals_for_lstm(residuals, lstm_config.window_size)
        
        last_window = X_residuals[-1:]
        
        lstm_residual_preds = []
        current_window = last_window
        
        for _ in range(forecast_days):
            pred = self.lstm_model.predict(current_window)
            lstm_residual_preds.append(pred[0][0])
            
            current_window = np.roll(current_window, -1, axis=1)
            current_window[0, -1, 0] = pred[0][0]
        
        lstm_residual_preds = np.array(lstm_residual_preds)
        
        hybrid_pred = sarima_pred.values + lstm_residual_preds
        
        hybrid_pred_series = pd.Series(hybrid_pred, index=sarima_pred.index)
        
        return {
            'sarima_pred': sarima_pred,
            'lstm_residual_pred': pd.Series(lstm_residual_preds, index=sarima_pred.index),
            'hybrid_pred': hybrid_pred_series,
            'sarima_conf_int': sarima_conf_int
        }
    
    def predict_in_sample(self, data: pd.Series) -> Dict[str, Any]:
        logger.info("混合模型样本内预测")
        
        sarima_pred = self.sarima_model.predict(start=0, end=len(data)-1)
        
        residuals = self.residual_extractor.extract_residuals(data, sarima_pred)
        
        lstm_config = LSTMConfig()
        X, _ = self.residual_extractor.split_residuals_for_lstm(residuals, lstm_config.window_size)
        
        lstm_residual_preds = self.lstm_model.predict(X).flatten()
        
        start_idx = lstm_config.window_size
        hybrid_pred = sarima_pred[start_idx:].values + lstm_residual_preds
        
        return {
            'sarima_pred': sarima_pred,
            'lstm_residual_pred': pd.Series(lstm_residual_preds, index=data.index[start_idx:]),
            'hybrid_pred': pd.Series(hybrid_pred, index=data.index[start_idx:]),
            'actual': data[start_idx:]
        }
    
    def save_models(self) -> None:
        logger.info("保存混合模型组件")
        self.sarima_model.save_model()
        self.lstm_model.save_model()
        logger.info("混合模型组件保存完成")