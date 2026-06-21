import pandas as pd
import numpy as np
import logging
import json
import os
from typing import Tuple, Dict, Any
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from config.config import LSTMConfig

logger = logging.getLogger(__name__)

class LSTMModel:
    def __init__(self, config: LSTMConfig):
        self.config = config
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.history = None
        self.best_params = None
    
    def load_best_params(self, filepath: str = 'outputs/models/best_lstm_params.json') -> None:
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                self.best_params = json.load(f)
            logger.info(f"已加载调优参数: {self.best_params}")
        else:
            logger.info("未找到调优参数文件，使用默认配置")
    
    def build_model(self, input_shape: Tuple[int, int]) -> None:
        logger.info(f"构建LSTM模型, 输入形状: {input_shape}")
        
        self.model = Sequential()
        
        if self.best_params is not None:
            self._build_model_with_params(input_shape)
        else:
            self._build_model_default(input_shape)
        
        logger.info("LSTM模型构建完成")
    
    def _build_model_default(self, input_shape: Tuple[int, int]) -> None:
        self.model.add(LSTM(
            units=self.config.layer1_units,
            return_sequences=True,
            input_shape=input_shape
        ))
        self.model.add(Dropout(self.config.dropout_rate))
        
        self.model.add(LSTM(
            units=self.config.layer2_units,
            return_sequences=False
        ))
        self.model.add(Dropout(self.config.dropout_rate))
        
        self.model.add(Dense(units=1))
        
        optimizer = Adam(learning_rate=self.config.learning_rate)
        self.model.compile(optimizer=optimizer, loss='mean_squared_error')
    
    def _build_model_with_params(self, input_shape: Tuple[int, int]) -> None:
        num_layers = self.best_params.get('num_layers', 2)
        layer_units = self.best_params.get('layer_units', 64)
        dropout_rate = self.best_params.get('dropout_rate', 0.2)
        learning_rate = self.best_params.get('learning_rate', 0.001)
        optimizer_name = self.best_params.get('optimizer', 'adam')
        use_gru = self.best_params.get('use_gru', False)
        batch_size = self.best_params.get('batch_size', 32)
        
        layer_type = GRU if use_gru else LSTM
        
        for i in range(num_layers):
            if i == 0:
                self.model.add(layer_type(
                    units=layer_units,
                    return_sequences=(i != num_layers - 1),
                    input_shape=input_shape
                ))
            else:
                self.model.add(layer_type(
                    units=layer_units,
                    return_sequences=(i != num_layers - 1)
                ))
            self.model.add(Dropout(dropout_rate))
        
        self.model.add(Dense(units=1))
        
        optimizer = Adam(learning_rate=learning_rate) if optimizer_name == 'adam' else RMSprop(learning_rate=learning_rate)
        self.model.compile(optimizer=optimizer, loss='mean_squared_error')
        
        self.config.batch_size = batch_size
    
    def get_batch_size(self) -> int:
        if self.best_params is not None and 'batch_size' in self.best_params:
            return self.best_params['batch_size']
        return self.config.batch_size
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray = None, y_val: np.ndarray = None) -> Dict[str, Any]:
        logger.info("开始训练LSTM模型")
        
        early_stopping = EarlyStopping(
            monitor='val_loss' if X_val is not None else 'loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        checkpoint = ModelCheckpoint(
            self.config.model_save_path,
            monitor='val_loss' if X_val is not None else 'loss',
            save_best_only=True,
            verbose=1
        )
        
        callbacks = [early_stopping, checkpoint]
        
        if X_val is not None and y_val is not None:
            self.history = self.model.fit(
                X_train, y_train,
                batch_size=self.config.batch_size,
                epochs=self.config.epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=1
            )
        else:
            self.history = self.model.fit(
                X_train, y_train,
                batch_size=self.config.batch_size,
                epochs=self.config.epochs,
                validation_split=self.config.validation_split,
                callbacks=callbacks,
                verbose=1
            )
        
        logger.info("LSTM模型训练完成")
        
        return {
            'train_loss': self.history.history['loss'][-1],
            'val_loss': self.history.history.get('val_loss', [None])[-1],
            'epochs_trained': len(self.history.history['loss'])
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        logger.info(f"进行LSTM预测, 输入形状: {X.shape}")
        predictions = self.model.predict(X)
        return predictions
    
    def save_model(self, filepath: str = None) -> None:
        if filepath is None:
            filepath = self.config.model_save_path
        
        self.model.save(filepath)
        logger.info(f"LSTM模型已保存到: {filepath}")
    
    @staticmethod
    def load_model(filepath: str) -> 'LSTMModel':
        model = load_model(filepath)
        logger.info(f"从 {filepath} 加载LSTM模型")
        
        lstm_model = LSTMModel(LSTMConfig())
        lstm_model.model = model
        return lstm_model
    
    def get_training_history(self) -> Dict[str, Any]:
        if self.history is None:
            return {}
        
        return {
            'train_loss': self.history.history['loss'],
            'val_loss': self.history.history.get('val_loss', [])
        }