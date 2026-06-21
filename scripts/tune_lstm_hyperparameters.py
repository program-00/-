import argparse
import numpy as np
import pandas as pd
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

try:
    import optuna
except ImportError:
    raise ImportError("请先安装 optuna: conda install -n LSTM optuna -y")

from config.config import LSTMConfig, DataConfig, SARIMAConfig
from src.data_loader import DataLoader
from src.preprocess import DataPreprocessor
from src.sarima_model import SARIMAModel
from src.residual_extractor import ResidualExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class LSTMTuner:
    def __init__(self, residuals, window_size=30):
        self.residuals = residuals
        self.window_size = window_size
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.X, self.y = self._prepare_data(residuals)
    
    def _prepare_data(self, residuals):
        scaled_data = self.scaler.fit_transform(residuals.values.reshape(-1, 1))
        
        X, y = [], []
        for i in range(self.window_size, len(scaled_data)):
            X.append(scaled_data[i-self.window_size:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        return X, y
    
    def _build_model(self, trial):
        model = Sequential()
        
        num_layers = trial.suggest_int('num_layers', 1, 3)
        layer_units = trial.suggest_categorical('layer_units', [32, 64, 128, 256])
        dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5, step=0.1)
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
        optimizer_name = trial.suggest_categorical('optimizer', ['adam', 'rmsprop'])
        use_gru = trial.suggest_categorical('use_gru', [False, True])
        
        layer_type = GRU if use_gru else LSTM
        
        for i in range(num_layers):
            if i == 0:
                model.add(layer_type(units=layer_units, return_sequences=(i != num_layers - 1), input_shape=(self.X.shape[1], 1)))
            else:
                model.add(layer_type(units=layer_units, return_sequences=(i != num_layers - 1)))
            model.add(Dropout(dropout_rate))
        
        model.add(Dense(units=1))
        
        optimizer = Adam(learning_rate=learning_rate) if optimizer_name == 'adam' else RMSprop(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mse')
        
        return model
    
    def objective(self, trial):
        model = self._build_model(trial)
        
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=0)
        
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
        
        split_idx = int(len(self.X) * 0.8)
        X_train, X_val = self.X[:split_idx], self.X[split_idx:]
        y_train, y_val = self.y[:split_idx], self.y[split_idx:]
        
        history = model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=50,
            validation_data=(X_val, y_val),
            callbacks=[early_stopping],
            verbose=0
        )
        
        val_loss = history.history['val_loss'][-1]
        return val_loss
    
    def tune(self, n_trials=100):
        study = optuna.create_study(direction='minimize', study_name='lstm_hyperparameter_tuning')
        study.optimize(self.objective, n_trials=n_trials, show_progress_bar=True)
        
        logger.info(f"最佳参数: {study.best_params}")
        logger.info(f"最佳验证损失: {study.best_value}")
        
        return study.best_params, study.best_value

def load_residuals():
    logger.info("加载数据并计算残差...")
    
    data_config = DataConfig()
    sarima_config = SARIMAConfig()
    preprocessor = DataPreprocessor()
    
    try:
        data_loader = DataLoader(data_config)
        df = data_loader.load_raw_data()
    except FileNotFoundError:
        df = data_loader.fetch_data()
        data_loader.save_raw_data(df)
    
    df = preprocessor.preprocess(df)
    train_data = df['close']
    
    sarima_model = SARIMAModel(sarima_config)
    sarima_model.train(train_data)
    
    sarima_pred = sarima_model.predict(start=0, end=len(train_data)-1)
    residuals = train_data - sarima_pred
    
    logger.info(f"残差数据长度: {len(residuals)}")
    return residuals

def save_best_params(best_params, filepath='outputs/models/best_lstm_params.json'):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(best_params, f, indent=4, ensure_ascii=False)
    logger.info(f"最佳参数已保存到: {filepath}")

def main():
    parser = argparse.ArgumentParser(description="LSTM超参数调优")
    parser.add_argument('--n_trials', type=int, default=50, help="调优次数（默认50次）")
    parser.add_argument('--window_size', type=int, default=30, help="时间窗口大小")
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("LSTM超参数调优开始")
    logger.info("="*60)
    
    residuals = load_residuals()
    
    tuner = LSTMTuner(residuals, window_size=args.window_size)
    best_params, best_value = tuner.tune(n_trials=args.n_trials)
    
    save_best_params(best_params)
    
    logger.info("="*60)
    logger.info("LSTM超参数调优完成")
    logger.info(f"最佳验证损失: {best_value:.6f}")
    logger.info(f"最佳参数: {json.dumps(best_params, indent=4, ensure_ascii=False)}")
    logger.info("="*60)

if __name__ == "__main__":
    main()