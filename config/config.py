from dataclasses import dataclass, field
from typing import Optional, Dict, Any

@dataclass
class DataConfig:
    stock_code: str = "sh.688603"
    stock_name: str = "天承科技"
    start_date: str = "2023-06-15"
    end_date: str = "2026-06-15"
    frequency: str = "d"
    adjustflag: str = "3"
    fields: str = "date,close"
    raw_data_path: str = "data/raw/"
    processed_data_path: str = "data/processed/"

@dataclass
class SARIMAConfig:
    p_range: tuple = (0, 3)
    d_range: tuple = (0, 2)
    q_range: tuple = (0, 3)
    P_range: tuple = (0, 2)
    D_range: tuple = (0, 1)
    Q_range: tuple = (0, 2)
    s: int = 7
    seasonal: bool = True
    forecast_days: int = 30
    model_save_path: str = "outputs/models/sarima_model.pkl"

@dataclass
class LSTMConfig:
    window_size: int = 30
    layer1_units: int = 64
    layer2_units: int = 32
    dropout_rate: float = 0.2
    learning_rate: float = 0.001
    epochs: int = 100
    batch_size: int = 32
    validation_split: float = 0.2
    model_save_path: str = "outputs/models/lstm_model.h5"

@dataclass
class HybridConfig:
    forecast_days: int = 30
    prediction_save_path: str = "outputs/predictions/"

@dataclass
class VisualizationConfig:
    figure_save_path: str = "outputs/figures/"
    dpi: int = 300
    figsize: tuple = (12, 6)
    style: str = "seaborn-v0_8-whitegrid"

@dataclass
class ReportConfig:
    report_save_path: str = "outputs/reports/report.md"

@dataclass
class LoggingConfig:
    log_level: str = "INFO"
    log_file: str = "logs/prediction_system.log"

@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    sarima: SARIMAConfig = field(default_factory=SARIMAConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

def get_config() -> Config:
    return Config()