import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, explained_variance_score
from typing import Dict, Any, Optional

def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return mean_absolute_error(y_true, y_pred)

def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.sqrt(mean_squared_error(y_true, y_pred))

def calculate_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return mean_squared_error(y_true, y_pred)

def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def calculate_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred))) * 100

def calculate_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rmse = calculate_rmse(y_true, y_pred)
    return rmse / (y_true.max() - y_true.min())

def calculate_median_ae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.median(np.abs(y_true - y_pred))

def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return r2_score(y_true, y_pred)

def calculate_adjusted_r2(y_true: np.ndarray, y_pred: np.ndarray, n_features: int = 1) -> float:
    r2 = r2_score(y_true, y_pred)
    n = len(y_true)
    return 1 - (1 - r2) * (n - 1) / (n - n_features - 1)

def calculate_explained_variance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return explained_variance_score(y_true, y_pred)

def calculate_directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    return np.mean(true_direction == pred_direction) * 100

def calculate_hit_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    correct = np.sum(np.sign(y_true - np.mean(y_true)) == np.sign(y_pred - np.mean(y_true)))
    return correct / len(y_true) * 100

def calculate_theils_u(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    numerator = np.sqrt(np.mean((y_pred - y_true) ** 2))
    denominator = np.sqrt(np.mean(y_pred ** 2)) + np.sqrt(np.mean(y_true ** 2))
    return numerator / denominator

def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model", 
                   n_features: int = 1) -> Dict[str, Any]:
    metrics = {
        'model': model_name,
        'MAE': calculate_mae(y_true, y_pred),
        'RMSE': calculate_rmse(y_true, y_pred),
        'MSE': calculate_mse(y_true, y_pred),
        'MAPE': calculate_mape(y_true, y_pred),
        'SMAPE': calculate_smape(y_true, y_pred),
        'NRMSE': calculate_nrmse(y_true, y_pred),
        'MedianAE': calculate_median_ae(y_true, y_pred),
        'R2': calculate_r2(y_true, y_pred),
        'AdjustedR2': calculate_adjusted_r2(y_true, y_pred, n_features),
        'ExplainedVariance': calculate_explained_variance(y_true, y_pred),
        'DirectionalAccuracy': calculate_directional_accuracy(y_true, y_pred),
        'HitRate': calculate_hit_rate(y_true, y_pred),
        'TheilsU': calculate_theils_u(y_true, y_pred)
    }
    return metrics

def compare_models(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for model_name, metrics in results.items():
        rows.append({
            'Model': model_name,
            'MAE': f"{metrics['MAE']:.4f}",
            'RMSE': f"{metrics['RMSE']:.4f}",
            'MAPE': f"{metrics['MAPE']:.2f}%",
            'R2': f"{metrics['R2']:.4f}",
            'DirectionalAccuracy': f"{metrics['DirectionalAccuracy']:.2f}%",
            'HitRate': f"{metrics['HitRate']:.2f}%",
            'TheilsU': f"{metrics['TheilsU']:.4f}"
        })
    return pd.DataFrame(rows).set_index('Model')

def print_metrics_summary(metrics: Dict[str, Any]) -> None:
    print(f"\n{'='*50}")
    print(f"Model: {metrics['model']}")
    print(f"{'='*50}")
    print(f"Error Metrics:")
    print(f"  MAE:    {metrics['MAE']:.4f}")
    print(f"  RMSE:   {metrics['RMSE']:.4f}")
    print(f"  MSE:    {metrics['MSE']:.4f}")
    print(f"  MAPE:   {metrics['MAPE']:.2f}%")
    print(f"  SMAPE:  {metrics['SMAPE']:.2f}%")
    print(f"  NRMSE:  {metrics['NRMSE']:.4f}")
    print(f"  Median AE: {metrics['MedianAE']:.4f}")
    print(f"\nFit Metrics:")
    print(f"  R2:             {metrics['R2']:.4f}")
    print(f"  Adjusted R2:    {metrics['AdjustedR2']:.4f}")
    print(f"  Explained Var:  {metrics['ExplainedVariance']:.4f}")
    print(f"\nFinancial Time Series Metrics:")
    print(f"  Directional Accuracy: {metrics['DirectionalAccuracy']:.2f}%")
    print(f"  Hit Rate:             {metrics['HitRate']:.2f}%")
    print(f"  Theil's U:            {metrics['TheilsU']:.4f}")
    print(f"{'='*50}")