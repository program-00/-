import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from scipy import stats
from typing import Dict, Any, Optional
from config.config import VisualizationConfig

plt.switch_backend('Agg')

class Visualization:
    def __init__(self, config: VisualizationConfig):
        self.config = config
        plt.style.use(config.style)
        self._set_chinese_font()
    
    def _set_chinese_font(self):
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['axes.unicode_minus'] = False
    
    def plot_time_series(self, df: pd.DataFrame, title: str = "收盘价时间序列", 
                         filename: str = "time_series.png") -> None:
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        ax.plot(df['date'], df['close'], label='收盘价', color='blue')
        ax.plot(df['date'], df['rolling_mean'], label='30日滚动均值', color='orange')
        ax.plot(df['date'], df['rolling_std'], label='30日滚动标准差', color='green')
        ax.set_title(title)
        ax.set_xlabel('日期')
        ax.set_ylabel('收盘价 (元)')
        ax.legend()
        ax.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_missing_values(self, df: pd.DataFrame, filename: str = "missing_values.png") -> None:
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        sns.heatmap(df.isnull(), cbar=False, ax=ax, cmap='viridis')
        ax.set_title('缺失值热力图')
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_boxplot(self, df: pd.DataFrame, filename: str = "boxplot.png") -> None:
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        sns.boxplot(x=df['close'], ax=ax)
        ax.set_title('收盘价箱线图')
        ax.set_xlabel('收盘价 (元)')
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_acf(self, series: pd.Series, lags: int = 40, filename: str = "acf_plot.png") -> None:
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        plot_acf(series.dropna(), lags=lags, ax=ax)
        ax.set_title('自相关函数 (ACF)')
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_adf_result(self, adf_result: Dict[str, Any], title: str = "ADF平稳性检验", 
                        filename: str = "adf_plot.png") -> None:
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        
        test_stat = adf_result['test_statistic']
        p_value = adf_result['p_value']
        critical_values = adf_result['critical_values']
        is_stationary = adf_result['is_stationary']
        
        y_pos = [3, 2, 1, 0]
        labels = ['检验统计量', '1%临界值', '5%临界值', '10%临界值']
        values = [test_stat, critical_values['1%'], critical_values['5%'], critical_values['10%']]
        colors = ['red' if i == 0 else 'blue' for i in range(4)]
        
        bars = ax.barh(y_pos, values, color=colors)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel('值')
        ax.set_title(title)
        
        ax.axvline(x=0, color='gray', linestyle='--')
        
        for i, v in enumerate(values):
            ax.text(v + 0.1, y_pos[i], f'{v:.4f}', va='center')
        
        status_text = f"序列{'平稳' if is_stationary else '不平稳'} (p-value={p_value:.4f})"
        ax.text(0.5, -0.15, status_text, transform=ax.transAxes, ha='center', 
                fontsize=12, fontweight='bold', color='green' if is_stationary else 'red')
        
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_adf_series(self, series: pd.Series, adf_result: Dict[str, Any], 
                        title: str = "ADF平稳性分析", filename: str = "adf_series.png") -> None:
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        
        ax.plot(series.index, series.values, color='blue')
        ax.set_title(title)
        ax.set_xlabel('日期')
        ax.grid(True)
        
        test_stat = adf_result['test_statistic']
        p_value = adf_result['p_value']
        
        adf_text = f"(ADF statistic: {test_stat:.4f}, p-value: {p_value:.4e})"
        ax.text(0.02, 0.95, adf_text, transform=ax.transAxes, 
                bbox=dict(facecolor='white', alpha=0.8))
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_adf_analysis_grid(self, original: pd.Series, adf_original: Dict[str, Any],
                                first_diff: pd.Series, adf_first_diff: Dict[str, Any],
                                seasonal_diff: pd.Series = None, adf_seasonal: Dict[str, Any] = None,
                                first_seasonal_diff: pd.Series = None, adf_first_seasonal: Dict[str, Any] = None,
                                filename: str = "adf_analysis_grid.png") -> None:
        plots = [
            (original, adf_original, '原始序列'),
            (first_diff, adf_first_diff, '一阶差分')
        ]
        
        if seasonal_diff is not None and adf_seasonal is not None:
            plots.append((seasonal_diff, adf_seasonal, '季节性差分 (滞后12期)'))
        
        if first_seasonal_diff is not None and adf_first_seasonal is not None:
            plots.append((first_seasonal_diff, adf_first_seasonal, '一阶差分+季节性差分'))
        
        n_plots = len(plots)
        rows = (n_plots + 1) // 2
        cols = 2
        
        fig, axes = plt.subplots(rows, cols, figsize=(16, 10), dpi=self.config.dpi)
        
        for i, (series, adf_result, title) in enumerate(plots):
            row = i // cols
            col = i % cols
            
            if rows > 1:
                ax = axes[row, col]
            else:
                ax = axes[col]
            
            ax.plot(series.index, series.values, color='blue')
            ax.set_title(title)
            ax.set_xlabel('日期')
            ax.grid(True)
            
            test_stat = adf_result['test_statistic']
            p_value = adf_result['p_value']
            
            adf_text = f"(ADF统计量: {test_stat:.4f}, p值: {p_value:.4e})"
            ax.text(0.02, 0.95, adf_text, transform=ax.transAxes, 
                    bbox=dict(facecolor='white', alpha=0.8))
            
            plt.setp(ax.get_xticklabels(), rotation=45)
        
        for i in range(n_plots, rows * cols):
            row = i // cols
            col = i % cols
            if rows > 1:
                axes[row, col].axis('off')
            else:
                axes[col].axis('off')
        
        fig.suptitle('ADF平稳性分析', fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_pacf(self, series: pd.Series, lags: int = 40, filename: str = "pacf_plot.png") -> None:
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        plot_pacf(series.dropna(), lags=lags, ax=ax)
        ax.set_title('偏自相关函数 (PACF)')
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_acf_pacf_grid(self, original: pd.Series, first_diff: pd.Series,
                            lags: int = 25, filename: str = "acf_pacf_grid.png") -> None:
        fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=self.config.dpi)
        
        plot_acf(original.dropna(), lags=lags, ax=axes[0, 0])
        axes[0, 0].set_title('原始序列 — ACF')
        axes[0, 0].set_xlabel('滞后期')
        axes[0, 0].set_ylabel('自相关系数')
        
        plot_pacf(original.dropna(), lags=lags, ax=axes[0, 1])
        axes[0, 1].set_title('原始序列 — PACF')
        axes[0, 1].set_xlabel('滞后期')
        axes[0, 1].set_ylabel('偏自相关系数')
        
        plot_acf(first_diff.dropna(), lags=lags, ax=axes[1, 0])
        axes[1, 0].set_title('一阶差分 — ACF')
        axes[1, 0].set_xlabel('滞后期')
        axes[1, 0].set_ylabel('自相关系数')
        
        plot_pacf(first_diff.dropna(), lags=lags, ax=axes[1, 1])
        axes[1, 1].set_title('一阶差分 — PACF')
        axes[1, 1].set_xlabel('滞后期')
        axes[1, 1].set_ylabel('偏自相关系数')
        
        fig.suptitle('ACF / PACF 分析', fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_difference(self, original: pd.Series, diff1: pd.Series, diff2: pd.Series,
                        filename: str = "difference_plot.png") -> None:
        fig, axes = plt.subplots(3, 1, figsize=(12, 12), dpi=self.config.dpi)
        
        axes[0].plot(original.index, original.values)
        axes[0].set_title('原始序列')
        
        axes[1].plot(diff1.index, diff1.values)
        axes[1].set_title('一阶差分')
        
        axes[2].plot(diff2.index, diff2.values)
        axes[2].set_title('二阶差分')
        
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_residuals(self, residuals: pd.Series, filename: str = "residuals.png") -> None:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=self.config.dpi)
        
        axes[0, 0].plot(residuals.index, residuals.values)
        axes[0, 0].set_title('残差时序图')
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        
        axes[0, 1].hist(residuals.values, bins=30)
        axes[0, 1].set_title('残差直方图')
        
        stats.probplot(residuals.values, plot=axes[1, 0])
        axes[1, 0].set_title('QQ图')
        
        plot_acf(residuals.dropna(), lags=20, ax=axes[1, 1])
        axes[1, 1].set_title('残差ACF')
        
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_lstm_training(self, history: Dict[str, Any], filename: str = "lstm_training.png") -> None:
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        ax.plot(history['train_loss'], label='训练损失', color='blue')
        if 'val_loss' in history and len(history['val_loss']) > 0:
            ax.plot(history['val_loss'], label='验证损失', color='orange')
        ax.set_title('LSTM训练损失曲线')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('MSE Loss')
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_prediction_comparison(self, actual: pd.Series, sarima_pred: pd.Series, 
                                   lstm_pred: pd.Series, hybrid_pred: pd.Series,
                                   title: str = "预测结果对比", 
                                   filename: str = "prediction_comparison.png") -> None:
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        ax.plot(actual.index, actual.values, label='实际值', color='black', linewidth=2)
        ax.plot(sarima_pred.index, sarima_pred.values, label='SARIMA', color='red', linestyle='--')
        ax.plot(lstm_pred.index, lstm_pred.values, label='LSTM残差', color='green', linestyle='-.')
        ax.plot(hybrid_pred.index, hybrid_pred.values, label='SARIMA+LSTM', color='blue')
        ax.set_title(title)
        ax.set_xlabel('日期')
        ax.set_ylabel('收盘价 (元)')
        ax.legend()
        ax.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_future_forecast(self, last_data: pd.Series, future_pred: pd.Series,
                             conf_int: Optional[pd.DataFrame] = None,
                             title: str = "未来预测", filename: str = "future_forecast.png") -> None:
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        
        ax.plot(last_data.index[-60:], last_data.values[-60:], label='历史数据', color='black')
        ax.plot(future_pred.index, future_pred.values, label='预测值', color='blue')
        
        if conf_int is not None:
            ax.fill_between(future_pred.index, 
                           conf_int.iloc[:, 0], 
                           conf_int.iloc[:, 1], 
                           color='blue', alpha=0.2, label='95%置信区间')
        
        ax.set_title(title)
        ax.set_xlabel('日期')
        ax.set_ylabel('收盘价 (元)')
        ax.legend()
        ax.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()
    
    def plot_metrics_comparison(self, metrics_df: pd.DataFrame, filename: str = "metrics_comparison.png") -> None:
        metrics_to_plot = ['MAE', 'RMSE', 'MAPE', 'R2', 'DirectionalAccuracy']
        fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(20, 5), dpi=self.config.dpi)
        
        for i, metric in enumerate(metrics_to_plot):
            axes[i].bar(metrics_df.index, metrics_df[metric])
            axes[i].set_title(metric)
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f"{self.config.figure_save_path}{filename}", bbox_inches='tight')
        plt.close()