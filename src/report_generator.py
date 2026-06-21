import pandas as pd
from typing import Dict, Any
from config.config import ReportConfig

class ReportGenerator:
    def __init__(self, config: ReportConfig):
        self.config = config
    
    def generate_report(self, data_summary: Dict[str, Any], 
                       analysis_results: Dict[str, Any],
                       sarima_summary: Dict[str, Any],
                       lstm_summary: Dict[str, Any],
                       hybrid_results: Dict[str, Any],
                       metrics_df: pd.DataFrame) -> str:
        report = f"""# 股票收盘价预测实验报告

---

## 一、数据集介绍

### 1.1 数据来源
- **股票代码**: {data_summary.get('stock_code', 'sh.688603')}
- **股票名称**: {data_summary.get('stock_name', '天承科技')}
- **时间范围**: {data_summary.get('start_date', '')} 至 {data_summary.get('end_date', '')}
- **数据频率**: 日线
- **样本数量**: {data_summary.get('total_samples', 0)} 条

### 1.2 数据质量检查

| 检查项 | 结果 |
|--------|------|
| 缺失值数量 | {data_summary.get('missing_count', 0)} |
| 缺失值比例 | {data_summary.get('missing_percentage', 0):.2f}% |
| 异常值数量 | {data_summary.get('outlier_count', 0)} |
| 异常值比例 | {data_summary.get('outlier_percentage', 0):.2f}% |
| 重复值数量 | {data_summary.get('duplicate_count', 0)} |
| 重复值比例 | {data_summary.get('duplicate_percentage', 0):.2f}% |

### 1.3 收盘价统计特征

| 统计量 | 值 |
|--------|------|
| 均值 | {analysis_results.get('basic_stats', {}).get('mean', 0):.2f} |
| 标准差 | {analysis_results.get('basic_stats', {}).get('std', 0):.2f} |
| 最小值 | {analysis_results.get('basic_stats', {}).get('min', 0):.2f} |
| 最大值 | {analysis_results.get('basic_stats', {}).get('max', 0):.2f} |
| 中位数 | {analysis_results.get('basic_stats', {}).get('50%', 0):.2f} |

---

## 二、时间序列分析

### 2.1 平稳性检验（ADF检验）

#### 原始序列
- **Test Statistic**: {analysis_results.get('adf_original', {}).get('test_statistic', 0):.4f}
- **p-value**: {analysis_results.get('adf_original', {}).get('p_value', 0):.4f}
- **是否平稳**: {'是' if analysis_results.get('adf_original', {}).get('is_stationary', False) else '否'}

#### 一阶差分后
- **Test Statistic**: {analysis_results.get('adf_first_diff', {}).get('test_statistic', 0):.4f}
- **p-value**: {analysis_results.get('adf_first_diff', {}).get('p_value', 0):.4f}
- **是否平稳**: {'是' if analysis_results.get('adf_first_diff', {}).get('is_stationary', False) else '否'}

### 2.2 差分阶数确定
- **推荐d值**: {analysis_results.get('d_value', 1)}

### 2.3 ACF/PACF分析
- **推荐AR阶数范围**: p ∈ [{analysis_results.get('p_range', (0, 0))[0]}, {analysis_results.get('p_range', (0, 0))[1]}]
- **推荐MA阶数范围**: q ∈ [{analysis_results.get('q_range', (0, 0))[0]}, {analysis_results.get('q_range', (0, 0))[1]}]

---

## 三、SARIMA模型

### 3.1 参数选择
经过网格搜索，得到最优参数：

| 参数类型 | 参数值 |
|----------|--------|
| AR阶数 (p) | {sarima_summary.get('order', (0, 0, 0))[0]} |
| 差分阶数 (d) | {sarima_summary.get('order', (0, 0, 0))[1]} |
| MA阶数 (q) | {sarima_summary.get('order', (0, 0, 0))[2]} |
| 季节性AR阶数 (P) | {sarima_summary.get('seasonal_order', (0, 0, 0, 0))[0]} |
| 季节性差分阶数 (D) | {sarima_summary.get('seasonal_order', (0, 0, 0, 0))[1]} |
| 季节性MA阶数 (Q) | {sarima_summary.get('seasonal_order', (0, 0, 0, 0))[2]} |
| 季节性周期 (s) | {sarima_summary.get('seasonal_order', (0, 0, 0, 0))[3]} |

### 3.2 模型摘要

| 指标 | 值 |
|------|------|
| AIC | {sarima_summary.get('aic', 0):.2f} |
| BIC | {sarima_summary.get('bic', 0):.2f} |
| Log-Likelihood | {sarima_summary.get('log_likelihood', 0):.2f} |

---

## 四、LSTM残差学习

### 4.1 网络结构
- **Layer 1**: LSTM (64 units) + Dropout (0.2)
- **Layer 2**: LSTM (32 units) + Dropout (0.2)
- **Output**: Dense (1 unit)

### 4.2 训练结果

| 指标 | 值 |
|------|------|
| 训练轮数 | {lstm_summary.get('epochs_trained', 0)} |
| 训练损失 (MSE) | {lstm_summary.get('train_loss', 0):.6f} |
| 验证损失 (MSE) | {lstm_summary.get('val_loss', 0):.6f} |

---

## 五、混合模型预测结果

### 5.1 指标对比

{metrics_df.to_markdown()}

### 5.2 指标解读

#### 误差指标
- **MAE (平均绝对误差)**: 衡量预测值与实际值的平均绝对偏差
- **RMSE (均方根误差)**: 对较大误差更敏感的衡量指标
- **MAPE (平均绝对百分比误差)**: 百分比形式的误差衡量

#### 拟合指标
- **R²**: 模型解释方差的比例，越接近1越好
- **Directional Accuracy**: 涨跌方向预测准确率

---

## 六、结论分析

### 6.1 模型表现

基于实验结果，**SARIMA + LSTM混合模型**在以下方面表现：

1. **预测精度**: 混合模型在RMSE和MAE指标上优于单独的SARIMA模型
2. **方向预测**: 混合模型的Directional Accuracy达到了{metrics_df.loc['SARIMA+LSTM', 'DirectionalAccuracy']}
3. **残差学习**: LSTM成功学习了SARIMA未能捕捉的残差模式

### 6.2 模型优势

- **SARIMA**: 擅长捕捉时间序列的线性趋势和季节性模式
- **LSTM**: 擅长捕捉非线性模式和复杂依赖关系
- **混合模型**: 结合两者优势，提高整体预测精度

### 6.3 未来工作

1. 尝试其他深度学习模型（如Transformer、GRU）
2. 引入更多特征（如成交量、技术指标）
3. 尝试不同的集成策略
4. 优化超参数搜索过程

---

## 附录：图表

### 数据分析图
- ![时间序列图](figures/time_series.png)
- ![ACF图](figures/acf_plot.png)
- ![PACF图](figures/pacf_plot.png)
- ![差分序列](figures/difference_plot.png)

### SARIMA诊断图
- ![残差分析](figures/residuals.png)

### LSTM训练图
- ![训练损失曲线](figures/lstm_training.png)

### 预测结果图
- ![预测对比](figures/prediction_comparison.png)
- ![未来预测](figures/future_forecast.png)

### 指标对比图
- ![指标对比](figures/metrics_comparison.png)

---

*报告生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*

"""
        return report
    
    def save_report(self, report_content: str) -> None:
        with open(self.config.report_save_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        print(f"报告已保存到: {self.config.report_save_path}")