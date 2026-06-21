# 股票收盘价预测系统

基于 **SARIMA + LSTM残差修正混合预测模型** 的股票收盘价预测系统。

## 项目架构

```
project/
├── data/
│   ├── raw/           # 原始数据
│   └── processed/     # 处理后数据
├── config/
│   └── config.py      # 配置文件
├── src/
│   ├── data_loader.py         # 数据加载模块
│   ├── preprocess.py          # 数据预处理模块
│   ├── statistics_analysis.py # 统计分析模块
│   ├── sarima_model.py        # SARIMA模型模块
│   ├── residual_extractor.py  # 残差提取模块
│   ├── lstm_model.py          # LSTM模型模块
│   ├── hybrid_model.py        # 混合模型模块
│   ├── metrics.py             # 指标评估模块
│   ├── visualization.py       # 可视化模块
│   └── report_generator.py    # 报告生成模块
├── outputs/
│   ├── figures/      # 图表输出
│   ├── models/       # 模型保存
│   ├── reports/      # 报告输出
│   └── predictions/  # 预测结果
├── main.py           # 主程序
├── requirements.txt  # 依赖列表
└── README.md         # 说明文档
```

## 环境要求

- Python 3.11+
- Anaconda 或 Miniconda

## 安装依赖

```bash
conda activate LSTM
pip install -r requirements.txt
```

## 运行方式

### 基本运行

```bash
python main.py
```

### 指定预测天数

```bash
python main.py --predict_days 30
```

## 配置说明

配置文件位于 `config/config.py`，包含以下配置项：

### 数据配置
- `stock_code`: 股票代码（默认: sh.688603）
- `stock_name`: 股票名称（默认: 天承科技）
- `start_date`: 起始日期（默认: 2023-06-15）
- `end_date`: 结束日期（默认: 2026-06-15）

### SARIMA配置
- `p_range`, `d_range`, `q_range`: AR、差分、MA阶数范围
- `P_range`, `D_range`, `Q_range`: 季节性阶数范围
- `s`: 季节性周期（默认: 7）
- `forecast_days`: 预测天数（默认: 30）

### LSTM配置
- `window_size`: 滑动窗口大小（默认: 30）
- `layer1_units`: 第一层LSTM单元数（默认: 64）
- `layer2_units`: 第二层LSTM单元数（默认: 32）
- `dropout_rate`: Dropout比率（默认: 0.2）
- `learning_rate`: 学习率（默认: 0.001）
- `epochs`: 训练轮数（默认: 100）
- `batch_size`: 批次大小（默认: 32）

## 输出内容

### 数据文件
- `data/raw/*.csv`: 原始数据
- `data/processed/*.csv`: 处理后数据
- `outputs/predictions/future_predictions.csv`: 未来预测结果

### 模型文件
- `outputs/models/sarima_model.pkl`: SARIMA模型
- `outputs/models/lstm_model.h5`: LSTM模型

### 图表文件
- `outputs/figures/time_series.png`: 时间序列图
- `outputs/figures/acf_plot.png`: ACF图
- `outputs/figures/pacf_plot.png`: PACF图
- `outputs/figures/difference_plot.png`: 差分序列图
- `outputs/figures/residuals.png`: 残差诊断图
- `outputs/figures/lstm_training.png`: LSTM训练损失图
- `outputs/figures/prediction_comparison.png`: 预测对比图
- `outputs/figures/future_forecast.png`: 未来预测图
- `outputs/figures/metrics_comparison.png`: 指标对比图

### 报告文件
- `outputs/reports/report.md`: 实验报告

## 模型流程

1. **数据加载**: 从baostock获取股票历史数据
2. **数据预处理**: 缺失值处理、异常值处理、重复值去除
3. **统计分析**: ADF检验、ACF/PACF分析、差分分析
4. **SARIMA建模**: 网格搜索最优参数、训练模型
5. **残差提取**: 获取SARIMA预测残差
6. **LSTM训练**: 学习残差序列模式
7. **混合预测**: SARIMA预测 + LSTM残差修正
8. **模型评估**: 多指标评估对比
9. **可视化**: 生成各类图表
10. **报告生成**: 自动生成实验报告

## 评估指标

- **误差指标**: MAE, RMSE, MSE, MAPE, SMAPE, NRMSE, Median AE
- **拟合指标**: R², Adjusted R², Explained Variance
- **金融指标**: Directional Accuracy, Hit Rate, Theil's U Statistic

## 支持的扩展

- [ ] Transformer模型
- [ ] XGBoost模型
- [ ] GRU模型

## 许可证

MIT License