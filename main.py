import argparse
import logging
import pandas as pd
import numpy as np
from datetime import datetime

from config.config import get_config
from src.data_loader import DataLoader
from src.preprocess import DataPreprocessor
from src.statistics_analysis import StatisticsAnalyzer
from src.sarima_model import SARIMAModel
from src.residual_extractor import ResidualExtractor
from src.lstm_model import LSTMModel
from src.hybrid_model import HybridModel
from src.metrics import evaluate_model, compare_models, print_metrics_summary
from src.visualization import Visualization
from src.report_generator import ReportGenerator

def setup_logging(log_level: str = "INFO", log_file: str = None) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file) if log_file else logging.StreamHandler()
        ]
    )

def main(predict_days: int = 30):
    config = get_config()
    setup_logging(config.logging.log_level, config.logging.log_file)
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("股票收盘价预测系统 - SARIMA + LSTM混合模型")
    logger.info("=" * 60)
    
    logger.info(f"预测天数: {predict_days}")
    config.hybrid.forecast_days = predict_days
    
    data_loader = DataLoader(config.data)
    preprocessor = DataPreprocessor()
    analyzer = StatisticsAnalyzer()
    sarima_model = SARIMAModel(config.sarima)
    lstm_model = LSTMModel(config.lstm)
    residual_extractor = ResidualExtractor()
    hybrid_model = HybridModel(sarima_model, lstm_model, residual_extractor, config.hybrid)
    visualization = Visualization(config.visualization)
    report_generator = ReportGenerator(config.report)
    
    logger.info("阶段1: 数据加载")
    try:
        df = data_loader.load_raw_data()
        logger.info("成功加载本地数据")
    except FileNotFoundError:
        logger.info("本地数据不存在，从网络获取")
        df = data_loader.fetch_data()
        data_loader.save_raw_data(df)
    
    data_summary = {
        'stock_code': config.data.stock_code,
        'stock_name': config.data.stock_name,
        'start_date': config.data.start_date,
        'end_date': config.data.end_date,
        'total_samples': len(df)
    }
    
    logger.info("阶段2: 数据质量检查")
    quality_report = preprocessor.check_data_quality(df)
    data_summary.update({
        'missing_count': quality_report['missing_values'].get('close', 0),
        'missing_percentage': quality_report['missing_percentage'].get('close', 0),
        'outlier_count': quality_report['outlier_count'],
        'outlier_percentage': quality_report['outlier_percentage'],
        'duplicate_count': quality_report['duplicate_count'],
        'duplicate_percentage': quality_report['duplicate_percentage']
    })
    
    logger.info("阶段3: 数据预处理")
    df = preprocessor.preprocess(df)
    data_loader.save_processed_data(df, "processed_data.csv")
    
    logger.info("阶段4: 统计分析")
    analysis_results = analyzer.analyze(df)
    
    logger.info("阶段5: 可视化数据分析")
    visualization.plot_time_series(df, title=f"{config.data.stock_name}收盘价时间序列")
    visualization.plot_missing_values(df)
    visualization.plot_boxplot(df)
    visualization.plot_acf_pacf_grid(df['close'], analysis_results['first_diff'])
    visualization.plot_difference(df['close'], 
                                  analysis_results['first_diff'], 
                                  analysis_results['second_diff'])
    visualization.plot_adf_analysis_grid(
            df['close'], analysis_results['adf_original'],
            analysis_results['first_diff'], analysis_results['adf_first_diff']
        )
    
    logger.info("阶段6: 训练SARIMA模型")
    train_data = df['close']
    sarima_summary = sarima_model.train(train_data)
    
    logger.info("阶段7: SARIMA诊断")
    residuals = sarima_model.get_residuals()
    visualization.plot_residuals(residuals)
    
    lb_result = sarima_model.ljung_box_test(lags=20)
    print("\n" + "="*50)
    print("Ljung-Box 检验结果")
    print("="*50)
    print(f"检验滞后阶数: {lb_result['lags']}")
    print(f"序列是否为白噪声: {'是' if lb_result['is_white_noise'] else '否'}")
    print("\n滞后阶数 | Ljung-Box统计量 | p值")
    print("-"*45)
    for i in range(lb_result['lags']):
        print(f"{i+1:^8} | {lb_result['lb_stat'][i]:^16.4f} | {lb_result['lb_pvalue'][i]:.4f}")
    
    logger.info("阶段8: 训练LSTM模型学习残差")
    hybrid_train_results = hybrid_model.train(train_data)
    lstm_summary = hybrid_train_results['lstm_summary']
    
    logger.info("阶段9: LSTM训练可视化")
    lstm_history = lstm_model.get_training_history()
    visualization.plot_lstm_training(lstm_history)
    
    logger.info("阶段10: 样本内预测")
    in_sample_results = hybrid_model.predict_in_sample(train_data)
    
    logger.info("阶段11: 模型评估")
    metrics_results = {}
    
    sarima_pred = in_sample_results['sarima_pred'][config.lstm.window_size:]
    lstm_residual_pred = in_sample_results['lstm_residual_pred']
    hybrid_pred = in_sample_results['hybrid_pred']
    actual = in_sample_results['actual']
    
    actual_residuals = actual.values - sarima_pred.values
    
    metrics_results['SARIMA'] = evaluate_model(
        actual.values, sarima_pred.values, "SARIMA"
    )
    metrics_results['LSTM'] = evaluate_model(
        actual_residuals, lstm_residual_pred.values, "LSTM"
    )
    metrics_results['SARIMA+LSTM'] = evaluate_model(
        actual.values, hybrid_pred.values, "SARIMA+LSTM"
    )
    
    for model_name, metrics in metrics_results.items():
        print_metrics_summary(metrics)
    
    metrics_df = compare_models(metrics_results)
    print("\n模型对比表:")
    print(metrics_df.to_string())
    
    logger.info("阶段12: 预测结果可视化")
    visualization.plot_prediction_comparison(
        actual, sarima_pred, 
        pd.Series(sarima_pred.values + lstm_residual_pred.values, index=sarima_pred.index),
        hybrid_pred,
        title=f"{config.data.stock_name}预测结果对比"
    )
    
    logger.info("阶段13: 未来预测")
    future_results = hybrid_model.predict(train_data, forecast_days=predict_days)
    
    visualization.plot_future_forecast(
        train_data, 
        future_results['hybrid_pred'],
        future_results['sarima_conf_int'],
        title=f"{config.data.stock_name}未来{predict_days}天预测"
    )
    
    visualization.plot_metrics_comparison(metrics_df)
    
    logger.info("阶段14: 保存模型")
    hybrid_model.save_models()
    
    logger.info("阶段15: 保存预测结果")
    future_results_df = pd.DataFrame({
        'date': future_results['hybrid_pred'].index,
        'sarima_pred': future_results['sarima_pred'].values,
        'lstm_residual_pred': future_results['lstm_residual_pred'].values,
        'hybrid_pred': future_results['hybrid_pred'].values,
        'lower_ci': future_results['sarima_conf_int'].iloc[:, 0].values,
        'upper_ci': future_results['sarima_conf_int'].iloc[:, 1].values
    })
    future_results_df.to_csv(f"{config.hybrid.prediction_save_path}future_predictions.csv", 
                            index=False, encoding='utf-8')
    
    logger.info("阶段16: 生成实验报告")
    report = report_generator.generate_report(
        data_summary=data_summary,
        analysis_results=analysis_results,
        sarima_summary=sarima_summary,
        lstm_summary=lstm_summary,
        hybrid_results=hybrid_train_results,
        metrics_df=metrics_df
    )
    report_generator.save_report(report)
    
    logger.info("=" * 60)
    logger.info("预测系统运行完成！")
    logger.info("=" * 60)
    
    print(f"\n预测结果已保存到: {config.hybrid.prediction_save_path}future_predictions.csv")
    print(f"模型已保存到: outputs/models/")
    print(f"图表已保存到: outputs/figures/")
    print(f"实验报告已保存到: {config.report.report_save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="股票收盘价预测系统")
    parser.add_argument(
        "--predict_days", 
        type=int, 
        default=30,
        help="未来预测天数（默认30天）"
    )
    args = parser.parse_args()
    
    main(args.predict_days)