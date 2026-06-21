import argparse
import json
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def export_lstm_params(best_params_path='outputs/models/best_lstm_params.json', 
                       config_path='config/config.py',
                       output_path='outputs/predictions/lstm_params.csv'):
    """
    导出LSTM模型的超参数到CSV
    
    Args:
        best_params_path: 调优后的最佳参数文件路径
        config_path: 配置文件路径
        output_path: CSV输出文件路径
    """
    params_data = []
    
    if os.path.exists(best_params_path):
        with open(best_params_path, 'r', encoding='utf-8') as f:
            best_params = json.load(f)
        
        params_data.append({'参数类型': '调优参数', '参数名称': '网络层数', '参数值': best_params.get('num_layers', 'N/A')})
        params_data.append({'参数类型': '调优参数', '参数名称': '每层神经元数', '参数值': best_params.get('layer_units', 'N/A')})
        params_data.append({'参数类型': '调优参数', '参数名称': 'Dropout率', '参数值': best_params.get('dropout_rate', 'N/A')})
        params_data.append({'参数类型': '调优参数', '参数名称': '学习率', '参数值': best_params.get('learning_rate', 'N/A')})
        params_data.append({'参数类型': '调优参数', '参数名称': '优化器', '参数值': best_params.get('optimizer', 'N/A')})
        params_data.append({'参数类型': '调优参数', '参数名称': '使用GRU', '参数值': best_params.get('use_gru', 'N/A')})
        params_data.append({'参数类型': '调优参数', '参数名称': '批处理大小', '参数值': best_params.get('batch_size', 'N/A')})
    else:
        params_data.append({'参数类型': '调优参数', '参数名称': '状态', '参数值': '未进行超参数调优'})
    
    params_data.append({'参数类型': '配置参数', '参数名称': '时间窗口大小', '参数值': 30})
    params_data.append({'参数类型': '配置参数', '参数名称': '训练轮数', '参数值': 100})
    params_data.append({'参数类型': '配置参数', '参数名称': '验证集比例', '参数值': 0.2})
    
    params_df = pd.DataFrame(params_data)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8-sig') as f:
        f.write("# LSTM模型超参数汇总\n")
        f.write("# =========================================\n\n")
        params_df.to_csv(f, index=False, encoding='utf-8-sig')
    
    print(f"LSTM超参数已导出到: {output_path}")
    print("\n=== 参数摘要 ===")
    
    if os.path.exists(best_params_path):
        print(f"网络层数: {best_params.get('num_layers', 'N/A')}")
        print(f"每层神经元数: {best_params.get('layer_units', 'N/A')}")
        print(f"Dropout率: {best_params.get('dropout_rate', 'N/A')}")
        print(f"学习率: {best_params.get('learning_rate', 'N/A')}")
        print(f"优化器: {best_params.get('optimizer', 'N/A')}")
        print(f"使用GRU: {best_params.get('use_gru', 'N/A')}")
        print(f"批处理大小: {best_params.get('batch_size', 'N/A')}")
    else:
        print("注意: 尚未进行超参数调优，请运行 scripts/tune_lstm_hyperparameters.py")
        print("当前使用默认配置:")
        print("  时间窗口大小: 30")
        print("  训练轮数: 100")
        print("  验证集比例: 0.2")
        print("  默认网络结构: 2层LSTM(64, 32)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="导出LSTM模型超参数到CSV")
    parser.add_argument('--best_params_path', type=str, default='outputs/models/best_lstm_params.json',
                        help='调优参数文件路径')
    parser.add_argument('--config_path', type=str, default='config/config.py',
                        help='配置文件路径')
    parser.add_argument('--output_path', type=str, default='outputs/predictions/lstm_params.csv',
                        help='CSV输出文件路径')
    args = parser.parse_args()
    
    export_lstm_params(args.best_params_path, args.config_path, args.output_path)