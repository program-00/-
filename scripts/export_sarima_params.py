import argparse
import pickle
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def export_sarima_params(model_path='outputs/models/sarima_model.pkl', output_path='outputs/predictions/sarima_params.csv'):
    """
    从SARIMA模型文件中提取参数和AIC/BIC信息并保存到CSV
    
    Args:
        model_path: SARIMA模型文件路径
        output_path: CSV输出文件路径
    """
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在 - {model_path}")
        print("请先运行 main.py 训练模型")
        return
    
    with open(model_path, 'rb') as f:
        data = pickle.load(f)
    
    results = data['results']
    best_params = data['best_params']
    
    params_data = {
        '参数类型': ['SARIMA阶数', '季节性阶数', 'AIC', 'BIC', '对数似然值', 'P值'],
        '参数值': [
            str(best_params['order']),
            str(best_params['seasonal_order']),
            f"{results.aic:.4f}",
            f"{results.bic:.4f}",
            f"{results.llf:.4f}",
            f"{results.pvalues.mean():.6f}"
        ]
    }
    
    params_df = pd.DataFrame(params_data)
    
    param_estimates = []
    for param_name, param_value in results.params.items():
        param_estimates.append({
            '参数类型': '参数估计值',
            '参数名称': param_name,
            '估计值': f"{param_value:.6f}",
            '标准误差': f"{results.bse.get(param_name, 'N/A'):.6f}" if results.bse.get(param_name) else 'N/A',
            'P值': f"{results.pvalues.get(param_name, 'N/A'):.6f}" if results.pvalues.get(param_name) else 'N/A'
        })
    
    estimates_df = pd.DataFrame(param_estimates)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8-sig') as f:
        f.write("# SARIMA模型参数汇总\n")
        f.write("# =========================================\n\n")
        
        f.write("【基本信息】\n")
        params_df.to_csv(f, index=False, encoding='utf-8-sig')
        f.write("\n")
        
        f.write("【参数估计详情】\n")
        estimates_df.to_csv(f, index=False, encoding='utf-8-sig')
    
    print(f"SARIMA参数已导出到: {output_path}")
    print("\n=== 参数摘要 ===")
    print(f"SARIMA阶数 (p,d,q): {best_params['order']}")
    print(f"季节性阶数 (P,D,Q,s): {best_params['seasonal_order']}")
    print(f"AIC: {results.aic:.4f}")
    print(f"BIC: {results.bic:.4f}")
    print(f"对数似然值: {results.llf:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="导出SARIMA模型参数到CSV")
    parser.add_argument('--model_path', type=str, default='outputs/models/sarima_model.pkl',
                        help='SARIMA模型文件路径')
    parser.add_argument('--output_path', type=str, default='outputs/predictions/sarima_params.csv',
                        help='CSV输出文件路径')
    args = parser.parse_args()
    
    export_sarima_params(args.model_path, args.output_path)