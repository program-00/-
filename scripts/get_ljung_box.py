import pickle
from statsmodels.stats.diagnostic import acorr_ljungbox
import numpy as np

with open('outputs/models/sarima_model.pkl', 'rb') as f:
    data = pickle.load(f)

results = data['results']
residuals = results.resid.dropna()

lb_result = acorr_ljungbox(residuals, lags=20, return_df=True)

print('=' * 50)
print('Ljung-Box 检验结果')
print('=' * 50)
is_white_noise = np.all(lb_result['lb_pvalue'].values > 0.05)
print(f'序列是否为白噪声: {"是" if is_white_noise else "否"}')
print()
print('滞后阶数 | Ljung-Box统计量 | p值')
print('-' * 45)
for i in range(20):
    print(f'{i+1:^8} | {lb_result["lb_stat"].iloc[i]:^16.4f} | {lb_result["lb_pvalue"].iloc[i]:.4f}')
