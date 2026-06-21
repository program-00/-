import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

# 实验指标数据
metrics_data = [
    ("SARIMA", "2.2335", "3.6470", "3.10%", "0.9736", "50.59%", "94.11%", "0.0236"),
    ("LSTM", "2.2705", "3.6493", "4447.54%", "-0.0016", "50.15%", "47.13%", "0.9129"),
    ("SARIMA+LSTM", "2.2705", "3.6493", "3.16%", "0.9735", "50.44%", "93.81%", "0.0235")
]

# 创建表格
fig, ax = plt.subplots(figsize=(14, 4))
ax.axis('off')

# 创建表格
table = ax.table(
    cellText=metrics_data,
    colLabels=['模型', 'MAE', 'RMSE', 'MAPE', 'R^2', '方向准确率', '命中率', 'Theil U'],
    cellLoc='center',
    loc='center'
)

# 设置表格样式
table.set_fontsize(11)
table.scale(1.5, 1.8)

# 设置标题
plt.title('模型性能对比表', fontsize=16, fontweight='bold', pad=20)

# 保存图片
plt.savefig('outputs/figures/experiment_metrics_table.png', dpi=300, bbox_inches='tight')
print("实验指标表格已保存到: outputs/figures/experiment_metrics_table.png")
