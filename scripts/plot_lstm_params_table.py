import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

# LSTM超参数数据
params = [
    ("网络层数", "2"),
    ("第一层神经元数", "256"),
    ("第二层神经元数", "256"),
    ("Dropout率", "0.4"),
    ("学习率", "0.0069"),
    ("批处理大小", "16"),
    ("优化器", "Adam"),
    ("时间窗口", "30"),
    ("训练轮数", "100"),
    ("验证集比例", "0.2")
]

# 创建表格
fig, ax = plt.subplots(figsize=(8, 5))
ax.axis('off')

# 创建表格
table = ax.table(
    cellText=[[p[0], p[1]] for p in params],
    colLabels=['超参数', '最优值'],
    cellLoc='center',
    loc='center'
)

# 设置表格样式
table.set_fontsize(12)
table.scale(1.2, 1.5)

# 设置标题
plt.title('LSTM超参数最优配置', fontsize=16, fontweight='bold', pad=20)

# 保存图片
plt.savefig('outputs/figures/lstm_params_table.png', dpi=300, bbox_inches='tight')
print("LSTM超参数表格已保存到: outputs/figures/lstm_params_table.png")
