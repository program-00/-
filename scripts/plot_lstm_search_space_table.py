import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

# 超参数搜索范围数据
params = [
    ("网络层数", "{1, 2, 3}", "LSTM层的数量"),
    ("每层神经元数", "{32, 64, 128, 256}", "每层LSTM单元的数量"),
    ("Dropout率", "[0.1, 0.5]", "正则化比例"),
    ("学习率", "[0.0001, 0.01]", "Adam优化器学习率"),
    ("批处理大小", "{16, 32, 64}", "每批次训练样本数"),
    ("优化器类型", "{Adam, RMSprop}", "梯度下降优化器")
]

# 创建表格
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')

# 创建表格
table = ax.table(
    cellText=[[p[0], p[1], p[2]] for p in params],
    colLabels=['超参数', '搜索范围', '说明'],
    cellLoc='center',
    loc='center'
)

# 设置表格样式
table.set_fontsize(12)
table.scale(1.5, 1.8)

# 设置标题
plt.title('LSTM超参数搜索范围', fontsize=16, fontweight='bold', pad=20)

# 保存图片
plt.savefig('outputs/figures/lstm_search_space_table.png', dpi=300, bbox_inches='tight')
print("LSTM超参数搜索范围表格已保存到: outputs/figures/lstm_search_space_table.png")
