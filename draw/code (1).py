import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# 数据
categories = [
    'Binding',
    'Catalytic Activity',
    'Transcription Regulation',
    'Transporter Activity',
    'Signal Transduction',
    'Structural Molecule',
    'Chaperone/Folding'
]
counts = [
    47657,  # Binding
    30258,  # Catalytic Activity
    5096,   # Transcription Regulation Activity
    4948,   # Transporter Activity
    3436,   # Molecular Transducer Activity
    2709,   # Structural Molecule Activity
    326     # Protein folding chaperone + RNA folding chaperone
]

# 创建DataFrame，方便Seaborn绘图
df = pd.DataFrame({
    'Functional Category': categories,
    'Protein Count': counts
})

# 按数量降序排序，使图形更美观
df = df.sort_values('Protein Count', ascending=False)

# 设置绘图风格
sns.set_theme(style="whitegrid")

# 创建图形和轴
plt.figure(figsize=(12, 8)) # 可以调整图形大小

# 使用Seaborn绘制柱状图
barplot = sns.barplot(x='Protein Count', y='Functional Category', data=df, palette="viridis")

# 在每个柱子旁边显示数值
for index, value in enumerate(df['Protein Count']):
    # 为了避免数值与柱子重叠，可以稍微调整文本位置
    # 这里我们根据数值大小来决定文本是放在柱子内部还是外部
    if value > max(counts) * 0.1 : # 如果数值较大，放在柱子内部靠右
         plt.text(value - max(counts)*0.05, index, f'{value:,}', color='white', ha="right", va="center", fontweight='bold')
    else: # 如果数值较小，放在柱子外部靠右
         plt.text(value + max(counts)*0.01, index, f'{value:,}', color='black', ha="left", va="center")


# 添加标题和标签
plt.title('Preliminary Distribution of Proteins across Major Molecular Function Categories (UniProt Reviewed)', fontsize=16)
plt.xlabel('Approximate Number of Proteins (with overlaps)', fontsize=14)
plt.ylabel('Functional Category', fontsize=14)

# 调整y轴标签的可读性（如果标签过长）
plt.yticks(fontsize=10)
plt.xticks(fontsize=10)

# 自动调整布局，防止标签重叠
plt.tight_layout()

# 显示图形
#plt.show()

# 如果你想保存图形
plt.savefig("draw/protein_function_distribution.png", dpi=300)