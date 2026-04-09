import pandas as pd
import matplotlib.pyplot as plt

# 讀取你的 WQI 資料
df = pd.read_csv(r"C:\Users\a0919\OneDrive\桌面\專題\NewWaterModel\Data\WQI_Calculated2.csv")

# 假設欄位名稱為 "WQI"（若不同可自行修改）
scores = df["WQI"]

# 分級區間與對應顏色
bins = [0, 44, 64, 79, 94, 100]
labels = ['惡劣', '糟糕', '中等', '良好', '優良']
colors = ['#ff4757', '#ff6b81', '#ffa502', '#2ed573', '#1e90ff']

# 依分數分組
df['Level'] = pd.cut(scores, bins=bins, labels=labels, include_lowest=True)

# 統計各等級數量
level_counts = df['Level'].value_counts().reindex(labels)

# 畫圓餅圖
plt.figure(figsize=(6,6))
plt.pie(
    level_counts,
    labels=labels,
    colors=colors,
    #autopct='%1.1f%%',
    startangle=90,
    textprops={'fontsize': 12}
)
plt.title("WQI 水質等級分布", fontsize=16)
plt.tight_layout()
plt.show()
