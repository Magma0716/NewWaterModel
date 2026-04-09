import json, os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
import joblib
import matplotlib.pyplot as plt

# ---------- 1. 讀入引數 ----------
# 使用 raw string 避免跳脫字元問題
data_path = r"C:\Users\a0919\OneDrive\桌面\專題\NewWaterModel\Data\WQI_Score.csv"
output_dir = r"C:\Users\a0919\OneDrive\桌面\專題\NewWaterModel\Data"

# 確保輸出資料夾存在
os.makedirs(output_dir, exist_ok=True)

# ---------- 2. 內建示例指導值 (請以你當地/場域指導值取代) ----------
# 日月潭水質正常範圍
default_guidelines = {
  "Free Residual Chlorine": [0.2, 1.0],
  "Turbidity": 2,
  "Color": 5,
  "Odor": 3,
  "pH": [6.0, 8.5],
  "Chloride": 250,
  "Sulfate": 250,
  "Fluoride": 0.8,
  "Ammonia": 0.1,
  "Nitrite": 0.1,
  "Nitrate": 10,
  "TDS": 500,
  "Hardness": 300,
  "Iron": 0.3,
  "Manganese": 0.05,
  "E_coli": 6,
  "Aluminum": 0.2,
  "Lead": 0.01,
  "Selenium": 0.01,
  "Arsenic": 0.01,
  "Mercury": 0.001,
  "Zinc": 5,
  "Copper": 1,
  "Chromium": 0.05,
  "Nickel": 0.02,
  "Cadmium": 0.005,
  "Barium": 2,
  "Antimony": 0.01,
  "Anionic Surfactant": 0.5,
  "Total Trihalomethanes": 0.08,
  "Haloacetic acids": 0.06
}

# 將指導值輸出成 JSON（方便你日後修改）
guideline_path = os.path.join(output_dir, 'guidelines_used.json')
with open(guideline_path, 'w', encoding='utf-8') as f:
    json.dump(default_guidelines, f, ensure_ascii=False, indent=2)
print(f"✅ 已載入預設指導值(並輸出到 {guideline_path})")

guidelines = default_guidelines

# ---------- 3. 讀入資料 ----------
df = pd.read_csv(data_path)
print("資料筆數:", len(df))
print("欄位名稱：", df.columns.tolist())

# 清 ND > <
def clean_numeric(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return value
    s = str(value).strip().upper()
    if s in ["ND", "N.D.", "-", "NA", "N/A", ""]:
        return np.nan
    # 小於符號 → 取數值的一半（代表低於偵測限）
    if s.startswith("<"):
        try:
            num = float(s[1:])
            return num / 2.0
        except:
            return np.nan
    # 大於符號 → 取該數值（保守估計）
    if s.startswith(">"):
        try:
            num = float(s[1:])
            return num
        except:
            return np.nan
    # 其他數值正常轉換
    try:
        return float(s)
    except:
        return np.nan

print("🔍 已自動清理 ND / < / > 等符號並轉為數值")
df = df.applymap(clean_numeric)

print("🔍 轉換後 NaN 統計：")
print(df.isna().sum())

'''
colmap = {
    "水溫": "Temperature",
    "導電度": "EC",
    "酸鹼值": "pH",
    "溶氧(滴定法)": "DO_titration",
    "溶氧(電極法)": "DO",
    "生化需氧量": "BOD",
    "化學需氧量": "COD",
    "懸浮固體": "TSS",
    "濁度": "Turbidity",
    "氨氮": "Ammonia",
    "亞硝酸鹽氮": "Nitrite",
    "硝酸鹽氮": "Nitrate",
    "總磷": "TP",
    "總氮": "TN",
    "大腸桿菌群": "E_coli"
}
'''

# ---------- 4. CCME WQI 計算函式 (依手冊的 F1,F2,F3) ----------
def parameter_exceeds(value, param, guidelines):
    if param not in guidelines:
        return False, 0.0
    gv = guidelines[param]
    if isinstance(gv, list) and len(gv) == 2:
        low, high = gv
        if pd.isna(value): return False, 0.0
        if value < low:
            return True, (low - value) / (abs(low) if low != 0 else 1.0)
        if value > high:
            return True, (value - high) / (abs(high) if high != 0 else 1.0)
        return False, 0.0
    else:
        if pd.isna(value): return False, 0.0
        name = param.lower()
        if 'do' in name or 'dissolved' in name:
            if value < gv:
                return True, (gv - value) / (gv if gv != 0 else 1.0)
            return False, 0.0
        else:
            if value > gv:
                return True, (value - gv) / (gv if gv != 0 else 1.0)
            return False, 0.0

def compute_ccme_wqi_dataset(df, params, guidelines):
    df = df.dropna(subset=params, how='all')
    results = []
    for _, row in df.iterrows():
        exceed_count = 0
        sum_amplitude = 0.0
        n_exceed_tests = 0
        for p in params:
            val = row.get(p, np.nan)
            ex, amp = parameter_exceeds(val, p, guidelines)
            if ex:
                exceed_count += 1
                sum_amplitude += amp
                n_exceed_tests += 1
        valid_params = [p for p in params if not pd.isna(row.get(p))]
        F1 = (exceed_count / len(valid_params)) * 100.0 if valid_params else 0.0
        F2 = F1
        normalized_amplitude = sum_amplitude / len(valid_params) if n_exceed_tests > 0 else 0.0
        F3 = normalized_amplitude / (0.01 * normalized_amplitude + 0.01) if normalized_amplitude > 0 else 0.0
        WQI = 100 - (np.sqrt(F1**2 + F2**2 + F3**2) / 1.732)
        results.append({
            'F1': round(F1, 2),
            'F2': round(F2, 2),
            'F3': round(F3, 2),
            'WQI': round(max(0, min(100, WQI)), 2)
        })
    res_df = pd.DataFrame(results, index=df.index)
    out = pd.concat([df.reset_index(drop=True), res_df.reset_index(drop=True)], axis=1)
    return out

# ---------- 5. 選參數與計算 WQI ----------
# 推薦核心參數 (你可以修改)
params_for_wqi = [
    'DO','PH','Temperature','Ammonia',
    'Nitrite','Nitrate','TP','BOD','TSS'
]
# 僅保留 dataset 有的參數
params_for_wqi = [p for p in params_for_wqi if p in df.columns]
print("計算 WQI 所使用參數:", params_for_wqi)

wqi_df = compute_ccme_wqi_dataset(df, params_for_wqi, guidelines)
wqi_df = wqi_df.round(2)
output_csv = os.path.join(output_dir, 'wqi_calculated2.csv')
wqi_df.to_csv(output_csv, index=False)
print(f"✅ WQI 計算完成，結果已輸出至：{output_csv}")
'''
# ---------- 6. 建模：用 T, EC, pH, DO 傳統特徵去預測 WQI ----------
# 選特徵（假設欄名已改）
feature_cols = []
for c in ['Temperature','Conductivity','pH','DO']:
    if c in wqi_df.columns:
        feature_cols.append(c)
print("feature cols:", feature_cols)

# 去除含缺值太多的樣本
model_df = wqi_df[feature_cols + ['WQI']].dropna()
X = model_df[feature_cols].values
y = model_df['WQI'].values

# 時序切分或隨機切分（如果有時間欄位 prefer 時序切分）
if '採樣日期' in df.columns or '採樣日期' in wqi_df.columns:
    # 若有時間資訊，sort by it then split sequentially
    if '採樣日期' in wqi_df.columns:
        wqi_df['采樣時間_sort'] = pd.to_datetime(wqi_df['採樣日期'], errors='coerce')
        model_df = wqi_df.sort_values('采樣時間_sort')[feature_cols + ['WQI']].dropna()
        X = model_df[feature_cols].values
        y = model_df['WQI'].values

# 簡單 train/test split（時間序列情況下保留最後 20% 作測試）
n = len(X)
test_size = max(1, int(0.2 * n))
X_train, X_test = X[:-test_size], X[-test_size:]
y_train, y_test = y[:-test_size], y[-test_size:]

print("訓練筆數:", len(X_train), " 測試筆數:", len(X_test))

rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

# 指標
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
print(f"Test R2={r2:.3f}, RMSE={rmse:.3f}, MAE={mae:.3f}")

# permutation importance
perm = permutation_importance(rf, X_test, y_test, n_repeats=20, random_state=42)
imp_df = pd.DataFrame({
    'feature': feature_cols,
    'importance_mean': perm.importances_mean,
    'importance_std': perm.importances_std
}).sort_values('importance_mean', ascending=False)
imp_df.to_csv(os.path.join(output_dir,'feature_importance.csv'), index=False)

# 儲存模型
joblib.dump(rf, os.path.join(output_dir,'rf_wqi_model.joblib'))

# ---------- 7. 輸出預測結果與圖 ----------
out_df = model_df.copy()
out_df['WQI_pred'] = np.nan
out_df.iloc[-len(y_test):, out_df.columns.get_loc('WQI_pred')] = y_pred
out_df.to_csv(os.path.join(output_dir,'wqi_model_predictions.csv'), index=False)

# 畫圖：真實 vs 預測
plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred)
plt.xlabel('WQI true')
plt.ylabel('WQI pred')
plt.title(f'RF WQI: R2={r2:.3f}, RMSE={rmse:.3f}')
plt.savefig(os.path.join(output_dir,'wqi_pred_scatter.png'), dpi=200)
plt.close()

print("結果儲存在:", output_dir)
'''