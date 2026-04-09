import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

# === 讀取資料 ===
df = pd.read_csv(r"C:\Users\a0919\OneDrive\桌面\專題\NewWaterModel\Data\WQI_Calculated2.csv")

# 填補缺失值
imputer = SimpleImputer(strategy='mean')
df[df.columns] = imputer.fit_transform(df)

# === 階段 1 ===
# 用4個感測特徵預測11個水質參數
X_stage1 = df[['Temperature', 'EC', 'PH', 'DO']]
y_stage1 = df[['DO_titration', 'BOD', 'COD', 'TSS', 'Turbidity',
               'Ammonia', 'Nitrite', 'Nitrate', 'TP', 'TN', 'E_coli']]

X1_train, X1_test, y1_train, y1_test = train_test_split(X_stage1, y_stage1, test_size=0.2, random_state=42)

# GridSearch 參數設定
param_grid = {
    'n_estimators': [50],
    'max_depth': [6],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

# 使用 GridSearchCV 找最佳參數
base_rf = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(base_rf, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X1_train, y1_train)

print("Stage 1 最佳參數:", grid_search.best_params_)

# 用最佳參數訓練 MultiOutput 模型
best_rf_stage1 = grid_search.best_estimator_
stage1_model = MultiOutputRegressor(best_rf_stage1)
stage1_model.fit(X1_train, y1_train)

# 預測
y1_pred = stage1_model.predict(X1_test)
r2_stage1 = np.mean([r2_score(y1_test.iloc[:, i], y1_pred[:, i]) for i in range(y1_test.shape[1])])
print("Stage 1 平均 R²:", round(r2_stage1, 4))

# === 階段 2 ===
X_stage2 = pd.concat([df[['Temperature', 'EC', 'PH', 'DO']], y_stage1], axis=1)
y_stage2 = df['WQI']

X2_train, X2_test, y2_train, y2_test = train_test_split(X_stage2, y_stage2, test_size=0.2, random_state=42)

# 同樣做 GridSearch
grid_search2 = GridSearchCV(base_rf, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search2.fit(X2_train, y2_train)

print("\nStage 2 最佳參數:", grid_search2.best_params_)

stage2_model = grid_search2.best_estimator_
stage2_model.fit(X2_train, y2_train)

# 評估
y2_pred = stage2_model.predict(X2_test)
r2 = r2_score(y2_test, y2_pred)
mae = mean_absolute_error(y2_test, y2_pred)
rmse = mean_squared_error(y2_test, y2_pred) ** 0.5

print("\n=== 階段 2 表現 ===")
print("R²:", round(r2, 4))
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))

# 儲存模型
joblib.dump(stage1_model, 'stage1_WQImodel2.joblib')
joblib.dump(stage2_model, 'stage2_WQImodel2.joblib')

'''
=== 階段 2 表現 ===
R²: 0.9865
MAE: 1.2619
RMSE: 2.6747
'''