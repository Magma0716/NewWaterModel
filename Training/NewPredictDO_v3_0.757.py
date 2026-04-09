import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
from category_encoders import TargetEncoder
import joblib

# ===============================
# 1. 載入資料
# ===============================
df = pd.read_csv(r"C:\Users\a0919\OneDrive\桌面\專題\NewWaterModel\Data\NewPredictDO.csv")
df.replace('--', np.nan, inplace=True)

df['DO'] = pd.to_numeric(df['DO'], errors='coerce')
df = df.dropna(subset=['DO']).reset_index(drop=True)

# ===============================
# 2. 指定欄位
# ===============================
cheap = ['Temperature','PH','EC','Degree','RPI']
categorical = ['Level','Code']
expensive = ['BOD','COD','NH3-N','TP','Turbidity','TN']
target = 'DO'

# ===============================
# 3. train/test split
# ===============================
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# expensive features ( with imputation )
exp_imputer = SimpleImputer(strategy='median')
X_train_exp = pd.DataFrame(
    exp_imputer.fit_transform(train_df[expensive]), 
    columns=expensive,
)
X_test_exp = pd.DataFrame(
    exp_imputer.transform(test_df[expensive]), 
    columns=expensive
)

# cheap features
X_train_cheap = train_df[cheap + categorical].copy()
X_test_cheap = test_df[cheap + categorical].copy()
y_train = train_df[target].astype(float).values
y_test = test_df[target].astype(float).values

# ===============================
# 4. Target-encoding + 缺值填補
# ===============================
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')
)])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("target_enc", TargetEncoder())
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, cheap),
    ('cat', categorical_transformer, categorical)
])

X_train_cheap_processed = preprocessor.fit_transform(X_train_cheap, y_train)
X_test_cheap_processed = preprocessor.transform(X_test_cheap)

# ===============================
# 5. Stage 1 ( Multi-Output)
# ===============================

iter_imputer = IterativeImputer(
    estimator=ExtraTreesRegressor(
        n_estimators=400,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    max_iter=10,
    random_state=42
)

stage1_model = MultiOutputRegressor(iter_imputer)

stage1_oof = cross_val_predict(
    stage1_model,
    X_train_cheap_processed,
    X_train_exp.values,
    cv = KFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1
)

# Fit full model
stage1_model.fit(X_train_cheap_processed, X_train_exp.values)
joblib.dump(stage1_model, "stage1_multioutput_model.joblib")

# Predict test expensive features
stage1_test = stage1_model.predict(X_train_cheap_processed)

# Evaluate Stage 1 per feature
print("\nStage 1 OOF R2 per expensive feature:")
for i, col in enumerate(expensive):
    r2 = r2_score(X_train_exp[col].values, stage1_oof[:, i])
    print(f"  {col:10s}: R2 = {r2:.4f}")
'''
# 篩選有效 Stage1 特徵
keep_idx = [i for i, r in enumerate(r2_list) if r > 0.0]
if len(keep_idx) == 0:
    print("⚠️ 沒有有效 Stage1 特徵，使用 Cheap-only 模型")
    y_pred_stage2 = y_pred_cheap
else:
    stage1_oof = stage1_oof[:, keep_idx]
    stage1_test = stage1_test[:, keep_idx]
    keep_cols = [expensive[i] for i in keep_idx]
    print("✅ 保留 Stage1 特徵:", keep_cols)

    stage2_preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, cheap),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical)
    ])
    X_train_cheap_transformed = stage2_preprocessor.fit_transform(X_train_cheap)
    X_test_cheap_transformed = stage2_preprocessor.transform(X_test_cheap)

    if sparse.issparse(X_train_cheap_transformed):
        X_train_cheap_transformed = X_train_cheap_transformed.toarray()
        X_test_cheap_transformed = X_test_cheap_transformed.toarray()

    X_train_stage2 = np.hstack([X_train_cheap_transformed, stage1_oof])
    X_test_stage2 = np.hstack([X_test_cheap_transformed, stage1_test])

    # 控制過擬合
    # n_estimators=400, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1 (0.757)
    #
    stage2_model = RandomForestRegressor(n_estimators=400, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1)
    stage2_model.fit(X_train_stage2, y_train)
    y_pred_stage2 = stage2_model.predict(X_test_stage2)

    # 評估
    print("\n🔹 Two-stage 訓練集")
    y_train_pred_stage2 = stage2_model.predict(X_train_stage2)
    print("R2:", r2_score(y_train, y_train_pred_stage2))
    print("MAE:", mean_absolute_error(y_train, y_train_pred_stage2))
    print("RMSE:", np.sqrt(mean_squared_error(y_train, y_train_pred_stage2)))

    print("\n🔹 Two-stage 測試集")
    print("R2:", r2_score(y_test, y_pred_stage2))
    print("MAE:", mean_absolute_error(y_test, y_pred_stage2))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_stage2)))

# ===============================
# 7. Full-feature model
# ===============================
X_train_full = pd.concat([X_train_cheap, X_train_expensive], axis=1)
X_test_full = pd.concat([X_test_cheap, X_test_expensive], axis=1)
full_preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, cheap + expensive),
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical)
])
full_model = Pipeline(steps=[
    ('preprocessor', full_preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1))
])
full_model.fit(X_train_full, y_train)
y_pred_full = full_model.predict(X_test_full)
print("Full-feature R2:", r2_score(y_test, y_pred_full), "RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_full)))

# ===============================
# 8. 儲存模型（可選）
# ===============================
joblib.dump(stage1_models , "stage1_model.joblib")
joblib.dump(stage2_model, "stage2_model.joblib")
joblib.dump(stage2_preprocessor, "stage2_preprocessor.joblib")
joblib.dump(keep_cols, "stage1_keep_cols.joblib")

# joblib.dump(cheap_only_model, "cheap_only_model.joblib")
# joblib.dump(full_model, "full_feature_model.joblib")
# joblib.dump(exp_imputer, "exp_imputer.joblib")

print("✅ 模型已完成（過擬合控制版）")
'''

'''
Version 1
BOD: 0.439
COD: -0.135
NH3-N: 0.553
TP: -0.146
Turbidity: -0.091
TN: 0.073

Version 2
BOD: 0.507
COD: -0.142
NH3-N: 0.636
TP: -0.252
Turbidity: -0.058
TN: 0.062

Version 3
BOD       : R2 = 0.4976
COD       : R2 = -0.0706
NH3-N     : R2 = 0.6061
TP        : R2 = -0.0250
Turbidity : R2 = -0.0253
TN        : R2 = 0.1094
'''