import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow import keras
from tensorflow.keras import layers

# Nash Sutcliffe Efficiency (NSE)
def nse(y_true, y_pred):
    return 1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - np.mean(y_true))**2)

# =======================================
# load data
# =======================================
df = pd.read_csv(r".\Data\WQI_Calculated2.csv")

# =======================================
# prepare data
# =======================================

# According to the paper, these 6 were used:
# features = ["DO", "pH", "EC", "TDS", "Fe", "Cl"]
features = [
    "Temperature", "EC", "PH", "DO_titration", "DO",
    "BOD", "COD", "TSS", "Turbidity",
    "Ammonia", "Nitrite", "Nitrate",
    "TP", "TN", "E_coli"
]
target = 'WQI'

X = df[features].values
y = df[target].values

# --- Train/Validation/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.20, random_state=42
)

# --- Standardize (recommended in paper) ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# --- Build ANN Model (following paper) ---
model = keras.Sequential([
    layers.Dense(64, activation="relu", input_shape=(X_train.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dense(1)  # OUTPUT = WQI
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

# --- Early stopping (paper’s best epoch ≈ 125) ---
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=30,   # stops if no improvement for 30 epochs
    restore_best_weights=True
)

# --- Train ---
history = model.fit(
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=300,        # allow enough range so ES stops at best early epoch
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# --- Predict ---
y_pred = model.predict(X_test_scaled).flatten()

# --- Evaluation ---
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
nse_value = nse(y_test, y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"R²:   {r2:.4f}")
print(f"NSE:  {nse_value:.4f}")