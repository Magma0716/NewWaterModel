import joblib
from tensorflow import keras

# ANN Test
scaler = joblib.load("ANN_Scaler.pkl")

model = keras.models.load_model("ANN.keras")

x_test_scaled = scaler.transform(x_test)

result = model.predict(x_test_scaled)