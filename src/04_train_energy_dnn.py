import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization, Dropout, Input
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------- CONFIGURATION ----------------
MODEL_DIR = "models"
DATA_PATH = "preprocessed_data/power_data.npy"
os.makedirs(MODEL_DIR, exist_ok=True)

EPOCHS = 150
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.2

# ---------------- LOAD BASE UTILIZATION DATA ----------------
data = np.load(DATA_PATH)
utilization = data[:, 0].reshape(-1, 1)
print(f"Loaded utilization data: {len(utilization)} samples")

# ---------------- SIMULATE GPU TYPES ----------------
# You can later replace this with actual GPU type mapping if available.
gpu_types = np.random.choice(["T4", "P100", "V100", "V100M32"], size=len(utilization))

# Define idle and peak power for each GPU type
gpu_specs = {
    "T4": (35, 70),
    "P100": (125, 250),
    "V100": (150, 250),
    "V100M32": (150, 250)
}

# Function to simulate realistic power curve with small random noise
def simulate_power(util, gpu):
    idle, peak = gpu_specs[gpu]
    # Small nonlinear behavior and noise
    util_clipped = np.clip(util, 0, 1)
    curve = idle + (peak - idle) * (util_clipped ** 1.2 + np.random.normal(0, 0.02))
    return np.clip(curve, idle, peak)

power = np.array([simulate_power(utilization[i, 0], gpu_types[i]) for i in range(len(utilization))]).reshape(-1, 1)

# ---------------- PREPROCESS INPUTS ----------------
scaler_U = MinMaxScaler()
scaler_P = MinMaxScaler()
U_scaled = scaler_U.fit_transform(utilization)
P_scaled = scaler_P.fit_transform(power)

# Encode GPU type
encoder = OneHotEncoder(sparse_output=False)
gpu_encoded = encoder.fit_transform(gpu_types.reshape(-1, 1))

# Combine features: utilization + GPU type one-hot
X = np.concatenate([U_scaled, gpu_encoded], axis=1)
y = P_scaled

print(f"Input shape: {X.shape}, Output shape: {y.shape}")
print(f"GPU encoding classes: {encoder.categories_[0]}")

# ---------------- BUILD MODEL ----------------
model = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),
    Dense(1, activation='linear')
])

optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
model.summary()

# ---------------- TRAIN ----------------
history = model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=VAL_SPLIT, verbose=1)

# ---------------- SAVE MODEL ----------------
model.save(os.path.join(MODEL_DIR, "power_model_unified.h5"))
print(f"Model saved to {os.path.join(MODEL_DIR, 'power_model_unified.h5')}")

# ---------------- EVALUATE ----------------
y_pred_scaled = model.predict(X)
y_pred = scaler_P.inverse_transform(y_pred_scaled)
y_true = scaler_P.inverse_transform(y)

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

print("\nEvaluation Metrics")
print(f"RMSE: {rmse:.4f} W")
print(f"MAE : {mae:.4f} W")
print(f"R2  : {r2:.4f}")