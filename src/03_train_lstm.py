import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------- CONFIG ----------------
DATA_PATH = "preprocessed_data"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

EPOCHS = 50
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
LEARNING_RATE = 1e-3

# ---------------- LOAD DATA ----------------
X = np.load(os.path.join(DATA_PATH, "lstm_inputs.npy"))
y = np.load(os.path.join(DATA_PATH, "lstm_targets.npy"))

print(f"Loaded data - X: {X.shape}, y: {y.shape}")

# ---------------- BUILD MODEL ----------------
time_steps = X.shape[1]
n_features = X.shape[2]
output_dim = y.shape[1] if y.ndim > 1 else 1

model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(time_steps, n_features)),
    BatchNormalization(),
    Dropout(0.2),

    LSTM(128, return_sequences=True, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    LSTM(128, return_sequences=False, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    # Dense head
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(output_dim, activation='linear')
])

optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
model.summary()

# ---------------- TRAIN ----------------
history = model.fit(
    X, y,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=VALIDATION_SPLIT
)

# ---------------- SAVE MODEL ----------------
model_save_path = os.path.join(MODEL_DIR, "lstm_model.h5")
model.save(model_save_path)
print(f"\nModel trained and saved as '{model_save_path}'")

# ---------------- EVALUATE ----------------
y_pred = model.predict(X)
rmse = np.sqrt(mean_squared_error(y, y_pred))
mae = mean_absolute_error(y, y_pred)
r2 = r2_score(y, y_pred)

print("\nEvaluation Metrics")
print(f"RMSE: {rmse:.6f}")
print(f"MAE : {mae:.6f}")
print(f"R2  : {r2:.6f}")