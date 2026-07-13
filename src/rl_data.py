import os
import numpy as np
import tensorflow as tf
import joblib
import json

# =====================================================================
# CONFIGURATION
# =====================================================================
DATA_DIR = "preprocessed_data"
OUT_DIR = "rl_data"
os.makedirs(OUT_DIR, exist_ok=True)

LSTM_PATH = "models/lstm_model.h5"
POWER_PATH = "models/power_model_unified.h5"
LAT_CLASSIFIER_PATH = "models/latency_xgb_classifier.pkl"
LAT_SCALER_PATH = "models/latency_scaler.pkl"
THRESH_PATH = "models/latency_class_thresholds.json"
LSTM_INPUT_FILE = os.path.join(DATA_DIR, "lstm_inputs.npy")

OUT_PATH = os.path.join(OUT_DIR, "rl_state_space.npy")

# =====================================================================
# LOAD MODELS
# =====================================================================
print("Loading trained models...")
lstm_model = tf.keras.models.load_model(LSTM_PATH, compile=False)
power_model = tf.keras.models.load_model(POWER_PATH, compile=False)
latency_model = joblib.load(LAT_CLASSIFIER_PATH)

latency_scaler = None
if os.path.exists(LAT_SCALER_PATH):
    latency_scaler = joblib.load(LAT_SCALER_PATH)
    print("Latency feature scaler loaded successfully.")
else:
    print("WARNING: Latency scaler not found — proceeding without feature normalization.")

# Load percentile thresholds
if os.path.exists(THRESH_PATH):
    with open(THRESH_PATH, "r") as f:
        thresholds = json.load(f)
    p30, p70 = thresholds["p30"], thresholds["p70"]
    print(f"Latency class thresholds loaded: p30={p30:.2f}, p70={p70:.2f}")
else:
    print("WARNING: Latency thresholds not found — using default [10, 100].")
    p30, p70 = 10.0, 100.0

print("All models loaded successfully.\n")

# =====================================================================
# LOAD LSTM INPUT DATA
# =====================================================================
if not os.path.exists(LSTM_INPUT_FILE):
    raise FileNotFoundError("Missing LSTM input data — run preprocessing first.")

lstm_inputs = np.load(LSTM_INPUT_FILE)
print(f"Loaded LSTM inputs: {lstm_inputs.shape}\n")

# =====================================================================
# GENERATE RL STATE SPACE
# =====================================================================
records = []
n_samples = len(lstm_inputs)
print(f"Generating RL state space for {n_samples} samples...\n")

for i in range(n_samples):
    # ------------------------------------------------------------
    # 1. Predict utilization (multi-feature output)
    # ------------------------------------------------------------
    util_pred = lstm_model.predict(lstm_inputs[i][np.newaxis, :, :], verbose=0)[0]
    util_pred = util_pred.flatten()

    # ------------------------------------------------------------
    # 2. Predict power using utilization
    # ------------------------------------------------------------
    expected_power_inputs = power_model.input_shape[-1]
    if len(util_pred) < expected_power_inputs:
        util_padded = np.pad(util_pred, (0, expected_power_inputs - len(util_pred)))
    else:
        util_padded = util_pred[:expected_power_inputs]

    util_padded = np.clip(util_padded, 0, 1)
    power_pred_scaled = power_model.predict(util_padded.reshape(1, -1), verbose=0)[0][0]
    power_pred = 35 + power_pred_scaled * (250 - 35)  # reverse MinMax scaling

    # ------------------------------------------------------------
    # 3. Predict latency class (XGBoost classifier)
    # ------------------------------------------------------------
    lat_input = np.concatenate([util_pred, [power_pred]])
    expected_lat_inputs = latency_model.n_features_in_

    if len(lat_input) < expected_lat_inputs:
        lat_padded = np.pad(lat_input, (0, expected_lat_inputs - len(lat_input)))
    else:
        lat_padded = lat_input[:expected_lat_inputs]

    if latency_scaler is not None:
        lat_scaled = latency_scaler.transform(lat_padded.reshape(1, -1))
    else:
        lat_scaled = lat_padded.reshape(1, -1)

    # Predict class probabilities and final label
    y_proba = latency_model.predict_proba(lat_scaled)[0]
    latency_class = int(np.argmax(y_proba))  # 0=Low, 1=Medium, 2=High

    # ------------------------------------------------------------
    # 4. Combine into RL state record
    # ------------------------------------------------------------
    record = np.concatenate([util_pred, [power_pred, latency_class]])
    records.append(record)

rl_state_space = np.array(records)
print(f"Generated RL state space shape: {rl_state_space.shape}\n")

# =====================================================================
# SAVE OUTPUT
# =====================================================================
np.save(OUT_PATH, rl_state_space)
print(f"RL state space saved successfully at: {OUT_PATH}")

# =====================================================================
# SUMMARY
# =====================================================================
class_counts = np.bincount(rl_state_space[:, -1].astype(int))
print("\n=== Latency Class Summary (Predicted) ===")
print(f"Low (<p30):   {class_counts[0]} samples")
print(f"Medium (<p70): {class_counts[1]} samples")
print(f"High (>=p70): {class_counts[2]} samples")
print(f"Total: {rl_state_space.shape[0]} samples")