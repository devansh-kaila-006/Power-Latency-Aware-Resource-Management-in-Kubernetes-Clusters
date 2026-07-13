import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# ---------------- CONFIG ----------------
DATA_PATH = "data"
OUT_PATH = "preprocessed_data"
os.makedirs(OUT_PATH, exist_ok=True)

# ---------------- HELPERS ----------------
def to_datetime_safe(series):
    if series.dropna().empty:
        return pd.Series([], dtype="datetime64[ns]")
    s = series.copy()
    if pd.api.types.is_numeric_dtype(s):
        med = s.median()
        unit = "ms" if med > 1e12 else "s"
        return pd.to_datetime(s, unit=unit, errors="coerce")
    return pd.to_datetime(s, errors="coerce")

def normalize(df, cols):
    scaler = MinMaxScaler()
    df[cols] = scaler.fit_transform(df[cols])
    return df, scaler

# ---------------- LOAD ----------------
csv_files = glob.glob(os.path.join(DATA_PATH, "*.csv"))
datasets = {Path(f).stem: pd.read_csv(f, low_memory=False) for f in csv_files}
print(f"Loaded {len(datasets)} CSV files.")

# =====================================================================
# LSTM – Utilization Prediction
# =====================================================================
pod_files = [n for n, df in datasets.items() if {'cpu_milli', 'memory_mib', 'creation_time'}.issubset(df.columns)]
if pod_files:
    lstm_dfs = []
    for name in pod_files:
        df = datasets[name].copy()
        df['creation_time'] = to_datetime_safe(df['creation_time'])
        df = df.sort_values('creation_time')
        # Normalize per file to avoid bias
        df['cpu_norm'] = df['cpu_milli'] / df['cpu_milli'].max()
        df['mem_norm'] = df['memory_mib'] / df['memory_mib'].max()
        if 'gpu_milli' in df.columns:
            df['gpu_norm'] = df['gpu_milli'] / df['gpu_milli'].max()
        lstm_dfs.append(df[['creation_time', 'cpu_norm', 'mem_norm'] + (['gpu_norm'] if 'gpu_milli' in df.columns else [])])

    lstm_df = pd.concat(lstm_dfs).sort_values('creation_time')
    # Resample hourly to get uniform time series
    lstm_df = lstm_df.set_index('creation_time').resample('1h').mean().interpolate()
    X, y = [], []
    window = 12
    vals = lstm_df.values
    for i in range(len(vals) - window):
        X.append(vals[i:i + window])
        y.append(vals[i + window])
    np.save(os.path.join(OUT_PATH, "lstm_inputs.npy"), np.array(X))
    np.save(os.path.join(OUT_PATH, "lstm_targets.npy"), np.array(y))
    print(f"LSTM data saved - {len(X)} samples")

# =====================================================================
# Polynomial Function – Power Mapping
# =====================================================================
node_file = next((n for n in datasets if "gpu_node" in n), None)
if node_file:
    df = datasets[node_file].copy()
    df = df.dropna(subset=['gpu'])
    # If utilization data not present, simulate (for mapping demonstration)
    df['utilization'] = np.random.uniform(0.1, 0.9, len(df))
    
    # Assign approximate model-based idle/peak power
    model_power = {
    "T4":     (30, 70),   # your 35/70 is fine too
    "P100":   (80, 250),  # 250 W PCIe; SXM can be ~300 W
    "V100":   (80, 250),  # 250 W PCIe; SXM ~300 W
    "V100M32":(90, 300),  # 32GB SXM ~300 W; some configs up to ~350 W
    }

    def estimate_power(row):
        for key, (idle, peak) in model_power.items():
            if key.lower() in str(row.get('model', '')).lower():
                return idle + (peak - idle) * row['utilization']
        return 100 + 150 * row['utilization']
    df['power'] = df.apply(estimate_power, axis=1)
    np.save(os.path.join(OUT_PATH, "power_data.npy"), df[['utilization', 'power']].values)
    print(f"Power mapping data saved - {len(df)} samples")

# =====================================================================
# Latency Prediction
# =====================================================================
lat_files = [n for n in datasets if 'default' in n or 'gpuspec' in n or 'multigpu' in n]
if lat_files:
    rf_dfs = []
    for name in lat_files:
        df = datasets[name].copy()
        if not {'creation_time', 'scheduled_time'}.issubset(df.columns):
            continue
        df['creation_time'] = to_datetime_safe(df['creation_time'])
        df['scheduled_time'] = to_datetime_safe(df['scheduled_time'])
        df['latency'] = (df['scheduled_time'] - df['creation_time']).dt.total_seconds()
        df = df.dropna(subset=['latency'])
        # keep only positive latency
        df = df[df['latency'] >= 0]
        features = ['cpu_milli', 'memory_mib']
        if 'num_gpu' in df.columns: features.append('num_gpu')
        if 'gpu_milli' in df.columns: features.append('gpu_milli')
        df = df.dropna(subset=features)
        df, _ = normalize(df, features)
        rf_dfs.append(df[features + ['latency']])

    rf_df = pd.concat(rf_dfs)
    np.save(os.path.join(OUT_PATH, "latency_features.npy"), rf_df[features].values)
    np.save(os.path.join(OUT_PATH, "latency_targets.npy"), rf_df['latency'].values)
    print(f"Latency model data saved - {rf_df.shape[0]} samples")

# =====================================================================
# RL Policy – State Space Combination
# =====================================================================
try:
    lstm = np.load(os.path.join(OUT_PATH, "lstm_targets.npy"))
    power = np.load(os.path.join(OUT_PATH, "power_data.npy"))
    latency = np.load(os.path.join(OUT_PATH, "latency_targets.npy"))
    m = min(len(lstm), len(power), len(latency))
    state_space = np.concatenate([
        lstm[-m:], 
        power[-m:, :1],
        latency[-m:].reshape(-1, 1)
    ], axis=1)
    np.save(os.path.join(OUT_PATH, "rl_state_space.npy"), state_space)
    print(f"RL state space saved - shape {state_space.shape}")
except Exception as e:
    print(f"RL preprocessing skipped (missing inputs): {e}")

print(f"\nAll preprocessing complete. Files saved in '{OUT_PATH}'")