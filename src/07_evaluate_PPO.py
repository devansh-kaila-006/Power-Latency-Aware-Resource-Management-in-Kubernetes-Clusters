import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym

# ==============================================================
# CONFIGURATION
# ==============================================================
DATA_PATH = "rl_data/rl_state_space.npy"
MODEL_DIR = "models/ppo"
MODEL_PATH = os.path.join(MODEL_DIR, "ppo_cloud_power_high_efficiency.zip")
VECNORM_PATH = os.path.join(MODEL_DIR, "vecnormalize.pkl")
OUTPUT_FIG_DIR = os.path.join(MODEL_DIR, "evaluation_plots")
OUTPUT_CSV = os.path.join(MODEL_DIR, "evaluation_metrics.csv")
os.makedirs(OUTPUT_FIG_DIR, exist_ok=True)

# ==============================================================
# SLA Utility
# ==============================================================
def compute_adaptive_sla(latency_column):
    unique_vals = np.unique(latency_column)
    if np.all(np.isin(unique_vals, [0, 1, 2])):
        print("Detected categorical latency. SLA <= 1 (Low/Medium acceptable)\n")
        return 1
    else:
        p90 = np.percentile(latency_column, 90)
        print(f"Detected continuous latency. Using 90th percentile SLA = {p90:.2f}\n")
        return float(p90)

# ==============================================================
# Dummy Environment for VecNormalize
# ==============================================================
class DummyEnv(gym.Env):
    def __init__(self, obs_dim):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf,
                                                shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}
    def step(self, action):
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}

# ==============================================================
# Model & Data Loading
# ==============================================================
print("Loading model and data...")
model = PPO.load(MODEL_PATH)
data = np.load(DATA_PATH).astype(np.float32)
obs_dim = (data.shape[1] - 1) + 3

vec_env = DummyVecEnv([lambda: DummyEnv(obs_dim)])
vec_norm = VecNormalize.load(VECNORM_PATH, venv=vec_env) if os.path.exists(VECNORM_PATH) else None
if vec_norm:
    vec_norm.training = False
    vec_norm.norm_reward = False
    print("Loaded VecNormalize.\n")
else:
    print("No VecNormalize found — evaluating raw inputs.\n")

# ==============================================================
# Evaluation Loop (continuous reward dynamics)
# ==============================================================
data_min, data_max = data.min(axis=0), data.max(axis=0)
data_range = np.maximum(data_max - data_min, 1e-6)
sla_threshold = compute_adaptive_sla(data[:, -1])

lat_base, lat_opt, pwr_base, pwr_opt, actions = [], [], [], [], []
last_action = np.zeros(2, dtype=np.float32)
action_smooth_alpha = 0.6  # same as env

for row in data:
    norm = (row - data_min) / (data_range + 1e-9)
    base = norm[:-1]
    lat_class = int(np.clip(row[-1], 0, 2))
    onehot = np.eye(3)[lat_class]
    obs = np.concatenate([base, onehot]).reshape(1, -1)

    obs_norm = vec_norm.normalize_obs(obs) if vec_norm else obs
    action, _ = model.predict(obs_norm, deterministic=True)
    action = np.clip(action.flatten(), -1.0, 1.0)

    sm_action = action_smooth_alpha * last_action + (1.0 - action_smooth_alpha) * action
    last_action = sm_action.copy()
    actions.append(sm_action)

    # Nonlinear energy-latency relationship (same as training)
    cpu_adj = np.clip(1.0 + 0.9 * sm_action[0], 0.05, 2.0)
    gpu_adj = np.clip(1.0 + 0.9 * sm_action[1], 0.05, 2.0)

    latency = float(row[-1])
    power = float(row[-2])

    latency_reduction = 0.25 * (cpu_adj - 1.0) + 0.30 * (gpu_adj - 1.0)
    power_increase = (
        + 1.1 * np.maximum(cpu_adj - 1.0, 0) ** 2
        + 1.4 * np.maximum(gpu_adj - 1.0, 0) ** 2
        - 1.3 * np.maximum(1.0 - cpu_adj, 0)
        - 1.5 * np.maximum(1.0 - gpu_adj, 0)
    )

    new_latency = max(0.0, latency * (1.0 - latency_reduction))
    new_power = max(0.0, power * (1.0 + power_increase))

    lat_base.append(latency)
    lat_opt.append(new_latency)
    pwr_base.append(power)
    pwr_opt.append(new_power)

# Convert to arrays
lat_base, lat_opt = np.array(lat_base), np.array(lat_opt)
pwr_base, pwr_opt = np.array(pwr_base), np.array(pwr_opt)
actions = np.array(actions)

# ==============================================================
# Metrics
# ==============================================================
avg_power_base, avg_power_opt = np.mean(pwr_base), np.mean(pwr_opt)
energy_saved = 100.0 * (avg_power_base - avg_power_opt) / (avg_power_base + 1e-9)
violation_mask = lat_opt > sla_threshold
violation_rate = 100.0 * np.mean(violation_mask)
lat_increase = 100.0 * (np.mean(lat_opt) - np.mean(lat_base)) / (np.mean(lat_base) + 1e-9)

# SLA streaks
streaks, current = [], 0
for v in violation_mask:
    if v:
        current += 1
    else:
        if current:
            streaks.append(current)
        current = 0
if current:
    streaks.append(current)
avg_streak = float(np.mean(streaks)) if streaks else 0.0
max_streak = int(max(streaks)) if streaks else 0

# Power ratio
power_ratio_array = pwr_opt / np.maximum(pwr_base, 1e-9)
mean_power_ratio = float(np.mean(power_ratio_array))
spei = 100.0 * (1.0 - violation_rate / 100.0) * (1.0 - mean_power_ratio)

# Tier classification (percentile-based)
pwr_min, pwr_max = data[:, -2].min(), data[:, -2].max()
pwr_norm = (pwr_opt - pwr_min) / (pwr_max - pwr_min + 1e-9)
low_thr, mid_thr = np.percentile(pwr_norm, [40, 70])

tier_counts = {"efficient": 0, "moderate": 0, "high_power": 0, "violation": 0}
for pw, lat in zip(pwr_norm, lat_opt):
    if (pw <= low_thr) and (lat <= sla_threshold):
        tier_counts["efficient"] += 1
    elif (low_thr < pw <= mid_thr) and (lat <= sla_threshold):
        tier_counts["moderate"] += 1
    elif lat > sla_threshold:
        tier_counts["violation"] += 1
    else:
        tier_counts["high_power"] += 1

# ==============================================================
# Summary
# ==============================================================
print("\n===== HIGH-EFFICIENCY POWER-LEANING EVALUATION =====")
print(f"Samples: {len(data)}")
print(f"Avg Power (Base): {avg_power_base:.2f} | (RL): {avg_power_opt:.2f}")
print(f"Energy Saved: {energy_saved:.2f}%")
print(f"Latency Increase: {lat_increase:.2f}%")
print(f"SLA Violation Rate: {violation_rate:.2f}%")
print(f"Avg Violation Streak: {avg_streak:.2f} | Max: {max_streak}")
print(f"SLA–Power Efficiency Index (SPEI): {spei:.2f}")
for k, v in tier_counts.items():
    print(f"{k.capitalize():<12}: {v:>5} ({v/len(data)*100:.1f}%)")
print("===============================================\n")

# ==============================================================
# Save Metrics
# ==============================================================
with open(OUTPUT_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Metric", "Value"])
    w.writerow(["Energy Saved (%)", energy_saved])
    w.writerow(["Latency Increase (%)", lat_increase])
    w.writerow(["SLA Violation Rate (%)", violation_rate])
    w.writerow(["Avg Violation Streak", avg_streak])
    w.writerow(["Max Violation Streak", max_streak])
    w.writerow(["SLA–Power Efficiency Index (SPEI)", spei])
    for k, v in tier_counts.items():
        w.writerow([k, v])
print(f"Metrics saved -> {OUTPUT_CSV}")

# ==============================================================
# Visualization
# ==============================================================
def saveplot(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FIG_DIR, name))
    plt.close()

# Power comparison
plt.figure(figsize=(8, 4))
plt.plot(pwr_base, label="Baseline Power")
plt.plot(pwr_opt, label="Optimized Power (RL)")
plt.title(f"Power Comparison — Energy Saved: {energy_saved:.1f}%")
plt.legend(); saveplot("power_comparison.png")

# Latency comparison
plt.figure(figsize=(8, 4))
plt.plot(lat_base, label="Baseline Latency")
plt.plot(lat_opt, label="Optimized Latency (RL)")
plt.title(f"Latency Comparison — Δ+{lat_increase:.1f}%")
plt.legend(); saveplot("latency_comparison.png")

# Energy-Latency scatter
plt.figure(figsize=(7, 5))
plt.scatter(pwr_opt, lat_opt, alpha=0.6, label="Optimized (RL)")
plt.scatter(pwr_base, lat_base, alpha=0.4, label="Baseline")
plt.title("Energy–Latency Tradeoff (Baseline vs RL)")
plt.legend(); saveplot("energy_latency_tradeoff.png")

# Pareto density
plt.figure(figsize=(7, 5))
sns.kdeplot(x=pwr_norm, y=lat_opt, fill=True, cmap="Blues", thresh=0.05, bw_adjust=1.2)
plt.title("Energy-Latency Pareto Density (RL)")
plt.xlabel("Normalized Power"); plt.ylabel("Latency")
saveplot("pareto_front_evaluation.png")

# Tier distribution
plt.figure(figsize=(6, 4))
plt.bar(tier_counts.keys(), tier_counts.values(), color=["green", "orange", "gray", "red"])
plt.title("Tier Reward Distribution (Evaluation)")
plt.ylabel("Occurrences"); saveplot("tier_distribution.png")

# Action distribution & saturation
if actions.ndim == 2:
    plt.figure(figsize=(6, 4))
    sns.kdeplot(x=actions[:, 0], label="CPU Scale", fill=True)
    sns.kdeplot(x=actions[:, 1], label="GPU Scale", fill=True)
    plt.title("PPO Action Distribution (Evaluation)")
    plt.legend(); saveplot("action_distribution.png")

    plt.figure(figsize=(6, 4))
    sns.histplot(np.abs(actions).flatten(), bins=30, kde=True, color="tab:purple")
    plt.title("Action Saturation Distribution |a|")
    plt.xlabel("|Action Value| (0 = neutral, 1 = max)")
    saveplot("action_saturation.png")

# Power ratio histogram
plt.figure(figsize=(6, 4))
sns.histplot(power_ratio_array, bins=30, kde=True, color="tab:blue")
plt.title("Power Ratio Distribution (RL / Baseline)")
saveplot("power_ratio_distribution.png")

print(f"Evaluation complete. Plots saved in {OUTPUT_FIG_DIR}")