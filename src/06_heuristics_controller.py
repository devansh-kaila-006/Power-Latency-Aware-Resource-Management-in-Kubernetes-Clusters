#!/usr/bin/env python3
"""
run_threshold_evaluation.py

Single-file evaluation of a simple threshold-based autoscaler baseline
for your cloud scheduling environment.

Drops output into: models/threshold/
Requires: rl_data/rl_state_space.npy
Run: python run_threshold_evaluation.py
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# CONFIG
# -----------------------
DATA_PATH = "rl_data/rl_state_space.npy"
OUTPUT_DIR = "models/threshold"
OUTPUT_FIG_DIR = os.path.join(OUTPUT_DIR, "evaluation_plots")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "evaluation_metrics.csv")
os.makedirs(OUTPUT_FIG_DIR, exist_ok=True)

# Threshold policy parameters (tune these to change aggressiveness)
POLICY_PARAMS = {
    "low_thr_frac": 0.6,   # scale down when latency <= 0.6 * SLA
    "high_thr_frac": 0.95, # scale up when latency >= 0.95 * SLA
    "max_scale": 0.6,
    "cpu_weight": 0.6,
    "gpu_weight": 0.4,
    "smooth_alpha": 0.6,
}

# -----------------------
# Threshold Autoscaler
# -----------------------
class ThresholdAutoscaler:
    """
    Simple threshold-based autoscaling controller.

    Rules:
      - If latency >= high_thr_frac * SLA -> scale up (positive action)
      - If latency <= low_thr_frac * SLA  -> scale down (negative action)
      - Otherwise -> keep neutral (0)
    Actions returned are in [-1, 1] for each of CPU and GPU.
    """

    def __init__(self,
                 low_thr_frac=0.6,
                 high_thr_frac=0.9,
                 max_scale=0.6,
                 cpu_weight=0.6,
                 gpu_weight=0.4,
                 smooth_alpha=0.6):
        assert 0.0 <= low_thr_frac < high_thr_frac <= 2.0
        assert 0.0 <= cpu_weight <= 1.0
        self.low_thr_frac = low_thr_frac
        self.high_thr_frac = high_thr_frac
        self.max_scale = float(max_scale)
        self.cpu_weight = float(cpu_weight)
        self.gpu_weight = float(gpu_weight)
        self.smooth_alpha = float(smooth_alpha)
        self.last_action = np.zeros(2, dtype=np.float32)

    def compute_action(self, raw_row, sla_threshold, data_min=None, data_max=None):
        latency = float(raw_row[-1])
        # relative to SLA
        if sla_threshold <= 0:
            rel = 1.0
        else:
            rel = latency / float(sla_threshold)

        desired = 0.0
        if rel >= self.high_thr_frac:
            # proportional upscale
            frac = min((rel - self.high_thr_frac) / max(1e-6, (2.0 - self.high_thr_frac)), 1.0)
            desired = + self.max_scale * (0.2 + 0.8 * frac)
        elif rel <= self.low_thr_frac:
            # proportional downscale
            frac = min((self.low_thr_frac - rel) / max(1e-6, self.low_thr_frac), 1.0)
            desired = - self.max_scale * (0.2 + 0.8 * frac)
        else:
            desired = 0.0

        action = np.array([desired * self.cpu_weight, desired * self.gpu_weight], dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        # smoothing
        sm_action = self.smooth_alpha * self.last_action + (1.0 - self.smooth_alpha) * action
        self.last_action = sm_action.copy()
        return sm_action

    def reset(self):
        self.last_action[:] = 0.0

# -----------------------
# SLA utility (same as your repo)
# -----------------------
def compute_adaptive_sla(latency_column):
    unique_vals = np.unique(latency_column)
    if np.all(np.isin(unique_vals, [0, 1, 2])):
        print("Detected categorical latency. SLA <= 1 (Low/Medium acceptable)\n")
        return 1
    else:
        p90 = np.percentile(latency_column, 90)
        print(f"Detected continuous latency. Using 90th percentile SLA = {p90:.2f}\n")
        return float(p90)

# -----------------------
# Load data and policy
# -----------------------
def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"RL data not found at {path}")
    data = np.load(path).astype(np.float32)
    return data

def main():
    print("Loading RL state data...")
    data = load_data(DATA_PATH)
    sla_threshold = compute_adaptive_sla(data[:, -1])
    policy = ThresholdAutoscaler(**POLICY_PARAMS)

    # normalize stats (used only for building observations if needed)
    data_min, data_max = data.min(axis=0), data.max(axis=0)
    data_range = np.maximum(data_max - data_min, 1e-6)

    # evaluation arrays
    lat_base, lat_opt, pwr_base, pwr_opt, actions = [], [], [], [], []

    # loop through dataset (deterministic evaluation)
    for row in data:
        action = policy.compute_action(row, sla_threshold, data_min=data_min, data_max=data_max)

        # map to adjustment factors (same as env): 1.0 + 0.9 * action_component
        cpu_adj = np.clip(1.0 + 0.9 * action[0], 0.05, 2.0)
        gpu_adj = np.clip(1.0 + 0.9 * action[1], 0.05, 2.0)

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

        lat_base.append(latency); lat_opt.append(new_latency)
        pwr_base.append(power); pwr_opt.append(new_power)
        actions.append(action)

    lat_base = np.array(lat_base); lat_opt = np.array(lat_opt)
    pwr_base = np.array(pwr_base); pwr_opt = np.array(pwr_opt)
    actions = np.array(actions)

    # -----------------------
    # Metrics (matching your PPO evaluator)
    # -----------------------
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

    # Power ratio and SPEI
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

    # -----------------------
    # Print & Save metrics
    # -----------------------
    print("\n===== THRESHOLD AUTOSCALER EVALUATION =====")
    print(f"Samples: {len(data)}")
    print(f"Avg Power (Base): {avg_power_base:.2f} | (Threshold): {avg_power_opt:.2f}")
    print(f"Energy Saved: {energy_saved:.2f}%")
    print(f"Latency Increase: {lat_increase:.2f}%")
    print(f"SLA Violation Rate: {violation_rate:.2f}%")
    print(f"Avg Violation Streak: {avg_streak:.2f} | Max: {max_streak}")
    print(f"SLA–Power Efficiency Index (SPEI): {spei:.2f}")
    for k, v in tier_counts.items():
        print(f"{k.capitalize():<12}: {v:>5} ({v/len(data)*100:.1f}%)")
    print("===============================================\n")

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

    # -----------------------
    # Plots (same style as your other evaluators)
    # -----------------------
    def saveplot(name):
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_FIG_DIR, name))
        plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(pwr_base, label="Baseline Power")
    plt.plot(pwr_opt, label="Optimized Power (Threshold)")
    plt.title(f"Power Comparison — Energy Saved: {energy_saved:.1f}%")
    plt.legend(); saveplot("power_comparison.png")

    plt.figure(figsize=(8, 4))
    plt.plot(lat_base, label="Baseline Latency")
    plt.plot(lat_opt, label="Optimized Latency (Threshold)")
    plt.title(f"Latency Comparison — Δ+{lat_increase:.1f}%")
    plt.legend(); saveplot("latency_comparison.png")

    plt.figure(figsize=(7, 5))
    plt.scatter(pwr_opt, lat_opt, alpha=0.6, label="Optimized (Threshold)")
    plt.scatter(pwr_base, lat_base, alpha=0.4, label="Baseline")
    plt.title("Energy–Latency Tradeoff (Baseline vs Threshold)")
    plt.legend(); saveplot("energy_latency_tradeoff.png")

    plt.figure(figsize=(7, 5))
    sns.kdeplot(x=pwr_norm, y=lat_opt, fill=True, cmap="Blues", thresh=0.05, bw_adjust=1.2)
    plt.title("Energy-Latency Pareto Density (Threshold)")
    plt.xlabel("Normalized Power"); plt.ylabel("Latency"); saveplot("pareto_front_evaluation.png")

    plt.figure(figsize=(6, 4))
    plt.bar(tier_counts.keys(), tier_counts.values(), color=["green", "orange", "gray", "red"])
    plt.title("Tier Reward Distribution (Threshold Evaluation)")
    plt.ylabel("Occurrences"); saveplot("tier_distribution.png")

    if actions.ndim == 2:
        plt.figure(figsize=(6, 4))
        sns.kdeplot(x=actions[:, 0], label="CPU Scale", fill=True)
        sns.kdeplot(x=actions[:, 1], label="GPU Scale", fill=True)
        plt.title("Threshold Action Distribution (Evaluation)")
        plt.legend(); saveplot("action_distribution.png")

        plt.figure(figsize=(6, 4))
        sns.histplot(np.abs(actions).flatten(), bins=30, kde=True)
        plt.title("Action Saturation Distribution |a|"); saveplot("action_saturation.png")

    plt.figure(figsize=(6, 4))
    sns.histplot(power_ratio_array, bins=30, kde=True)
    plt.title("Power Ratio Distribution (Threshold / Baseline)"); saveplot("power_ratio_distribution.png")

    print(f"Threshold evaluation complete. Plots saved in {OUTPUT_FIG_DIR}")

if __name__ == "__main__":
    main()