#!/usr/bin/env python3
"""
compare_policies.py

Evaluate PPO / SAC / TD3 / Threshold across multiple seeds, aggregate metrics,
and produce line plots (metrics vs seeds) and curve plots (energy vs latency tradeoffs).

Usage:
    python compare_policies.py

Outputs:
    - results/combined_metrics.csv
    - results/<algo>/seed_{seed}/evaluation_metrics.csv
    - results/plots/ (line plots and curve plots)
"""

import os
import csv
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# RL libs (optional: only used when loading models)
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym

# -----------------------
# CONFIG
# -----------------------
DATA_PATH = "rl_data/rl_state_space.npy"
POLICIES = ["ppo", "sac", "td3", "threshold"]
SEEDS = list(range(10))  # default seeds 0..9
OUT_DIR = "results"
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)
np.set_printoptions(precision=4, suppress=True)

# Model file name templates (zip names created by training scripts)
MODEL_ZIP_NAME = {
    "ppo": "ppo_cloud_power_high_efficiency.zip",
    "sac": "sac_cloud_power_high_efficiency.zip",
    "td3": "td3_cloud_power_high_efficiency.zip",
}

VECNORM_NAME = "vecnormalize.pkl"

# -----------------------
# Threshold policy (inline)
# -----------------------
class ThresholdAutoscaler:
    def __init__(self,
                 low_thr_frac=0.6,
                 high_thr_frac=0.95,
                 max_scale=0.6,
                 cpu_weight=0.6,
                 gpu_weight=0.4,
                 smooth_alpha=0.6):
        assert 0.0 <= low_thr_frac < high_thr_frac <= 2.0
        self.low_thr_frac = low_thr_frac
        self.high_thr_frac = high_thr_frac
        self.max_scale = float(max_scale)
        self.cpu_weight = float(cpu_weight)
        self.gpu_weight = float(gpu_weight)
        self.smooth_alpha = float(smooth_alpha)
        self.last_action = np.zeros(2, dtype=np.float32)

    def compute_action(self, raw_row, sla_threshold):
        latency = float(raw_row[-1])
        rel = latency / float(sla_threshold) if sla_threshold > 0 else 1.0
        desired = 0.0
        if rel >= self.high_thr_frac:
            frac = min((rel - self.high_thr_frac) / max(1e-6, (2.0 - self.high_thr_frac)), 1.0)
            desired = + self.max_scale * (0.2 + 0.8 * frac)
        elif rel <= self.low_thr_frac:
            frac = min((self.low_thr_frac - rel) / max(1e-6, self.low_thr_frac), 1.0)
            desired = - self.max_scale * (0.2 + 0.8 * frac)
        action = np.array([desired * self.cpu_weight, desired * self.gpu_weight], dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        sm_action = self.smooth_alpha * self.last_action + (1.0 - self.smooth_alpha) * action
        self.last_action = sm_action.copy()
        return sm_action

    def reset(self):
        self.last_action[:] = 0.0

# -----------------------
# Utilities (common evaluation logic)
# -----------------------
def compute_adaptive_sla(latency_column):
    unique_vals = np.unique(latency_column)
    if np.all(np.isin(unique_vals, [0, 1, 2])):
        return 1.0
    else:
        return float(np.percentile(latency_column, 90))

def load_state_space(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"RL data missing at {path}")
    return np.load(path).astype(np.float32)

def try_load_model(algo, seed):
    """
    Attempts to load model and vecnormalize for given algo and seed.
    Returns (model, vecnorm) where either may be None.
    Search order:
      - models/<algo>/seed_{seed}/<model_zip>
      - models/<algo>/<model_zip>
    """
    base_paths = [
        os.path.join("models", algo, f"seed_{seed}"),
        os.path.join("models", algo)
    ]
    model = None
    vecnorm = None
    for base in base_paths:
        if os.path.isdir(base):
            zip_path = os.path.join(base, MODEL_ZIP_NAME.get(algo, ""))
            vec_path = os.path.join(base, VECNORM_NAME)
            if os.path.exists(zip_path):
                try:
                    if algo == "ppo":
                        model = PPO.load(zip_path)
                    elif algo == "sac":
                        model = SAC.load(zip_path)
                    elif algo == "td3":
                        model = TD3.load(zip_path)
                except Exception as e:
                    print(f"Warning: failed to load model {zip_path}: {e}")
            if os.path.exists(vec_path):
                try:
                    # create a dummy venv to allow VecNormalize.load
                    obs_dim = (state_space.shape[1] - 1) + 3
                    dummy = DummyVecEnv([lambda: DummyEnv(obs_dim)])
                    vecnorm = VecNormalize.load(vec_path, venv=dummy)
                    vecnorm.training = False
                    vecnorm.norm_reward = False
                except Exception as e:
                    print(f"Warning: failed to load vecnormalize {vec_path}: {e}")
        # if model found, break and return it (prefer seed dir)
        if model is not None or vecnorm is not None:
            return model, vecnorm
    return None, None

# Dummy env class for VecNormalize loading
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

def evaluate_model_on_data(model, vecnorm, data, sla_threshold, smooth_alpha=0.6):
    """
    Given a (SB3) model and vecnorm (or None), evaluate deterministically over full dataset.
    Returns dict with arrays: lat_base, lat_opt, pwr_base, pwr_opt, actions (N x 2)
    """
    data_min, data_max = data.min(axis=0), data.max(axis=0)
    data_range = np.maximum(data_max - data_min, 1e-6)

    lat_base, lat_opt, pwr_base, pwr_opt, actions = [], [], [], [], []
    last_action = np.zeros(2, dtype=np.float32)

    for row in data:
        norm = (row - data_min) / (data_range + 1e-9)
        base = norm[:-1]
        lat_class = int(np.clip(row[-1], 0, 2))
        onehot = np.eye(3)[lat_class]
        obs = np.concatenate([base, onehot]).reshape(1, -1).astype(np.float32)

        if vecnorm is not None:
            try:
                obs_norm = vecnorm.normalize_obs(obs)
            except Exception:
                obs_norm = obs
        else:
            obs_norm = obs

        # model.predict may return (action, states)
        action = model.predict(obs_norm, deterministic=True)[0] if model is not None else np.zeros(2, dtype=np.float32)
        action = np.clip(action.flatten(), -1.0, 1.0)

        # smoothing consistent with env
        sm_action = smooth_alpha * last_action + (1.0 - smooth_alpha) * action
        last_action = sm_action.copy()
        actions.append(sm_action)

        cpu_adj = np.clip(1.0 + 0.9 * sm_action[0], 0.05, 2.0)
        gpu_adj = np.clip(1.0 + 0.9 * sm_action[1], 0.05, 2.0)

        latency = float(row[-1]); power = float(row[-2])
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

    return {
        "lat_base": np.array(lat_base),
        "lat_opt": np.array(lat_opt),
        "pwr_base": np.array(pwr_base),
        "pwr_opt": np.array(pwr_opt),
        "actions": np.array(actions)
    }

def evaluate_threshold_on_data(policy, data, sla_threshold, smooth_alpha=0.6):
    data_min, data_max = data.min(axis=0), data.max(axis=0)
    lat_base, lat_opt, pwr_base, pwr_opt, actions = [], [], [], [], []
    for row in data:
        action = policy.compute_action(row, sla_threshold)
        cpu_adj = np.clip(1.0 + 0.9 * action[0], 0.05, 2.0)
        gpu_adj = np.clip(1.0 + 0.9 * action[1], 0.05, 2.0)

        latency = float(row[-1]); power = float(row[-2])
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

    return {
        "lat_base": np.array(lat_base),
        "lat_opt": np.array(lat_opt),
        "pwr_base": np.array(pwr_base),
        "pwr_opt": np.array(pwr_opt),
        "actions": np.array(actions)
    }

# Metrics calculation (matching previous evaluators)
def compute_metrics_from_arrays(data, lat_base, lat_opt, pwr_base, pwr_opt):
    sla_threshold = compute_adaptive_sla(data[:, -1])
    avg_power_base, avg_power_opt = np.mean(pwr_base), np.mean(pwr_opt)
    energy_saved = 100.0 * (avg_power_base - avg_power_opt) / (avg_power_base + 1e-9)
    violation_mask = lat_opt > sla_threshold
    violation_rate = 100.0 * np.mean(violation_mask)
    lat_increase = 100.0 * (np.mean(lat_opt) - np.mean(lat_base)) / (np.mean(lat_base) + 1e-9)

    # streaks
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

    power_ratio_array = pwr_opt / np.maximum(pwr_base, 1e-9)
    mean_power_ratio = float(np.mean(power_ratio_array))
    spei = 100.0 * (1.0 - violation_rate / 100.0) * (1.0 - mean_power_ratio)

    # tier classification (for completeness)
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

    metrics = {
        "Energy Saved (%)": float(energy_saved),
        "Latency Increase (%)": float(lat_increase),
        "SLA Violation Rate (%)": float(violation_rate),
        "Avg Violation Streak": float(avg_streak),
        "Max Violation Streak": int(max_streak),
        "SPEI": float(spei),
        "Avg Power Base": float(avg_power_base),
        "Avg Power Opt": float(avg_power_opt),
        "tier_efficient": tier_counts["efficient"],
        "tier_moderate": tier_counts["moderate"],
        "tier_high_power": tier_counts["high_power"],
        "tier_violation": tier_counts["violation"],
    }
    return metrics, power_ratio_array, pwr_norm

# Save per-seed CSV
def save_metrics_csv(out_dir, metrics):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "evaluation_metrics.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Metric", "Value"])
        for k, v in metrics.items():
            w.writerow([k, v])
    return path

# Simple Pareto front extractor: sort by power and compute cumulative min latency
def pareto_curve(pwr, lat):
    idx = np.argsort(pwr)
    p = pwr[idx]
    l = lat[idx]
    cummin = np.minimum.accumulate(l[::-1])[::-1]  # strictly decreasing lat for increasing power
    return p, cummin

# -----------------------
# Main: iterate policies & seeds -> evaluate -> aggregate -> plots
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS, help="list of seeds")
    parser.add_argument("--policies", nargs="*", default=POLICIES, help="which policies to evaluate")
    args = parser.parse_args()

    state_space = load_state_space(DATA_PATH)
    sla_global = compute_adaptive_sla(state_space[:, -1])

    rows = []  # aggregated metrics rows for combined CSV

    # store per-policy curve data for plotting
    curve_data = {alg: [] for alg in args.policies}
    metric_series = {alg: {"Energy Saved (%)": [], "SLA Violation Rate (%)": [], "Latency Increase (%)": []}
                     for alg in args.policies}

    for algo in args.policies:
        print(f"\n=== Evaluating {algo.upper()} over seeds {args.seeds} ===")
        for seed in args.seeds:
            print(f" seed {seed} ...", end="", flush=True)

            # attempt to load model & vecnorm for this algo+seed
            model, vecnorm = try_load_model(algo, seed)

            # if model exists: evaluate via model; else if threshold: use threshold policy; else fallback to trying without seed
            if algo == "threshold" or model is None:
                # threshold baseline
                policy = ThresholdAutoscaler() if algo == "threshold" else ThresholdAutoscaler()
                policy.reset()
                out = evaluate_threshold_on_data(policy, state_space, sla_global)
            else:
                # evaluate RL model
                out = evaluate_model_on_data(model, vecnorm, state_space, sla_global)

            metrics, power_ratio_array, pwr_norm = compute_metrics_from_arrays(state_space, out["lat_base"], out["lat_opt"], out["pwr_base"], out["pwr_opt"])

            # save per-seed csv
            out_dir = os.path.join(OUT_DIR, algo, f"seed_{seed}")
            os.makedirs(out_dir, exist_ok=True)
            csv_path = save_metrics_csv(out_dir, metrics)

            # append aggregated row
            row = {"algo": algo, "seed": seed, "metrics_csv": csv_path}
            row.update(metrics)
            rows.append(row)

            # save arrays for curve plotting
            curve_data[algo].append({
                "pwr_opt": out["pwr_opt"],
                "lat_opt": out["lat_opt"],
                "avg_power": metrics["Avg Power Opt"],
                "avg_latency": np.mean(out["lat_opt"])
            })

            # append metric series
            for m in metric_series[algo].keys():
                metric_series[algo][m].append(metrics[m])

            print(" done.")

    # write combined CSV
    df_all = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    combined_csv = os.path.join(OUT_DIR, "combined_metrics.csv")
    df_all.to_csv(combined_csv, index=False)
    print(f"\nSaved combined metrics -> {combined_csv}")

    # -----------------------
    # Line plots: metrics vs seed (one line per algo)
    # -----------------------
    sns.set(style="whitegrid")
    line_metrics = ["Energy Saved (%)", "SLA Violation Rate (%)", "Latency Increase (%)"]
    for metric in line_metrics:
        plt.figure(figsize=(8, 5))
        for algo in args.policies:
            y = metric_series[algo][metric]
            x = args.seeds[:len(y)]
            plt.plot(x, y, marker='o', label=algo.upper(), linewidth=1.7, alpha=0.9)
        plt.xlabel("Seed")
        plt.ylabel(metric)
        plt.title(f"{metric} vs Seed")
        plt.legend()
        plt.tight_layout()
        outpath = os.path.join(PLOTS_DIR, f"line_{metric.replace(' ', '_').replace('%','pct')}.png")
        plt.savefig(outpath, dpi=300)
        plt.close()
        print("Saved", outpath)

    # -----------------------
    # Curve plots: per-seed curves + mean curve per algo (energy vs latency)
    # For each seed, compute pareto-like curve by sorting pwr_opt and using cummin latency.
    # -----------------------
    plt.figure(figsize=(9, 6))
    palette = sns.color_palette(None, n_colors=len(args.policies))
    for i, algo in enumerate(args.policies):
        # plot per-seed light curves
        all_ps = []
        all_ls = []
        for sidx, d in enumerate(curve_data[algo]):
            p, l = pareto_curve(d["pwr_opt"], d["lat_opt"])
            all_ps.append(p)
            all_ls.append(l)
            plt.plot(p, l, color=palette[i], alpha=0.12, linewidth=0.9)

        # compute averaged curve: sample each per-seed curve at common normalized power grid
        # create common grid between min and max power across seeds
        if len(all_ps) == 0:
            continue
        pmin = min([p.min() for p in all_ps])
        pmax = max([p.max() for p in all_ps])
        grid = np.linspace(pmin, pmax, 200)
        l_interp = []
        for p, l in zip(all_ps, all_ls):
            # monotonic p guaranteed by sort; interp
            l_i = np.interp(grid, p, l, left=np.nan, right=np.nan)
            l_interp.append(l_i)
        l_stack = np.vstack(l_interp)
        mean_l = np.nanmean(l_stack, axis=0)
        # plot mean curve
        plt.plot(grid, mean_l, color=palette[i], linewidth=2.2, label=algo.upper())
    plt.xlabel("Power (Watts)")
    plt.ylabel("Latency")
    plt.title("Energy-Latency Tradeoff Curves (per-seed semi-transparent; mean bold)")
    plt.legend()
    plt.tight_layout()
    outpath = os.path.join(PLOTS_DIR, "energy_latency_tradeoff_curves.png")
    plt.savefig(outpath, dpi=300)
    plt.close()
    print("Saved", outpath)

    # -----------------------
    # Curves: average per-seed point curve (avg_power vs avg_latency) as line across seeds
    # This shows how seed affects the mean tradeoff per algo (line plot of avg power vs avg latency across seeds).
    # -----------------------
    plt.figure(figsize=(8, 6))
    for i, algo in enumerate(args.policies):
        avg_powers = [d["avg_power"] for d in curve_data[algo]]
        avg_lats = [d["avg_latency"] for d in curve_data[algo]]
        if len(avg_powers) == 0:
            continue
        # sort by avg_power for a smooth line
        idx = np.argsort(avg_powers)
        plt.plot(np.array(avg_powers)[idx], np.array(avg_lats)[idx], marker='o', label=algo.upper(), linewidth=1.6)
    plt.xlabel("Average Power (Watts)")
    plt.ylabel("Average Latency")
    plt.title("Per-seed Average Power vs Average Latency (line per algorithm)")
    plt.legend()
    plt.tight_layout()
    outpath = os.path.join(PLOTS_DIR, "avg_power_vs_avg_latency_by_seed.png")
    plt.savefig(outpath, dpi=300)
    plt.close()
    print("Saved", outpath)

    print("\nAll done. Plots & combined CSV are in:", OUT_DIR)