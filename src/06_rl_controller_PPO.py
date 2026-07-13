import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

# ==============================================================
# CONFIGURATION
# ==============================================================
DATA_PATH = "rl_data/rl_state_space.npy"
OUTPUT_DIR = "models/ppo"

# PPO hyperparams
TOTAL_TIMESTEPS = 300_000
LEARNING_RATE   = 1.5e-4
ENT_COEF        = 0.003
N_STEPS         = 256
BATCH_SIZE      = 256
N_ENVS          = 8

# ==============================================================
# Utility: Compute adaptive SLA threshold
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
# Environment Definition
# ==============================================================
class CloudSchedulingEnv(gym.Env):
    metadata = {"render.modes": ["human"]}

    def __init__(self, data_path=DATA_PATH, sla_threshold=None, max_episode_steps=200):
        super().__init__()

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"RL data not found: {data_path}")

        # Load dataset and normalization stats
        self.state_space = np.load(data_path)
        self.data_min = self.state_space.min(axis=0)
        self.data_max = self.state_space.max(axis=0)
        self.data_range = np.maximum(self.data_max - self.data_min, 1e-6)

        self.sla_threshold = sla_threshold or compute_adaptive_sla(self.state_space[:, -1])
        self.latency_classes = 3
        self.raw_obs_dim = self.state_space.shape[1] - 1
        self.observation_dim = self.raw_obs_dim + self.latency_classes

        # Gym spaces
        self.observation_space = spaces.Box(low=0.0, high=1.0,
                                            shape=(self.observation_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Episode config
        self.episode_length = max_episode_steps
        self.current_idx = 0
        self.t = 0
        self.p80_power = np.percentile(self.state_space[:, -2], 80)

        # SLA adaptive control (optional, not used directly in reward)
        self.violation_target = 0.30
        self.violation_window = 200
        self.recent_violations = 0
        self.recent_steps = 0
        self.penalty_lambda = 1.0
        self.lambda_lr = 0.05

        # Action smoothing
        self.last_action = np.zeros(2, dtype=np.float32)
        self.action_smooth_alpha = 0.6

    # ----------------------------------------------------------
    def _normalize_raw(self, raw_row):
        return (raw_row - self.data_min) / (self.data_range + 1e-9)

    def _make_obs(self, raw_row):
        base = self._normalize_raw(raw_row)[:-1]
        latency_class = int(np.clip(raw_row[-1], 0, self.latency_classes - 1))
        onehot = np.eye(self.latency_classes)[latency_class]
        return np.concatenate([base, onehot]).astype(np.float32)

    # ----------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.recent_violations = 0
        self.recent_steps = 0
        self.current_idx = np.random.randint(0, len(self.state_space) - self.episode_length)
        self.last_action[:] = 0.0
        raw = self.state_space[self.current_idx].astype(np.float32)
        return self._make_obs(raw), {}

    # ----------------------------------------------------------
    def step(self, action):
        # --------------------------------------------------------------
        # 1. Action mapping and smoothing
        # --------------------------------------------------------------
        action = np.clip(action, -1, 1)
        sm_action = 0.6 * self.last_action + 0.4 * action
        self.last_action = sm_action
        cpu_adj = np.clip(1.0 + 0.9 * sm_action[0], 0.05, 2.0)
        gpu_adj = np.clip(1.0 + 0.9 * sm_action[1], 0.05, 2.0)

        # --------------------------------------------------------------
        # 2. Extract current system state
        # --------------------------------------------------------------
        raw = self.state_space[self.current_idx].astype(np.float32)
        latency, power = float(raw[-1]), float(raw[-2])

        # --------------------------------------------------------------
        # 3. Nonlinear system response (energy-performance coupling)
        # --------------------------------------------------------------
        latency_reduction = 0.25 * (cpu_adj - 1.0) + 0.30 * (gpu_adj - 1.0)
        power_increase = (
            + 1.1 * np.maximum(cpu_adj - 1.0, 0) ** 2
            + 1.4 * np.maximum(gpu_adj - 1.0, 0) ** 2
            - 1.3 * np.maximum(1.0 - cpu_adj, 0)
            - 1.5 * np.maximum(1.0 - gpu_adj, 0)
        )

        new_latency = max(0.0, latency * (1.0 - latency_reduction))
        new_power = max(0.0, power * (1.0 + power_increase))

        # --------------------------------------------------------------
        # 4. Normalize for reward shaping
        # --------------------------------------------------------------
        lat_norm = np.clip((new_latency - self.data_min[-1]) / (self.data_range[-1] + 1e-8), 0.0, 1.5)
        pwr_norm = np.clip((new_power - self.data_min[-2]) / (self.data_range[-2] + 1e-8), 0.0, 1.5)

        # --------------------------------------------------------------
        # 5. Continuous reward (balanced energy–latency trade-off)
        # --------------------------------------------------------------
        if not hasattr(self, "violation_streak"):
            self.violation_streak = 0

        if new_latency > self.sla_threshold:
            self.violation_streak += 1
        else:
            self.violation_streak = 0

        sla_penalty = 0.0
        if new_latency > self.sla_threshold:
            # stronger nonlinear penalty for prolonged breaches
            streak_factor = min(self.violation_streak / 20.0, 2.0)
            sla_penalty = 8.0 * ((new_latency - self.sla_threshold) / self.sla_threshold) * (1.0 + streak_factor)

        # reward blending
        reward = (
            + 42.0 * (1.0 - pwr_norm)          # reduced energy weight
            - 3.5 * lat_norm                   # stronger latency penalty
            - 2.5 * sla_penalty                # heavy SLA enforcement
            - 0.015 * np.sum(np.square(sm_action))
        )

        # soft preference for mid-range underclock (-0.25 to -0.4)
        reward -= 0.15 * np.mean((sm_action + 0.3) ** 2)

        # --------------------------------------------------------------
        # 6. Step transition
        # --------------------------------------------------------------
        self.t += 1
        self.current_idx += 1
        done = self.t >= self.episode_length or self.current_idx >= len(self.state_space)
        next_obs = self._make_obs(self.state_space[min(self.current_idx, len(self.state_space) - 1)])

        info = {
            "latency": new_latency,
            "power": new_power,
            "reward": reward,
        }
        return next_obs, float(np.clip(reward, -150.0, 300.0)), done, False, info

# ==============================================================
# PPO Training
# ==============================================================
def train_simple_ppo(total_timesteps=TOTAL_TIMESTEPS, n_envs=N_ENVS):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = np.load(DATA_PATH)
    sla = compute_adaptive_sla(data[:, -1])

    def make_env_fn():
        return CloudSchedulingEnv(DATA_PATH, sla)

    vec_env = make_vec_env(make_env_fn, n_envs=n_envs)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)

    model = PPO(
        "MlpPolicy", vec_env,
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        ent_coef=ENT_COEF,
        gamma=0.99,
        verbose=1,
    )

    print("\nStarting PPO training (High-Efficiency Power-Leaning)...")
    model.learn(total_timesteps=total_timesteps)
    model.save(os.path.join(OUTPUT_DIR, "ppo_cloud_power_high_efficiency"))
    vec_env.save(os.path.join(OUTPUT_DIR, "vecnormalize.pkl"))
    print("Training complete and model saved.\n")


if __name__ == "__main__":
    train_simple_ppo()