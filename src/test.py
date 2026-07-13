import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

# ==============================================================
# Configuration
# ==============================================================
DATA_PATH = "rl_data/rl_state_space.npy"
OUTPUT_DIR = "models/ppo_cloud_latency3"
TOTAL_TIMESTEPS = 300_000
N_ENVS = 4

# ==============================================================
# Environment Definition
# ==============================================================
class CloudSchedulingEnv(gym.Env):

    metadata = {"render.modes": ["human"]}

    def __init__(self, data_path=DATA_PATH, max_episode_steps=None):
        super().__init__()

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"RL state file not found: {data_path}")

        # Load dataset
        self.state_space = np.load(data_path)
        self.n_states = self.state_space.shape[1]

        # --- Column mapping ---
        # Assuming last 3 columns = latency one-hot (Low, Med, High)
        self.latency_cols = [-3, -2, -1]
        self.power_idx = -4  # power is just before latency
        self.cont_cols = list(range(0, self.power_idx))  # utilization & other continuous features

        # --- Normalization ---
        self.data_min = self.state_space[:, self.cont_cols].min(axis=0)
        self.data_max = self.state_space[:, self.cont_cols].max(axis=0)
        self.data_range = np.where(
            (self.data_max - self.data_min) == 0, 1.0, (self.data_max - self.data_min)
        )

        self.power_min = np.min(self.state_space[:, self.power_idx])
        self.power_max = np.max(self.state_space[:, self.power_idx])
        self.power_range = self.power_max - self.power_min + 1e-8

        # --- Spaces ---
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.n_states,), dtype=np.float32)

        # --- Internal state ---
        self.episode_length = max_episode_steps or len(self.state_space)
        self.t = 0
        self.current_idx = 0

    # ==============================================================
    # Normalization
    # ==============================================================
    def _normalize(self, obs):
        obs_norm = obs.copy()
        obs_norm[self.cont_cols] = (obs[self.cont_cols] - self.data_min) / self.data_range
        obs_norm[self.power_idx] = (obs[self.power_idx] - self.power_min) / self.power_range
        obs_norm[self.latency_cols] = obs[self.latency_cols]  # keep one-hot
        return np.clip(obs_norm, 0.0, 1.0)

    # ==============================================================
    # Reset
    # ==============================================================
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.current_idx = np.random.randint(0, len(self.state_space) - self.episode_length)
        obs = self._normalize(self.state_space[self.current_idx]).astype(np.float32)
        return obs, {}

    # ==============================================================
    # Step
    # ==============================================================
    def step(self, action):
        action = np.clip(action, -1, 1)
        cpu_adj = np.clip(1.0 + 0.9 * action[0], 0.05, 2.0)
        gpu_adj = np.clip(1.0 + 0.9 * action[1], 0.05, 2.0)

        raw = self.state_space[self.current_idx].astype(np.float32)
        power = float(raw[self.power_idx])
        latency_class = np.argmax(raw[self.latency_cols])
        util_mean = float(np.mean(raw[self.cont_cols]))

        # --- Simulated system response ---
        latency_shift = -0.25 * (cpu_adj - 1.0) - 0.35 * (gpu_adj - 1.0)
        power_change = (
            1.1 * np.maximum(cpu_adj - 1.0, 0) ** 2
            + 1.5 * np.maximum(gpu_adj - 1.0, 0) ** 2
            - 1.0 * np.maximum(1.0 - cpu_adj, 0)
            - 1.4 * np.maximum(1.0 - gpu_adj, 0)
        )

        new_power = max(0.0, power * (1.0 + power_change))

        # --- Latency class transition ---
        if latency_shift < -0.2 and latency_class > 0:
            latency_class -= 1  # move towards Low
        elif latency_shift > 0.2 and latency_class < 2:
            latency_class += 1  # move towards High

        # One-hot update
        new_latency = np.zeros(3)
        new_latency[latency_class] = 1.0

        # ==============================================================
        # Reward Function
        # ==============================================================
        power_norm = (new_power - self.power_min) / self.power_range

        # Reward by class (low > medium > high)
        if latency_class == 0:
            reward = 60.0 * (1.0 - power_norm)
        elif latency_class == 1:
            reward = 35.0 * (1.0 - power_norm)
        else:  # high latency
            reward = -20.0 * power_norm

        # Smoothness penalty
        reward -= 0.03 * np.sum(np.square(action))

        # ==============================================================
        # Next Observation
        # ==============================================================
        next_raw = self.state_space[min(self.current_idx + 1, len(self.state_space) - 1)].copy()
        next_raw[self.power_idx] = new_power
        next_raw[self.latency_cols] = new_latency

        next_obs = self._normalize(next_raw).astype(np.float32)

        self.t += 1
        self.current_idx += 1
        done = self.t >= self.episode_length or self.current_idx >= len(self.state_space)

        info = {
            "latency_class": latency_class,
            "power": new_power,
            "util": util_mean,
            "reward": reward,
        }

        return next_obs, float(reward), done, False, info


# ==============================================================
# PPO Training Function
# ==============================================================
def train_ppo_with_latency3():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    def make_env():
        return CloudSchedulingEnv(data_path=DATA_PATH, max_episode_steps=200)

    vec_env = make_vec_env(make_env, n_envs=N_ENVS)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=5e-6,
        n_steps=1024,
        batch_size=64,
        ent_coef=0.02,
        gamma=0.99,
        verbose=1,
    )

    print("Starting PPO training...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    print("Training complete!")

    model.save(os.path.join(OUTPUT_DIR, "ppo_cloud_final"))
    vec_env.save(os.path.join(OUTPUT_DIR, "vecnormalize.pkl"))
    print(f"Model + normalization saved to: {OUTPUT_DIR}")


# ==============================================================
# Run
# ==============================================================
if __name__ == "__main__":
    train_ppo_with_latency3()