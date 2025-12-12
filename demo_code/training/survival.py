import time
from datetime import timedelta
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from environment_setup import create_env, ppo_hyperparameters
import os

class SurvivalRewardWrapper(gym.Wrapper):
  def __init__(self, env, alive_reward=0.1, life_loss_penalty=20.0):
    super().__init__(env)
    self.alive_reward = alive_reward
    self.life_loss_penalty = life_loss_penalty

    self.prev_lives = None
    self.steps_alive = 0
    self.episode_reward = 0.0
    self.oxygen_percentage = 1
    self.total_oxygen_reward = 0
    self.combat_reward = 0
    self.survival_reward = 0


  def reset(self, **kwargs):
    obs, info = self.env.reset(**kwargs)
    rb = info.get("reward_breakdown", {})

    self.prev_lives = rb.get("lives", 3)
    self.steps_alive = 0
    self.episode_reward = 0.0
    self.oxygen_percentage = 1
    self.total_oxygen_reward = 0
    self.survival_reward = 0
    self.combat_reward = 0

    return obs, info


  def step(self, action):
    obs, reward, terminated, truncated, info = self.env.step(action)
    rb = info.get("reward_breakdown", {})

    surfaced = rb.get("surfaced", False)
    current_lives = rb.get("lives", self.prev_lives)
    oxygen_reward = rb.get("oxygen_reward", 0)
    oxygen_percentage = rb.get("oxygen_percentage", 0)

    combat_reward = rb.get("enemy_reward", 0)
    self.combat_reward += combat_reward

    survival_reward = 0.0
    survival_reward += self.alive_reward
    self.steps_alive += 1

    #print(f"step: {self.steps_alive} --> oxygen level: {oxygen_percentage}")
    if surfaced:
      print(f"[SURFACE]")

    if current_lives < self.prev_lives:
      survival_reward -= self.life_loss_penalty
      print(f"[LIFE LOST] -{self.life_loss_penalty} (lives: {current_lives})")

    self.prev_lives = current_lives
    #since the survival_reward is seperate from reward
    self.episode_reward += (survival_reward + reward + oxygen_reward)

    self.survival_reward += survival_reward
    self.total_oxygen_reward += oxygen_reward

    info["survival_reward"] = survival_reward
    info["total_reward"] = self.episode_reward
    info["steps_alive"] = self.steps_alive

    if terminated or truncated:
      print("\n=== Survival Episode Summary ===")
      print(f"Steps alive: {self.steps_alive}")
      print(f"Survival Reward: {self.survival_reward:.2f}")
      print(f"Oxygen Reward: {self.total_oxygen_reward:.2f}")
      print(f"Total Combat Reward: {self.combat_reward:.2f}")
      print(f"Total Reward: {self.episode_reward:.2f}")
      print("================================\n")

    return obs, float(reward+survival_reward+oxygen_reward), terminated, truncated, info
  
def train_survival_agent():
    start_time = time.time()

    results_dir = "demo_code/training/survival_results"
    os.makedirs(results_dir, exist_ok=True)

    monitor_dir = os.path.join(results_dir, "ppo_seaquest_survival_monitor")
    tensorboard_dir = os.path.join(results_dir, "ppo_seaquest_survival_tensorboard")
    model_path = os.path.join(results_dir, "survival_agent")
    env_path = os.path.join(results_dir, "survival_env_normalize.pkl")

    print("Creating Survival Env...")
    print("=" * 50)
    survival_env = DummyVecEnv([create_env("survival")])
    survival_env = VecMonitor(survival_env, filename=monitor_dir)
    survival_env = VecNormalize(survival_env, norm_obs=True, norm_reward=True, clip_reward=10.0)

    print("Training Survival Agent...")
    print("=" * 50)

    survival_agent = PPO(
        "CnnPolicy",
        survival_env,
        tensorboard_log=tensorboard_dir,
        **ppo_hyperparameters
    )

    survival_agent.learn(total_timesteps=100)
    survival_agent.save(model_path)

    print("\n" + "=" * 50)
    print("Survival Agent Training Complete!")
    print("=" * 50)

    survival_env.save(env_path)

    end_time = time.time()
    elapsed = timedelta(seconds=int(end_time - start_time))
    print(f"\nTotal training time: {elapsed}\n")