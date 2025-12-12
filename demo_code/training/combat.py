import time
from datetime import timedelta
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from environment_setup import create_env, ppo_hyperparameters
from output import record_training_log
import os

class CombatRewardWrapper(gym.Wrapper):
    """
    This combat focused wrapper focuses on enemy kills and gets a penalty when a life is lost.
    """
    def __init__(self, env, kill_scale=3.0, life_loss_penalty=1.0):
        super().__init__(env)
        self.kill_scale = kill_scale
        self.life_loss_penalty = life_loss_penalty

        self.prev_lives = None
        self.total_kills = 0
        self.episode_reward = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        rb = info.get("reward_breakdown", {})

        self.prev_lives = rb.get("lives", 3)
        self.total_kills = 0
        self.episode_reward = 0.0

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        rb = info.get("reward_breakdown", {})

        enemies_killed = rb.get("enemy_killed", 0)
        enemy_reward = rb.get("enemy_reward", 0)
        current_lives = rb.get("lives", self.prev_lives)

        combat_reward = 0.0

        # Weight the enemies killed higher to encourage agent to take this action.
        if enemies_killed > 0:
            scaled = enemy_reward * self.kill_scale
            combat_reward += scaled
            self.total_kills += enemies_killed
            record_training_log("combat", f"[KILL] +{scaled:.2f} for {enemies_killed} kills (raw={enemy_reward})")

        # Give a penalty when agent loses life so it knows it needs to survive.
        if current_lives < self.prev_lives:
            combat_reward -= self.life_loss_penalty
            record_training_log("combat", f"[LIFE LOST] -{self.life_loss_penalty} (lives: {current_lives})")

        self.prev_lives = current_lives
        self.episode_reward += combat_reward

        info["combat_reward"] = combat_reward
        info["episode_combat_reward"] = self.episode_reward
        info["total_kills"] = self.total_kills

        if terminated or truncated:
            record_training_log("combat", f"\n=== Episode Summary ===")
            record_training_log("combat", f"Kills: {self.total_kills}")
            record_training_log("combat", f"Combat Reward: {self.episode_reward:.2f}")
            record_training_log("combat", "=======================\n")

        return obs, float(combat_reward), terminated, truncated, info

def train_combat_agent():
    start_time = time.time()
    
    results_dir = "demo_code/training/combat_results"
    os.makedirs(results_dir, exist_ok=True)
    
    monitor_dir = os.path.join(results_dir, "ppo_seaquest_combat_monitor")
    tensorboard_dir = os.path.join(results_dir, "ppo_seaquest_combat_tensorboard")
    model_path = os.path.join(results_dir, "combat_agent")
    env_path = os.path.join(results_dir, "combat_env_normalize.pkl")

    record_training_log("combat", "Creating Combat Env...")
    record_training_log("combat", "=" * 50)
    combat_env = DummyVecEnv([create_env("combat")])
    combat_env = VecMonitor(combat_env, filename=monitor_dir)
    combat_env = VecNormalize(combat_env, norm_obs=True, norm_reward=True, clip_reward=10.0)

    record_training_log("combat", "Training Combat Agent...")
    record_training_log("combat", "=" * 50)

    combat_agent = PPO(
        "CnnPolicy",
        combat_env,
        tensorboard_log=tensorboard_dir,
        **ppo_hyperparameters
    )

    combat_agent.learn(total_timesteps=100)
    combat_agent.save(model_path)

    record_training_log("combat", "\n" + "=" * 50)
    record_training_log("combat", "Combat Agent Training Complete!")
    record_training_log("combat", "=" * 50)

    combat_env.save(env_path)

    end_time = time.time()
    elapsed = timedelta(seconds=int(end_time - start_time))
    record_training_log("combat", f"\n⏱️ Total training time: {elapsed}\n")