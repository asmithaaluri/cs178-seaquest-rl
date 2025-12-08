import time
from datetime import timedelta
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from environment_setup import create_env_rescue, ppo_hyperparameters
import os
import matplotlib.pyplot as plt
from divers_detection import create_template, preprocess,count_objects_in_lower_frame
from reward_breakdown_wrappers import RewardBreakdown2


class RescueRewardWrapper(gym.RewardWrapper):
    def __init__(self, env, rescue_scale=1.5, life_loss_penalty=10):
        super().__init__(env)
        self.rescue_scale = rescue_scale
        self.life_loss_penalty = life_loss_penalty

        self.prev_lives = None
        self.total_rescue = 0
        self.episode_reward = 0.0
        self.rescue_value = 50
        self.steps_alive = 0
        self.total_divers_onboard = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        rb = info.get("reward_breakdown", {})

        # Initialize tracking
        lives = rb.get("lives")
        if lives is None:
          lives = 3  # default for Seaquest

        self.prev_lives = lives
        self.total_rescue = 0
        self.episode_reward = 0.0
        self.steps_alive = 0
        self.total_rescue_reward = 0

        self.total_divers_onboard = 0

        return obs, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        rb = info.get("reward_breakdown", {})

        # Values from reward breakdown
        divers_count = rb.get("divers_rescued", 0)
        rescue_reward = rb.get("rescue_reward", 0)
        current_lives = rb.get("lives", self.prev_lives)
        new_divers_onboard = rb.get("new_divers_onboard", 0)

        self.total_rescue += divers_count
        if rescue_reward > 0:
          extra = rescue_reward * (self.rescue_scale - 1)
          reward = reward + extra
          info["scaled_rescue_reward"] = rescue_reward * self.rescue_scale
          self.total_rescue += rescue_reward//self.rescue_value
          self.total_rescue_reward += rescue_reward * self.rescue_scale
          #check for surface
          surface = rb.get("surfaced", False)
          if surface:
            self.rescue_value += 50

          if new_divers_onboard > 0:
            self.total_divers_onboard += new_divers_onboard

        # Penalty for losing a life
        if current_lives < self.prev_lives:
          reward -= self.life_loss_penalty
          print(f"[LIFE LOST] -{self.life_loss_penalty} (lives: {current_lives})")


        # Update trackers
        self.prev_lives = current_lives
        self.episode_reward += reward

        # Write into info
        info["episode_rescue_reward"] = self.episode_reward
        info["total_rescue"] = self.total_rescue


        if terminated or truncated:
          print("\n=== Rescue Episode Summary ===")
          print(f"Steps alive: {self.steps_alive}")
          print(f"total rescued divers: {self.total_rescue:.2f}")
          print(f"Rescue Reward: {self.total_rescue_reward:.2f}")
          print(f"Divers Onboard: {self.total_divers_onboard:.2f}")
          print(f"Episode Reward: {self.episode_reward:.2f}")
          print("================================\n")
        else:
          self.steps_alive += 1

        return observation, reward, terminated, truncated, info


def train_rescue_agent():
    
    #set up the path
    results_dir = "demo_code/training/rescue_results"
    os.makedirs(results_dir, exist_ok=True)
    
    monitor_dir = os.path.join(results_dir, "ppo_seaquest_rescue_monitor")
    tensorboard_dir = os.path.join(results_dir, "ppo_seaquest_rescue_tensorboard")
    model_path = os.path.join(results_dir, "rescue_agent")
    env_path = os.path.join(results_dir, "rescue_env_normalize.pkl")

    #visualize diver template
    print("=" * 50)
    print("Creating Template...")
    print("=" * 50)
    dir = os.path.dirname(__file__)
    template_path = os.path.join(dir, "diver_template2.jpg")
    diver_template = create_template(template_path)
    plt.figure(figsize=(2,2))
    plt.imshow(diver_template, cmap='gray')
    plt.axis("off")
    plt.title("Diver Template (HUD)")
    plt.show()


    #timer
    start_time = time.time()

    print("Creating Rescue Env...")
    print("=" * 50)
    rescue_env = DummyVecEnv([create_env_rescue(diver_template, count_objects_in_lower_frame)])
    rescue_env = VecMonitor(rescue_env, filename=monitor_dir)
    rescue_env = VecNormalize(rescue_env, norm_obs=True, norm_reward=True, clip_reward=10.0)

    print("Training Rescue Agent...")
    print("=" * 50)

    rescue_agent = PPO(
        "CnnPolicy",
        rescue_env,
        tensorboard_log=tensorboard_dir,
        **ppo_hyperparameters
    )

    rescue_agent.learn(total_timesteps=100)

    print("\n" + "=" * 50)
    print("Rescue Agent Training Complete!")
    print("=" * 50)

    rescue_agent.save(model_path)
    rescue_env.save(env_path)

    #end timer
    end_time = time.time()
    elapsed = timedelta(seconds=int(end_time - start_time))

    print(f"\nTotal training time: {elapsed}\n")
