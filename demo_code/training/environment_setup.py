import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT)

import gymnasium as gym
from matplotlib import pyplot as plt
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv
import numpy as np
import torch
import random
from demo_code.training.preprocess import PreprocessSeaquestFrame
from demo_code.training.reward_breakdown_wrappers import CombatRewardBreakdown, RescueRewardBreakdown, SurvivalRewardBreakdown
from demo_code.training.rescue_utils import count_objects_in_lower_frame, create_template
from demo_code.training.survival_utils import find_oxygen_percentage
import ale_py
from stable_baselines3.common.vec_env import DummyVecEnv

# ===== ENVIRONMENT SETUP =====
# Because PPO is on-policy, each agent must collect its own transitions. They can't share the same env since we'll be modifying each env per agent.
SEED = 42

ppo_hyperparameters = {
    "learning_rate": 1e-4,
    "n_steps": 256,
    "batch_size": 256,
    "n_epochs": 4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "verbose": 1,
    "seed": SEED,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "policy_kwargs": dict(normalize_images=False)
}

def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False

def create_env(agent_mode: str, seed=SEED):
  def _init():
        from combat import CombatRewardWrapper
        from rescue import RescueRewardWrapper
        from survival import SurvivalRewardWrapper

        env = gym.make("ALE/Seaquest-v5", render_mode="rgb_array")
        env = MaxAndSkipEnv(env, skip=4)  # Agent acts every 4 frames

        if agent_mode == "combat":
          env = CombatRewardBreakdown(env)
          env = CombatRewardWrapper(env)
        elif agent_mode == 'rescue':
          dir = os.path.dirname(__file__)
          template_path = os.path.join(dir, "diver_template.jpg")
          diver_template = create_template(template_path)
          # plt.figure(figsize=(2,2))
          # plt.imshow(diver_template, cmap='gray')
          # plt.axis("off")
          # plt.title("Diver Template (HUD)")
          # plt.show()
    
          env = RescueRewardBreakdown(env, diver_template, count_objects_in_lower_frame)
          env = RescueRewardWrapper(env)
        elif agent_mode == 'survival':
          env = SurvivalRewardBreakdown(env, find_oxygen_percentage)
          env = SurvivalRewardWrapper(env)
        elif agent_mode == 'baseline':
          pass

        env = PreprocessSeaquestFrame(env)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
  return _init

def make_eval_env(seed=SEED):
    env = gym.make("ALE/Seaquest-v5", render_mode="rgb_array")
    env = MaxAndSkipEnv(env, skip=4)
    env = PreprocessSeaquestFrame(env)
    env.reset(seed=seed)
    return env

def make_norm_env(seed=SEED):
    def _init():
        env = gym.make("ALE/Seaquest-v5", render_mode="rgb_array")
        env = MaxAndSkipEnv(env, skip=4)
        env = PreprocessSeaquestFrame(env)
        env.reset(seed=seed)
        return env
    return DummyVecEnv([_init])