import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT)

from collections import deque
import cv2
import numpy as np
from stable_baselines3 import PPO
from tqdm import tqdm
import ale_py
import gymnasium as gym
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from demo_code.training.environment_setup import make_eval_env, make_norm_env
from demo_code.training.preprocess import PreprocessSeaquestFrame
from demo_code.training.ensemble import EnsembleAgent
from demo_code.training.output import record_ensemble_agent_different_seed_performance

def evaluate_ensemble(env, ensemble_agent, max_steps, n_eval_episodes=100):

    episode_rewards = []
    episode_penalties = []
    episode_length = []
    for episode in tqdm(range(n_eval_episodes)):
        obs, info = env.reset()
        done = False
        total_reward = 0
        penalty = 0
        total_steps = 0

        for _ in range(max_steps):
            action, _ = ensemble_agent.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_steps += 1
            total_reward += reward
            if reward < 0:
                penalty += 1

            if terminated or truncated:
                break
        episode_length.append(total_steps)         
        episode_rewards.append(total_reward)
        episode_penalties.append(penalty)

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_penalty = np.mean(episode_penalties)
    std_penalty = np.std(episode_penalties)
    mean_length = np.mean(episode_length)
    length_std = np.std(episode_length)
    return mean_reward, std_reward, mean_penalty, std_penalty, mean_length, length_std


def run_eval_ensemble():
    norm_env = make_norm_env()

    combat_agent   = PPO.load("agents_from_project/trained_agent/combat_agent.zip")
    rescue_agent   = PPO.load("agents_from_project/trained_agent/rescue_agent.zip")
    survival_agent = PPO.load(f"agents_from_project/trained_agent/survival_agent.zip")

    combat_norm   = VecNormalize.load("agents_from_project/normalized_env/combat_env_normalize.pkl", norm_env)
    rescue_norm   = VecNormalize.load("agents_from_project/normalized_env/rescue_env_normalize.pkl", norm_env)
    survival_norm = VecNormalize.load("agents_from_project/normalized_env/survival_env_normalize.pkl", norm_env)
    
    ensemble = EnsembleAgent(
    combat_agent,
    rescue_agent,
    survival_agent,
    combat_norm,
    rescue_norm,
    survival_norm,
    w_combat=5,
    w_rescue=0.8,
    w_survival=5
)
    
    for s in [42, 100, 123, 55]:
        env = make_eval_env(seed=s)
        env.training = False

        mean_reward, std_reward, mean_penalty, std_penalty, mean_length, std_length = evaluate_ensemble(
            env,
            ensemble,
            max_steps=10_000_000,
            n_eval_episodes=10
        )

        record_ensemble_agent_different_seed_performance(f"ENSEMBLE -- seed:{s}\nmean reward: {mean_reward}\nstd reward: {std_reward}\nmean penalty: {mean_penalty}\nstd penalty: {std_penalty}\nmean length: {mean_length}\nstd length: {std_length}")

if __name__ == "__main__":
    run_eval_ensemble()