import random
import ale_py
import numpy as np
from stable_baselines3 import PPO
import torch
import gymnasium as gym
from tqdm import tqdm
import sys, os
import types
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from demo_code.training.preprocess import PreprocessSeaquestFrame
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from demo_code.training.ensemble import EnsembleAgent
from demo_code.training.environment_setup import make_eval_env, make_norm_env
from demo_code.training.output import record_subtask_agent_seed_42_performance, record_baseline_agent_different_seed_performance, record_ensemble_agent_different_seed_performance

SEED = 42

keys = ["combat agent", "rescue agent", "survival agent", "baseline agent"]

def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False

def create_base_agent_env(seed=SEED):
  def _init():
        env = gym.make("ALE/Seaquest-v5", render_mode="rgb_array")
        env = MaxAndSkipEnv(env, skip=4)  # Agent acts every 4 frames
        env = PreprocessSeaquestFrame(env)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
  return _init


def evaluate_agent(env, agent, max_steps, n_eval_episodes):
    episode_rewards = []
    episode_penalties = []
    episode_length = []
    for episode in tqdm(range(n_eval_episodes)):
        obs = env.reset()
        step = 0
        done = False
        total_rewards_ep = 0
        total_penalties_ep = 0
        total_steps = 0

        for step in range(max_steps):
            action, _states = agent.predict(obs)
            observation, reward, done, info = env.step(action)
            total_rewards_ep += reward

            total_steps += 1
            if reward < 0:
                total_penalties_ep += 1

            if done:
                break
            obs = observation
        episode_length.append(total_steps)
        episode_rewards.append(total_rewards_ep)
        episode_penalties.append(total_penalties_ep)

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_penalty = np.mean(episode_penalties)
    std_penalty = np.std(episode_penalties)
    mean_length = np.mean(episode_length)
    length_std = np.std(episode_length)
    return mean_reward, std_reward, mean_penalty, std_penalty, mean_length, length_std

def load_agent():

    combat_agent   = PPO.load("agents_from_project/trained_agent/combat_agent.zip")
    rescue_agent   = PPO.load("agents_from_project/trained_agent/rescue_agent.zip")
    survival_agent = PPO.load(f"agents_from_project/trained_agent/survival_agent.zip")
    baseline_agent = PPO.load(f"agents_from_project/trained_agent/baseline_agent.zip")
    return {"combat agent": combat_agent, "rescue agent": rescue_agent, "survival agent": survival_agent, "baseline agent": baseline_agent}

def get_norm_env():
    combat_env = "agents_from_project/normalized_env/combat_env_normalize.pkl"
    rescue_env = "agents_from_project/normalized_env/rescue_env_normalize.pkl"
    survival_env = "agents_from_project/normalized_env/survival_env_normalize.pkl"
    baseline_env = "agents_from_project/normalized_env/baseline_env_normalize.pkl"
    return {"combat agent": combat_env, "rescue agent": rescue_env, "survival agent": survival_env, "baseline agent": baseline_env}


def evaluate_seed_42_for_subtask_agents(agents, norm_env):
    set_seed(SEED)

    for agent_name in ["combat agent", "rescue agent", "survival agent"]:
        record_subtask_agent_seed_42_performance(f"Evaluation of {agent_name}")
        agent = agents[agent_name]
        norm_env_path = norm_env[agent_name]

        env = DummyVecEnv([create_base_agent_env()])
        env = VecNormalize.load(norm_env_path, env)

        env.training = False
        env.norm_reward = False

        mean_reward, std_reward, mean_penalty, std_penalty, mean_length, std_length = evaluate_agent(env, agent, 10000000, 10)
        record_subtask_agent_seed_42_performance(f"mean reward: {mean_reward}\nstd reward: {std_reward}\nmean penalty: {mean_penalty}\nstd penalty: {std_penalty}\nmean length: {mean_length}\nstd length: {std_length}")

        record_subtask_agent_seed_42_performance("="*50)

def evaluate_different_seeds_for_baseline(baseline_agent, baseline_env_dir, seeds=[42, 100,123, 55]):
    for seed in seeds:
        record_baseline_agent_different_seed_performance("="*50)
        set_seed(seed)
        env = DummyVecEnv([create_base_agent_env(seed)])
        env = VecNormalize.load(baseline_env_dir, env)

        env.training = False
        env.norm_reward = False

        mean_reward, std_reward, mean_penalty, std_penalty, mean_length, std_length = evaluate_agent(env, baseline_agent, 10000000, 10)
        record_baseline_agent_different_seed_performance(f"BASELINE -- seed:{seed}\nmean reward: {mean_reward}\nstd reward: {std_reward}\nmean penalty: {mean_penalty}\nstd penalty: {std_penalty}\nmean length: {mean_length}\nstd length: {std_length}")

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


def evaluate_different_seeds_for_ensemble():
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
        
        record_ensemble_agent_different_seed_performance("="*50)
        record_ensemble_agent_different_seed_performance(f"ENSEMBLE -- seed:{s}\nmean reward: {mean_reward}\nstd reward: {std_reward}\nmean penalty: {mean_penalty}\nstd penalty: {std_penalty}\nmean length: {mean_length}\nstd length: {std_length}")
    
if __name__ == "__main__":
    agents = load_agent()
    # norm_env = get_norm_env()
    # evaluate_seed_42_for_subtask_agents(agents, norm_env)
    # evaluate_different_seeds_for_baseline(agents["baseline agent"], norm_env["baseline agent"])
    evaluate_different_seeds_for_ensemble()
    