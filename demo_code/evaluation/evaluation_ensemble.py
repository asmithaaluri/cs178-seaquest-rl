from collections import deque
import cv2
import numpy as np
from stable_baselines3 import PPO
from tqdm import tqdm
import os, sys
import ale_py
import gymnasium as gym
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv
from stable_baselines3.common.utils import obs_as_tensor
SEED = 42

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

def preprocess_seaquest_frame(frame):
  # Converting the RGB to Grayscale frame.
  grayscale_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

  # Resize the frame dimensions from 210 * 160 * 3 to 84 * 84
  reduced_dimensions_frame = cv2.resize(grayscale_frame, (84, 84), interpolation=cv2.INTER_AREA)

  # Normalize pixel values to be 0 or 1 instead of numbers 0 to 255 so that agent doesn't get hung up on interpreting this scale.
  normalized_frame = reduced_dimensions_frame / 255.0

  return normalized_frame


class EnsembleAgent:
    def __init__(self,
                 combat_agent,
                 rescue_agent,
                 survival_agent,
                 combat_norm,
                 rescue_norm,
                 survival_norm,
                 w_combat=1.0,
                 w_rescue=1.0,
                 w_survival=1.0):

        self.combat_agent   = combat_agent
        self.rescue_agent   = rescue_agent
        self.survival_agent = survival_agent

        # VecNormalize stats for each PPO model
        self.combat_norm   = combat_norm
        self.rescue_norm   = rescue_norm
        self.survival_norm = survival_norm

        self.w_combat   = w_combat
        self.w_rescue   = w_rescue
        self.w_survival = w_survival

        self.n_actions = combat_agent.action_space.n

    # --- normalize helper ---
    def normalize(self, vecnorm, obs_np):
        obs_batch = obs_np[None, ...]          # add batch dim
        return vecnorm.normalize_obs(obs_batch.copy())[0]

    # --- get policy distribution ---
    def _get_probs(self, model, vecnorm, obs_np):
        obs_norm = self.normalize(vecnorm, obs_np)
        obs_tensor = obs_as_tensor(obs_norm[None, ...], model.policy.device)
        dist = model.policy.get_distribution(obs_tensor)
        return dist.distribution.probs.detach().cpu().numpy()[0]

    # --- main decision ---
    def act(self, obs_np):
        p_combat   = self._get_probs(self.combat_agent,   self.combat_norm,   obs_np)
        p_rescue   = self._get_probs(self.rescue_agent,   self.rescue_norm,   obs_np)
        p_survival = self._get_probs(self.survival_agent, self.survival_norm, obs_np)

        combined = (
            self.w_combat   * p_combat +
            self.w_rescue   * p_rescue +
            self.w_survival * p_survival
        )
        combined /= combined.sum()

        action = int(np.argmax(combined))
        return action, combined
    
class PreprocessSeaquestFrame(gym.Wrapper):
  def __init__(self, env):
    super().__init__(env)
    self.frame_stack = deque(maxlen=4)

    # Stack 4 frames on top of each other to infer movement of obstacles.
    self.observation_space = gym.spaces.Box(
            low=0, high=1,
            shape=(4, 84, 84),
            dtype=np.float32
        )

  def render(self, *args, **kwargs):
      return self.env.render(*args, **kwargs)

  def reset(self, **kwargs):
      observation, info = self.env.reset(**kwargs)
      rgb = self.env.render()
      info["raw_rgb"] = rgb

      processed_frame = preprocess_seaquest_frame(observation)

      for _ in range(4):
          self.frame_stack.append(processed_frame)

      return np.array(self.frame_stack), info

  def step(self, action):
    observation, reward, terminated, truncated, info = self.env.step(action)
    rgb = self.env.render()       
    info["raw_rgb"] = rgb

    processed_frame = preprocess_seaquest_frame(observation)
    self.frame_stack.append(processed_frame)

    return np.array(self.frame_stack), reward, terminated, truncated, info
  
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
    env = make_eval_env(seed=42)
    env.training = False

    mean_r, std_r, mean_p, std_p, mean_l, std_l = evaluate_ensemble(
        env,
        ensemble,
        max_steps=10_000_000,
        n_eval_episodes=10
    )

    print("Ensemble Agent Score for SEED=42:", mean_r)
    print("Std:", std_r)
    print("Penalties:", mean_p)
    print("mean episode lengt: ", mean_l)
    print('Std of episode length: ', std_l)



    env = make_eval_env(seed=100)
    env.training = False

    mean_r, std_r, mean_p, std_p, mean_l, std_l = evaluate_ensemble(
        env,
        ensemble,
        max_steps=10_000_000,
        n_eval_episodes=10
    )

    print("Ensemble Agent Score for SEED=100:", mean_r)
    print("Std:", std_r)
    print("Penalties:", mean_p)
    print("mean episode lengt: ", mean_l)
    print('Std of episode length: ', std_l)


    env = make_eval_env(seed=123)
    env.training = False

    mean_r, std_r, mean_p, std_p,mean_l,std_l = evaluate_ensemble(
    env,
    ensemble,
    max_steps=10_000_000,
    n_eval_episodes=10
    )   

    print("Ensemble Agent Score for SEED=123:", mean_r)
    print("Std:", std_r)
    print("Penalties:", mean_p)
    print("mean episode lengt: ", mean_l)
    print('Std of episode length: ', std_l)



    env = make_eval_env(seed=55)
    env.training = False

    mean_r, std_r, mean_p, std_p, mean_l, std_l = evaluate_ensemble(
        env,
        ensemble,
        max_steps=10_000_000,
        n_eval_episodes= 10
    )

    print("Ensemble Agent Score for SEED=55:", mean_r)
    print("Std:", std_r)
    print("Penalties:", mean_p)
    print("mean episode lengt: ", mean_l)
    print('Std of episode length: ', std_l)

if __name__ == "__main__":
    run_eval_ensemble()