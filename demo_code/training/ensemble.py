import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT)

from stable_baselines3.common.utils import obs_as_tensor
import time
from datetime import timedelta
import gymnasium as gym
from matplotlib import pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from demo_code.training.environment_setup import make_eval_env, make_norm_env
import numpy as np
import optuna
import time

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

def create_ensenble_enumerate_weights():
    combat_agent   = PPO.load("agents_from_project/trained_agent/combat_agent.zip")
    rescue_agent   = PPO.load("agents_from_project/trained_agent/rescue_agent.zip")
    survival_agent = PPO.load(f"agents_from_project/trained_agent/survival_agent.zip")

    norm_env = make_norm_env()
    env = make_eval_env()

    combat_norm   = VecNormalize.load("agents_from_project/normalized_env/combat_env_normalize.pkl", norm_env)
    rescue_norm   = VecNormalize.load("agents_from_project/normalized_env/rescue_env_normalize.pkl", norm_env)
    survival_norm = VecNormalize.load("agents_from_project/normalized_env/survival_env_normalize.pkl", norm_env)

    # Freeze them
    for vn in (combat_norm, rescue_norm, survival_norm):
        vn.training = False
        vn.norm_reward = False

    def evaluate_weights(wc, wr, ws, episodes=5):
        ensemble = EnsembleAgent(
            combat_agent,
            rescue_agent,
            survival_agent,
            combat_norm,
            rescue_norm,
            survival_norm,
            w_combat=wc,
            w_rescue=wr,
            w_survival=ws
        )

        env = make_eval_env()
        total = 0

        for _ in range(episodes):
            obs, info = env.reset()
            done = False

            while not done:
                action, _ = ensemble.act(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                done = terminated or truncated

        return total / episodes


    start_time = time.time()

    def timing_callback(study, trial):
        elapsed = time.time() - start_time
        avg_time = elapsed / (trial.number + 1)
        remaining = avg_time * (study._n_trials - (trial.number + 1))

        print(f"Trial {trial.number+1}/{study._n_trials} | "
            f"Elapsed: {elapsed/60:.2f} min | ETA: {remaining/60:.2f} min")


    def objective(trial):
        wc = trial.suggest_float("wc", 0.5, 10.0)
        wr = trial.suggest_float("wr", 0.1, 5.0)
        ws = trial.suggest_float("ws", 0.5, 10.0)

        score = evaluate_weights(wc, wr, ws)
        return score


    study = optuna.create_study(direction="maximize")
    study._n_trials = 75
    study.optimize(objective, n_trials=5, callbacks=[timing_callback])

    print("Best Score:", study.best_value)
    print("Best Params:", study.best_params)


if __name__ == "__main__":
    create_ensenble_enumerate_weights()