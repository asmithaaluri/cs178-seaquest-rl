import time
from datetime import timedelta
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from environment_setup import create_env, ppo_hyperparameters
import os
from output import record_training_log

def train_baseline_agent():
    start_time = time.time()

    results_dir = "demo_code/training/baseline_results"
    os.makedirs(results_dir, exist_ok=True)

    monitor_dir = os.path.join(results_dir, "ppo_seaquest_baseline_monitor")
    tensorboard_dir = os.path.join(results_dir, "ppo_seaquest_baseline_tensorboard")
    model_path = os.path.join(results_dir, "baseline_agent")
    env_path = os.path.join(results_dir, "baseline_env_normalize.pkl")


    record_training_log("baseline", "Creating Baseline Env...")
    record_training_log("baseline", "=" * 50)
    baseline_env = DummyVecEnv([create_env("baseline")])
    baseline_env = VecMonitor(baseline_env, filename=monitor_dir)
    baseline_env = VecNormalize(baseline_env, norm_obs=True, norm_reward=True, clip_reward=10.0)

    record_training_log("baseline", "Training Baseline Agent...")
    record_training_log("baseline", "=" * 50)

    baseline_agent = PPO(
        "CnnPolicy",
        baseline_env,
        tensorboard_log=tensorboard_dir,
        **ppo_hyperparameters
    )

    baseline_agent.learn(total_timesteps=100)
    baseline_agent.save(model_path)

    record_training_log("baseline", "\n" + "=" * 50)
    record_training_log("baseline", "Baseline Agent Training Complete!")
    record_training_log("baseline", "=" * 50)

    baseline_env.save(env_path)

    end_time = time.time()
    elapsed = timedelta(seconds=int(end_time - start_time))
    record_training_log("baseline", f"\nTotal training time: {elapsed}\n")
