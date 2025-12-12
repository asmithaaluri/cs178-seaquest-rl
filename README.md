# SeaquestRL

# Install Dependencies
Run `pip install -r requirements.txt`

# Step 1: Demo Code (Training)
## 1. Train Subtask PPO agents
Run `python3 demo_code/training/main.py`

This will create 4 directories -- combat_results, rescue_results, survival_results, and baseline_results -- where each have the trained agent zip file, their normalized environment, and their tensorboard logs. This is a sample of the training that was done for our agents, but these agents only run for 100 timesteps. 

The training output of each agent can be interpreted by looking at **logs/training_logs** directory. 

All the agents were actually trained for 3 million timesteps. The demo training above is intended to be something short that the TAs can run and reproduce.

## 2. Find optimal weight of ensemble
Run `python3 demo_code/training/ensemble.py`

This will run a study to find optimal weights for the ensemble agent using the agents we trained for 3 million timesteps. This only runs 5 trials due to time constraints of running the code.

At the end of the 5th trial, the best weights that we found from running the 5 trials will be outputted in the terminal where **wc** corresponds to combat, **wr** corresponds to rescue, and **ws** corresponds to survival.

# Step 2: Demo Code (Testing)
## 1. Test Subtask Agent Under Seed=42 and Baseline Agent Under Seeds=42,100,123,55
Run `python3 demo_code/evaluation/evaluation.py`

This will run 10 episodes evaluations on random seed=42 for combat agent, rescue agent, survival agent, and baseline agent. This will also run evaluations on baseline agent on 3 additional random seeds. The evaluation outputs the mean and standard deviation of reward, penalty, and episode length across 10 episodes.

The output of the subtask agents under seed 42 can be viewed in **logs/evaluation/logs/seed_42_log.txt.**

The output of the baseline agent under seeds 42, 100. 123, and 55 can be viewed in **logs/evaluation/logs/baseline_agent_log.txt.**

## 2. Test Ensemble Agent Under Seeds=42,100,123,55
Run `python3 demo_code/evaluation/evaluation_ensemble.py`

This will run 10 episodes evaluations on ensemble agents with different random seeds. The evaluation outputs the mean and standard deviation of reward, penalty, and episode length across 10 episodes.

The output of the baseline agent under seeds 42, 100. 123, and 55 can be viewed in **logs/evaluation/logs/ensemble_agent_log.txt.**

## Step 3: Visualization 
## 1. Plot training curves
Run All the cells in `demo_code\evaluation\plot_training_progress.ipynb`

This ipynb plot learning curves and loss curves of training proccess of combat PPO, rescue PPO, survival PPO, and baseline PPO over 3M timesteps.