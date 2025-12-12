# SeaquestRL

# Install Dependencies
Run `pip install -r requirements.txt`

# Step 1: Demo Code (Training)
Run `python3 demo_code/training/main.py`

This will create 3 directories -- combat_results, rescue_results, and survival_results -- where each have the trained agent zip file, their normalized environment, and their tensorboard logs.

# Step 2: Demo Code (Testing)
## 10 episodes testing
Run `python demo_code/evaluation/evaluation.py`

This will run 10 episodes evaluations on random seed=42 for combat agent, rescue agent, survival agent, and baseline agent. This will also run evaluations on baseline agent on 3 additional random seeds.The evaluation outputs the mean and standard deviation of reward, penalty, and episode length across 10 episodes.

## Plot training curves
Run All the cells in `demo_code\evaluation\plot_training_progress.ipynb`

This ipynb plot learning curves and loss curves of training proccess of combat PPO, rescue PPO, survival PPO, and baseline PPO over 3M timesteps.

