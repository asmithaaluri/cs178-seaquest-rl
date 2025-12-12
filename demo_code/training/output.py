import os

def record_training_log(agent_type: str, message: str):
    """
    Output of training combat, rescue, survival, and baseline agents for 100 timesteps are logged to a file.
    Ensures the target directory exists and creates the file if needed.
    """
    dirpath = os.path.join(os.getcwd(), f"logs/training_logs/")
    os.makedirs(dirpath, exist_ok=True)

    path = os.path.join(dirpath, f"{agent_type}_training_log.txt")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{message}\n")

def record_subtask_agent_seed_42_performance(message: str):
    """
    Output of finding optimal weights for ensemble agent.
    Ensures the target directory exists and creates the file if needed.
    """
    dirpath = os.path.join(os.getcwd(), f"logs/evaluation_logs/")
    os.makedirs(dirpath, exist_ok=True)

    path = os.path.join(dirpath, f"subtask_agents_seed_42_log.txt")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{message}\n")

def record_baseline_agent_different_seed_performance(message: str):
    """
    Output of finding optimal weights for ensemble agent.
    Ensures the target directory exists and creates the file if needed.
    """
    dirpath = os.path.join(os.getcwd(), f"logs/evaluation_logs/")
    os.makedirs(dirpath, exist_ok=True)

    path = os.path.join(dirpath, f"baseline_agent_log.txt")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{message}\n")

def record_ensemble_agent_different_seed_performance(message: str):
    """
    Output of finding optimal weights for ensemble agent.
    Ensures the target directory exists and creates the file if needed.
    """
    dirpath = os.path.join(os.getcwd(), f"logs/evaluation_logs/")
    os.makedirs(dirpath, exist_ok=True)

    path = os.path.join(dirpath, f"ensemble_agent_log.txt")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{message}\n")
