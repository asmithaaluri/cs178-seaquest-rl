import os

def record_training_log(agent_type: str, message: str):
    """
    Output of training combat, rescue, survival, and baseline agents for 100 timesteps are logged to a file.
    Ensures the target directory exists and creates the file if needed.
    """
    from datetime import datetime

    dirpath = os.path.join(os.getcwd(), f"logs/training_logs/")
    os.makedirs(dirpath, exist_ok=True)

    path = os.path.join(dirpath, f"{agent_type}_training_log")
    ts = datetime.now().isoformat(sep=" ", timespec="seconds")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {message}\n")
