from environment_setup import set_seed, SEED
from combat import train_combat_agent
#from rescue import train_rescue_agent
#from survival import train_survival_agent

def train_all_agents():
    set_seed(SEED)
    train_combat_agent()
    #train_rescue_agent()
    #train_survival_agent()

if __name__ == "__main__":
    train_all_agents()