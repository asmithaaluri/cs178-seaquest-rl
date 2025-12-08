import gymnasium as gym

# ===== REWARD BREAKDOWN WRAPPERS =====
# Since the 'info' dictionary returned from taking a step in the environment only tells us the scalar reward and not the breakdowns, these wrappers will allow us to see where the rewards are coming from and how we can weight each one appropriately for the PPO agents.

class RewardBreakdown(gym.Wrapper):
    """
    Reward breakdown for Seaquest without relying on undocumented RAM addresses.
    Infers events ONLY from reward patterns defined in gym doc.
    """
    def __init__(self, env):
        super().__init__(env)
        self.prev_score = 0

        self.ENEMY_REWARD = 20
        self.DIVER_REWARD = 50
        self.SURFACE_REWARD_MIN = 100  # Surfacing reward can increase.

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_score = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Variables to keep track of events that occurred in episode.
        enemies_killed = 0
        divers_rescued = 0
        surfaced = False

        enemy_reward_val = 0
        rescue_reward_val = 0
        oxygen_reward = 0

        # Atari doesn't break down where each reward comes from -- it only gives a
        # scalar reward. We must infer the breakdown of the rewards ourselves.

        if reward > 0:

            if reward == 50:
                divers_rescued = 1
                rescue_reward_val = 50

            elif 20 <= reward <= 40:
                enemies_killed = 1
                enemy_reward_val = reward

            elif reward >= 100:
                surfaced = True
                oxygen_reward = reward

            # Combination of rewards must be broken down.
            else:
                remaining_reward = reward

                if remaining_reward >= 50:
                    divers_rescued = remaining_reward // 50
                    rescue_reward_val = divers_rescued * 50
                    remaining_reward -= rescue_reward_val

                if remaining_reward >= 20:
                    enemies_killed = remaining_reward // 20
                    enemy_reward_val = enemies_killed * 20
                    remaining_reward -= enemy_reward_val

                if remaining_reward > 0:
                    surfaced = True
                    oxygen_reward = remaining_reward

        reward_breakdown = {
            "enemy_killed": enemies_killed,
            "divers_rescued": divers_rescued,
            "surfaced": surfaced,
            "enemy_reward": enemy_reward_val,
            "rescue_reward": rescue_reward_val,
            "oxygen_reward": oxygen_reward,
            "total_reward": reward,
        }

        reward_breakdown["lives"] = self.env.unwrapped.ale.lives()

        info["reward_breakdown"] = reward_breakdown
        self.prev_score += reward

        return obs, reward, terminated, truncated, info
