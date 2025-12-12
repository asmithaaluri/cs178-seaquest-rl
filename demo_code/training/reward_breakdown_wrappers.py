import gymnasium as gym

# ===== REWARD BREAKDOWN WRAPPERS =====
# Since the 'info' dictionary returned from taking a step in the environment only tells us the scalar reward and not the breakdowns, these wrappers will allow us to see where the rewards are coming from and how we can weight each one appropriately for the PPO agents.

class CombatRewardBreakdown(gym.Wrapper):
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

class RescueRewardBreakdown(gym.Wrapper):
    """
    Reward breakdown for rescue agent
    """
    def __init__(self, env, diver_template, diver_detector_fn):
        super().__init__(env)
        self.prev_score = 0

        #external detector
        self.diver_template = diver_template
        self.diver_detector_fn = diver_detector_fn

        #diver on board number
        self.divers_onboard = 0
        self.prev_divers_onboard = 0

        # Seaquest reward constants
        self.ENEMY_REWARD = 20
        self.DIVER_REWARD = 50
        self.SURFACE_REWARD_MIN = 100

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_score = 0
        self.divers_onboard = 0
        self.prev_divers_onboard = 0

        self.ENEMY_REWARD = 20
        self.DIVER_REWARD = 50
        self.SURFACE_REWARD_MIN = 100
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Default event counts
        enemies_killed = 0
        divers_rescued = 0
        surfaced = False

        enemy_reward_val = 0
        rescue_reward_val = 0
        oxygen_reward = 0


        #detect if there is new divers on board
        self.divers_onboard = self.diver_detector_fn(obs, self.diver_template)
        new_divers_onboard = max(0, self.divers_onboard-self.prev_divers_onboard)

        #reward more on new divers onboard
        if new_divers_onboard > 0:
          rescue_reward_val += 10 * new_divers_onboard

        if reward > 0:

            # RESCUED DIVERS AND SURFACE (reward = 50 * 6) if we get reward for rescueing diver that means the sub surfeaces
            if reward >= self.DIVER_REWARD * 6:
                divers_rescued = 6
                reward_divers = self.DIVER_REWARD * 6
                surfaced = True

                #the rest of the reward if oxygen bonus
                oxygen_reward = reward - reward_divers

                rescue_reward_val += reward_divers
                #update the reward value
                self.ENEMY_REWARD = min(90, self.ENEMY_REWARD + 10) # max is 90
                self.DIVER_REWARD = min(1000, self.DIVER_REWARD + 50) # max is 1000

            # ENEMY KILL (reward = 20–40 typically)
            else:
                enemies_killed = 1
                enemy_reward_val = reward



        reward_breakdown = {
            "enemy_killed": enemies_killed,
            "divers_rescued": divers_rescued,
            "surfaced": surfaced,
            "enemy_reward": enemy_reward_val,
            "rescue_reward": rescue_reward_val,
            "oxygen_reward": oxygen_reward,
            "total_reward": reward,
            "new_divers_onboard": new_divers_onboard
        }

        reward_breakdown["lives"] = self.env.unwrapped.ale.lives()

        info["reward_breakdown"] = reward_breakdown
        self.prev_score += reward
        self.prev_divers_onboard = self.divers_onboard

        return obs, reward, terminated, truncated, info

class SurvivalRewardBreakdown(gym.Wrapper):
    """
    Reward breakdown for Seaquest survival
    """
    def __init__(self, env, find_oxygen_percentage_fn):
        super().__init__(env)
        self.prev_score = 0

        #to calculate oxygen percentage
        self.find_oxygen_percentage_fn = find_oxygen_percentage_fn

        #oxygen record
        self.prev_oxygen = 1
        self.current_oxygen = 1

        # Seaquest reward constants
        self.ENEMY_REWARD = 20
        self.DIVER_REWARD = 50
        self.SURFACE_REWARD_MIN = 100

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_score = 0
        self.prev_oxygen = 1
        self.current_oxygen = 1

        self.ENEMY_REWARD = 20
        self.DIVER_REWARD = 50
        self.SURFACE_REWARD_MIN = 100
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Default event counts
        enemies_killed = 0
        surfaced = False

        enemy_reward_val = 0
        rescue_reward_val = 0
        oxygen_reward = 0


        if reward > 0:
            # RESCUED DIVERS AND SURFACE (reward = 50 * 6) if we get reward for rescueing diver that means the sub surfeaces
            if reward >= self.DIVER_REWARD * 6:
                divers_rescued = 6
                reward_divers = self.DIVER_REWARD * 6
                surface = True

                #the rest of the reward if oxygen bonus
                oxygen_reward = reward - reward_divers

                rescue_reward_val += reward_divers
                #update the reward value
                self.ENEMY_REWARD = min(90, self.ENEMY_REWARD + 10) # max is 90
                self.DIVER_REWARD = min(1000, self.DIVER_REWARD + 50) # max is 1000

            # ENEMY KILL (reward = 20–40 typically)
            else:
                enemies_killed = 1
                enemy_reward_val = reward

        """give partial reward for surfacing"""
        self.current_oxygen =  self.find_oxygen_percentage_fn(obs)
        oxygen_change = self.current_oxygen - self.prev_oxygen
        #if oxygen is increasing, give 3 more reward for oxygen_reward
        if oxygen_change > 0:
          surfaced = True
          oxygen_reward += 4
        elif oxygen_change == 0:
          oxygen_reward -= 2
        #when the oxygen is decreasing
        else:
          if self.current_oxygen <= 0.2:
            oxygen_reward -= 2
          else:
            oxygen_reward += 1

        #if the oxygen percentage if above the threshold, we want to encourage it to stay in sea
        #if the oxygen is below the threshold, also give penalty




        reward_breakdown = {
            "enemy_killed": enemies_killed,
            "surfaced": surfaced,
            "enemy_reward": enemy_reward_val,
            "rescue_reward": rescue_reward_val,
            "oxygen_reward": oxygen_reward,
            "total_reward": reward,
            "oxygen_percentage": self.current_oxygen
        }

        reward_breakdown["lives"] = self.env.unwrapped.ale.lives()

        info["reward_breakdown"] = reward_breakdown
        self.prev_score += reward
        self.prev_oxygen = self.current_oxygen
        return obs, reward, terminated, truncated, info
