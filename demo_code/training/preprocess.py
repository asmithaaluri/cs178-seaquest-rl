import gymnasium as gym
import numpy as np
import cv2
import numpy as np
from collections import deque

# ===== HANDLE PREPROCESSING =====
# Here, we preprocess the Seaquest frames to be grayscale, 84 pixels by 84 pixels, and stack 4 frames on top of each other to infer the movement of obstacles such as enemy subs and sharks as well as divers.

def preprocess_seaquest_frame(frame):
  # Converting the RGB to Grayscale frame.
  grayscale_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

  # Resize the frame dimensions from 210 * 160 * 3 to 84 * 84
  reduced_dimensions_frame = cv2.resize(grayscale_frame, (84, 84), interpolation=cv2.INTER_AREA)

  # Normalize pixel values to be 0 or 1 instead of numbers 0 to 255 so that agent doesn't get hung up on interpreting this scale.
  normalized_frame = reduced_dimensions_frame / 255.0

  return normalized_frame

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
  