"""Environment factory for ViZDoom experiments.
Implemented by me
"""

import os
import gymnasium as gym
import vizdoom.gymnasium_wrapper 
import numpy as np
from gymnasium.wrappers import (
    GrayScaleObservation,
    ResizeObservation,
    FrameStack,
    TimeLimit,
)
from stable_baselines3.common.monitor import Monitor


class LazyFramesToNumpy(gym.ObservationWrapper):
    def observation(self, obs):
        return np.array(obs)

class ExtractImageFromDict(gym.ObservationWrapper):
    """Extract 'screen' key from Dict observation space."""

    def __init__(self, env):
        super().__init__(env)
        assert isinstance(env.observation_space, gym.spaces.Dict), \
            "Expected Dict observation space"
        screen_space = env.observation_space["screen"]
        self.observation_space = screen_space

    def observation(self, obs):
        return obs["screen"]


class EnsureChannelLast(gym.ObservationWrapper):
    """Ensure observation is in HWC format."""

    def __init__(self, env):
        super().__init__(env)
        obs_space = env.observation_space
        shape = obs_space.shape
        if len(shape) == 3 and shape[0] in (1, 3, 4) and shape[0] < shape[1]:
            # CHW → HWC
            h, w = shape[1], shape[2]
            c = shape[0]
            self.observation_space = gym.spaces.Box(
                low=0, high=255, shape=(h, w, c), dtype=obs_space.dtype
            )
            self._transpose = True
        else:
            self._transpose = False

    def observation(self, obs):
        if self._transpose:
            return np.transpose(obs, (1, 2, 0))
        return obs


class SqueezeChannelDim(gym.ObservationWrapper):
    """Remove trailing channel dim of size 1: (H, W, 1) → (H, W).

    Needed so that FrameStack produces (N, H, W) — a 3D tensor
    compatible with SB3's CnnPolicy (expects C, H, W).
    """

    def __init__(self, env):
        super().__init__(env)
        shape = env.observation_space.shape
        assert len(shape) == 3 and shape[-1] == 1, \
            f"Expected (H, W, 1), got {shape}"
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=shape[:-1], dtype=env.observation_space.dtype
        )

    def observation(self, obs):
        return obs.squeeze(-1)


class SkipFrame(gym.Wrapper):
    """Repeat action for N frames, accumulate reward."""

    def __init__(self, env, skip: int):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


def make_env(
    scenario: str,
    seed: int,
    img_size: int,
    frame_stack: int,
    frame_skip: int,
    log_path: str = None,
    render_mode: str = None,
) -> gym.Env:
    """Create a fully preprocessed ViZDoom environment.

    Wrapper pipeline:
      1. Base ViZDoom gym env
      2. ExtractImageFromDict  → (H, W, C)
      3. EnsureChannelLast     → (H, W, C) guaranteed
      4. GrayScaleObservation  → (H, W, 1)
      5. ResizeObservation     → (84, 84, 1)
      6. SqueezeChannelDim     → (84, 84)
      7. SkipFrame             → repeats actions
      8. TimeLimit(2100)       → episode cap
      9. FrameStack(4)         → (4, 84, 84)  ← SB3 reads as (C, H, W)
     10. Monitor               → logs rewards
    """
    print(scenario)
    print([env for env in gym.registry.keys() if "Vizdoom" in env])
    env = gym.make(scenario, render_mode=render_mode)
    env.reset(seed=seed)

    env = ExtractImageFromDict(env)
    env = EnsureChannelLast(env)
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, (img_size, img_size))
    env = SqueezeChannelDim(env)
    env = SkipFrame(env, skip=frame_skip)
    env = TimeLimit(env, max_episode_steps=2100)
    env = FrameStack(env, num_stack=frame_stack)

    if log_path is not None:
        os.makedirs(log_path, exist_ok=True)
        env = Monitor(env, filename=os.path.join(log_path, "monitor"))
    env = LazyFramesToNumpy(env) 
    return env
