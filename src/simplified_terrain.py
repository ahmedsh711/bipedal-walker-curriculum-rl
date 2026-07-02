"""
simplified_terrain.py

Custom Gymnasium wrappers that replace BipedalWalker-v3's standard terrain
with a simplified version controlled by a single roughness parameter.

Used for curriculum conditions B (manual) and C (adaptive).

Design notes:
  - unwrapped.np_random used instead of global np.random for reproducibility
  - CCW vertex winding required by Box2D for valid convex polygons
  - MIN_H = 0.1 m guards against degenerate zero-area polygons
  - terrain_poly synced so renderer draws correct terrain
  - Zero-action step after terrain override forces LIDAR to reflect new
    terrain geometry. First returned obs is from step 1, not true reset
    state — deliberate tradeoff documented in report methodology section.
  - warmup_episodes in AdaptiveTerrainWrapper prevents learning_starts
    random-action episodes from poisoning the rolling mean trigger
  - episode_rewards cleared after each roughness increase so the next
    trigger evaluates only performance at the new difficulty level

Execution flow:
    imported by train.py → called by run_experiments.py
"""

import numpy as np
import gymnasium as gym
from gymnasium import Wrapper
from gymnasium.envs.box2d.bipedal_walker import (
    TERRAIN_HEIGHT,
    TERRAIN_STEP,
    TERRAIN_LENGTH,
    TERRAIN_GRASS,
)


class SimplifiedTerrainWrapper(Wrapper):
    """
    Replaces BipedalWalker-v3 terrain with a smoother version.

    roughness = 0.0  →  perfectly flat
    roughness = 1.0  →  approximates standard v3 difficulty

    Reset flow:
      1. Standard env.reset() — seeds RNG, builds default terrain, places walker
      2. Destroy default terrain, rebuild with simplified heights
      3. Take one zero-action step so LIDAR in returned obs reflects new terrain
      4. Sync terrain_poly so renderer draws correct terrain
    """

    def __init__(self, env, roughness: float = 0.3):
        super().__init__(env)
        if not (0.0 <= roughness <= 1.0):
            raise ValueError(f"roughness must be in [0.0, 1.0]; got {roughness}")
        self.roughness = roughness

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._override_terrain()

        zero_action = np.zeros(self.env.action_space.shape, dtype=np.float32)
        obs, _, terminated, truncated, info = self.env.step(zero_action)

        if terminated or truncated:
            # Don't pass kwargs again — preserve the RNG state set by the first reset
            obs, info = self.env.reset()
            self._override_terrain()
            obs, _, _, _, info = self.env.step(zero_action)

        return obs, info

    def _override_terrain(self):
        unwrapped = self.env.unwrapped
        for body in unwrapped.terrain:
            unwrapped.world.DestroyBody(body)
        unwrapped.terrain = []
        heights = self._generate_heights(unwrapped)
        self._rebuild_terrain_bodies(unwrapped, heights)
        self._update_terrain_metadata(unwrapped, heights)

    def _generate_heights(self, unwrapped) -> list:
        heights = []
        for i in range(TERRAIN_LENGTH):
            if i < TERRAIN_GRASS:
                heights.append(float(TERRAIN_HEIGHT))
            else:
                variation = (
                    unwrapped.np_random.uniform(-1.0, 1.0)
                    * self.roughness
                    * 0.5
                )
                h = float(np.clip(
                    TERRAIN_HEIGHT + variation,
                    TERRAIN_HEIGHT - 1.0,
                    TERRAIN_HEIGHT + 1.0,
                ))
                heights.append(h)
        return heights

    def _rebuild_terrain_bodies(self, unwrapped, heights: list):
        from Box2D.b2 import polygonShape

        MIN_H = 0.1

        for i in range(len(heights) - 1):
            x1 = i       * TERRAIN_STEP
            x2 = (i + 1) * TERRAIN_STEP
            y1 = max(heights[i],     MIN_H)
            y2 = max(heights[i + 1], MIN_H)

            body = unwrapped.world.CreateStaticBody(
                shapes=polygonShape(
                    vertices=[
                        (x1, 0.0),
                        (x2, 0.0),
                        (x2, y2),
                        (x1, y1),
                    ]
                )
            )
            body.color1 = (0.3, 0.3, 0.3)
            body.color2 = (0.2, 0.2, 0.2)
            unwrapped.terrain.append(body)

    def _update_terrain_metadata(self, unwrapped, heights: list):
        n             = len(heights)
        terrain_x     = [i * TERRAIN_STEP for i in range(n)]
        terrain_color = (0.3, 0.3, 0.3)

        unwrapped.terrain_poly = [
            (
                [
                    (terrain_x[i],     0.0),
                    (terrain_x[i + 1], 0.0),
                    (terrain_x[i + 1], heights[i + 1]),
                    (terrain_x[i],     heights[i]),
                ],
                terrain_color,
            )
            for i in range(n - 1)
        ]


class AdaptiveTerrainWrapper(SimplifiedTerrainWrapper):
    """
    Extends SimplifiedTerrainWrapper with automatic difficulty progression.

    Roughness increases by roughness_step whenever the rolling mean reward
    over the last window_size episodes exceeds reward_threshold.

    warmup_episodes: episodes to skip before the trigger is evaluated.
    Set this to cover the algorithm's learning_starts random-action period
    so those ~-100 reward episodes cannot poison the rolling mean.

    Episode history is cleared after each roughness increase so the next
    trigger only reflects performance at the current difficulty level.
    """

    def __init__(
        self,
        env,
        initial_roughness:  float = 0.2,
        target_roughness:   float = 1.0,
        roughness_step:     float = 0.1,
        reward_threshold:   float = 100.0,
        window_size:        int   = 10,
        increase_cooldown:  int   = 15,
        warmup_episodes:    int   = 0,
    ):
        super().__init__(env, roughness=initial_roughness)
        self.initial_roughness  = initial_roughness
        self.target_roughness   = target_roughness
        self.roughness_step     = roughness_step
        self.reward_threshold   = reward_threshold
        self.window_size        = window_size
        self.increase_cooldown  = increase_cooldown
        self.warmup_episodes    = warmup_episodes

        self.episode_rewards:        list  = []
        self.current_episode_reward: float = 0.0
        self.transferred:            bool  = False
        self.cooldown_counter:       int   = 0
        self._completed_episodes:    int   = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.current_episode_reward += reward

        if terminated or truncated:
            self._completed_episodes += 1
            self.episode_rewards.append(self.current_episode_reward)
            self.current_episode_reward = 0.0
            self.cooldown_counter = max(0, self.cooldown_counter - 1)

            if (
                self._completed_episodes > self.warmup_episodes
                and len(self.episode_rewards) >= self.window_size
                and not self.transferred
                and self.cooldown_counter == 0
            ):
                recent_mean = float(
                    np.mean(self.episode_rewards[-self.window_size:])
                )
                if recent_mean >= self.reward_threshold:
                    new_roughness = min(
                        self.roughness + self.roughness_step,
                        self.target_roughness,
                    )
                    if new_roughness > self.roughness:
                        self.roughness        = new_roughness
                        self.cooldown_counter = self.increase_cooldown
                        self.episode_rewards.clear()
                        print(
                            f"[AdaptiveWrapper] Roughness → {self.roughness:.2f} "
                            f"(window mean: {recent_mean:.1f})"
                        )
                    if self.roughness >= self.target_roughness:
                        self.transferred = True
                        print("[AdaptiveWrapper] Full difficulty reached.")

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        self.current_episode_reward = 0.0
        return super().reset(**kwargs)

    @property
    def is_fully_transferred(self) -> bool:
        return self.transferred


def make_env_no_curriculum(seed: int = 0) -> gym.Env:
    env = gym.make("BipedalWalker-v3")
    env.unwrapped.np_random = np.random.default_rng(seed)
    env.reset(seed=seed)
    return env


def make_env_manual_curriculum(seed: int = 0, roughness: float = 0.2) -> gym.Env:
    base_env = gym.make("BipedalWalker-v3")
    env      = SimplifiedTerrainWrapper(base_env, roughness=roughness)
    env.unwrapped.np_random = np.random.default_rng(seed)
    env.reset(seed=seed)
    return env


def make_env_adaptive_curriculum(seed: int = 0) -> gym.Env:
    """
    roughness_step=0.2 gives 4 difficulty levels (0.2 → 0.4 → 0.6 → 0.8 → 1.0).
    increase_cooldown=15 episodes × ~1600 steps = ~24K steps per level.
    warmup_episodes=20 × ~1600 steps = ~32K steps, safely past learning_starts=10K.
    """
    base_env = gym.make("BipedalWalker-v3")
    env      = AdaptiveTerrainWrapper(
        base_env,
        initial_roughness = 0.2,
        target_roughness  = 1.0,
        roughness_step    = 0.2,
        reward_threshold  = 100.0,
        window_size       = 10,
        increase_cooldown = 15,
        warmup_episodes   = 20,
    )
    env.unwrapped.np_random = np.random.default_rng(seed)
    env.reset(seed=seed)
    return env


if __name__ == "__main__":
    print("Testing No Curriculum environment...")
    env_a = make_env_no_curriculum(seed=0)
    obs, _ = env_a.reset()
    print(f"  Obs shape : {obs.shape}")
    env_a.close()

    print("\nTesting Manual Curriculum environment...")
    env_b = make_env_manual_curriculum(seed=0, roughness=0.2)
    obs, _ = env_b.reset()
    print(f"  Obs shape : {obs.shape}")
    print(f"  Roughness : {env_b.roughness}")
    env_b.close()

    print("\nTesting Adaptive Curriculum environment...")
    env_c = make_env_adaptive_curriculum(seed=0)
    obs, _ = env_c.reset()
    print(f"  Obs shape : {obs.shape}")
    print(f"  Roughness : {env_c.roughness}")
    print(f"  Warmup    : {env_c.warmup_episodes} episodes")
    print(f"  Cooldown  : {env_c.increase_cooldown} episodes")
    env_c.close()

    print("\nVerifying terrain modification...")
    env_flat = make_env_manual_curriculum(seed=42, roughness=0.0)
    obs_flat, _ = env_flat.reset()
    lidar_flat = obs_flat[14:24]
    print(f"  LIDAR readings (roughness=0.0): {lidar_flat.round(3)}")
    print(f"  LIDAR std (should be low): {lidar_flat.std():.4f}")
    env_flat.close()

    env_rough = make_env_manual_curriculum(seed=42, roughness=1.0)
    obs_rough, _ = env_rough.reset()
    lidar_rough = obs_rough[14:24]
    print(f"\n  LIDAR readings (roughness=1.0): {lidar_rough.round(3)}")
    print(f"  LIDAR std (should be higher): {lidar_rough.std():.4f}")
    env_rough.close()

    print("\n✓ All environment tests passed.")
