"""
train.py

Single-model training for the BipedalWalker curriculum learning project.

Design decisions:
  - All five algorithms use rl-baselines3-zoo tuned hyperparameters
  - SAC/TD3/TQC train on GPU; PPO/A2C train on CPU
  - TQC (Truncated Quantile Critics) is a distributional off-policy method
    from sb3-contrib that combines SAC's entropy framework with quantile
    regression for more stable Q-value estimation
  - A2C uses VecNormalize (obs + reward normalisation) matching zoo normalize:true
  - Manual curriculum: Phase 1 on simplified terrain, Phase 2 on standard v3
  - Adaptive curriculum: automatic difficulty progression via AdaptiveTerrainWrapper
  - Early stopping when mean eval reward reaches 300 (BipedalWalker solved threshold)
  - Eval environment is always standard BipedalWalker-v3 with deterministic=True

Manual curriculum design:
  - Phase 1 runs for exactly MANUAL_TRANSFER_TIMESTEPS steps
  - Phase 2 runs for (total_timesteps - MANUAL_TRANSFER_TIMESTEPS) steps
  - Phase 2 gradient updates are gated by a 10K-step learning_starts delay
    to prevent immediate updates on an empty replay buffer after phase transition
  - A2C VecNormalize obs_rms is transferred Phase 1 → Phase 2;
    ret_rms is intentionally NOT transferred (return distributions differ)
  - Phase 2 EvalCallback is initialised with Phase 1's best reward so early
    Phase 2 evals cannot overwrite a good Phase 1 checkpoint

Resumption:
  - Single-phase: resumes from latest checkpoint in checkpoints/
  - Manual Phase 1: same checkpoint scan; phase1_model.zip marks completion
  - Manual Phase 2: phase1_model.zip signals Phase 1 is done;
    Phase 2 checkpoint scan uses after_steps=phase1_steps to avoid confusion

Note on replay buffer and checkpoints:
  SB3's CheckpointCallback does not save the replay buffer by default.
  After loading any checkpoint the buffer is empty, so SAC/TD3 will spend
  learning_starts steps collecting transitions before gradient updates resume.
  The Phase 2 learning_starts delay is set explicitly to handle this cleanly.
"""

import os
import pickle
import torch
import numpy as np
import gymnasium as gym
from copy import deepcopy
from typing import Union

from stable_baselines3 import PPO, SAC, TD3, A2C
from sb3_contrib import TQC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    StopTrainingOnRewardThreshold,
)
from simplified_terrain import (
    make_env_no_curriculum,
    make_env_manual_curriculum,
    make_env_adaptive_curriculum,
)

# ── Constants ──────────────────────────────────────────────────────────────────
TOTAL_TIMESTEPS           = 5_000_000
MANUAL_TRANSFER_TIMESTEPS = 300_000
EVAL_FREQ                 = 10_000
EVAL_EPISODES             = 30
CHECKPOINT_FREQ           = 500_000
SOLVED_REWARD_THRESHOLD   = 300.0

ALGORITHMS = {
    "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
    "A2C": A2C,
    "TQC": TQC,
}

GPU_ALGORITHMS      = {"SAC", "TD3", "TQC"}
NEEDS_VEC_NORMALIZE = {"A2C"}


# ── Learning rate schedule ─────────────────────────────────────────────────────

def _linear_schedule(initial_value: float, floor: float = 0.0):
    """Linear decay from initial_value to floor over training."""
    def _schedule(progress_remaining: float) -> float:
        return max(floor, progress_remaining * initial_value)
    return _schedule


# ── Hyperparameters (zoo-aligned, single-env) ──────────────────────────────────
#
# All values taken directly from rl-baselines3-zoo BipedalWalker-v3 configs.
# Documented deviations from zoo (single-env adaptations only):
#
# PPO:  gamma=0.99 instead of zoo's 0.999, which is calibrated for n_envs=32.
#       At n_envs=1 with long episodes, 0.99 is more appropriate.
#
# SAC:  train_freq=8/gradient_steps=8 instead of zoo's 64/64.
#       Total gradient steps over 5M env steps are identical (5M either way).
#       More frequent updates improve responsiveness to the curriculum.
#
# TD3:  train_freq=8/gradient_steps=8 instead of zoo's 1/1 — same total steps.
#       batch_size=256 instead of SB3 default (100) — larger batches are more
#       stable and this is consistent with SAC/TQC batch size.
#
# A2C:  n_steps=16 instead of zoo's 8. Zoo uses n_envs=16 giving effective
#       batch=128; at n_envs=1 we double n_steps to partially compensate.
#
# TQC:  train_freq=8/gradient_steps=8 instead of zoo's 64/64 — same reasoning
#       as SAC above.
#
HYPERPARAMS = {
    "PPO": dict(
        n_steps       = 2048,
        batch_size    = 64,
        n_epochs      = 10,
        learning_rate = 3e-4,
        clip_range    = 0.18,
        ent_coef      = 0.0,
        vf_coef       = 0.5,
        max_grad_norm = 0.5,
        gae_lambda    = 0.95,
        gamma         = 0.99,
    ),
    "SAC": dict(
        learning_rate   = 7.3e-4,
        buffer_size     = 300_000,
        batch_size      = 256,
        gamma           = 0.98,
        tau             = 0.02,
        train_freq      = 8,
        gradient_steps  = 8,
        learning_starts = 10_000,
        ent_coef        = "auto",
        use_sde         = True,
        sde_sample_freq = 64,
        policy_kwargs   = dict(log_std_init=-3, net_arch=[400, 300]),
    ),
    "TD3": dict(
        learning_rate       = 1e-3,
        buffer_size         = 200_000,
        batch_size          = 256,
        gamma               = 0.98,
        tau                 = 0.005,
        train_freq          = 8,
        gradient_steps      = 8,
        policy_delay        = 2,
        target_policy_noise = 0.2,
        target_noise_clip   = 0.5,
        learning_starts     = 10_000,
        policy_kwargs       = dict(net_arch=[400, 300]),
    ),
    "A2C": dict(
        n_steps       = 16,
        gamma         = 0.99,
        gae_lambda    = 0.9,
        ent_coef      = 0.0,
        vf_coef       = 0.4,
        max_grad_norm = 0.5,
        learning_rate = _linear_schedule(9.6e-4),
        use_rms_prop  = True,
        use_sde       = True,
        policy_kwargs = dict(log_std_init=-2, ortho_init=False),
    ),
    # TQC: zoo config for BipedalWalker-v3 (hyperparams/tqc.yml).
    # Identical to SAC except quantile regression replaces MSE for Q-values.
    # top_quantiles_to_drop_per_net=2 is the zoo default (drops the highest
    # quantiles from each critic, reducing overestimation bias).
    "TQC": dict(
        learning_rate                = 7.3e-4,
        buffer_size                  = 300_000,
        batch_size                   = 256,
        gamma                        = 0.98,
        tau                          = 0.02,
        train_freq                   = 8,
        gradient_steps               = 8,
        learning_starts              = 10_000,
        ent_coef                     = "auto",
        use_sde                      = True,
        sde_sample_freq              = 64,
        top_quantiles_to_drop_per_net = 2,
        policy_kwargs                = dict(log_std_init=-3, net_arch=[400, 300]),
    ),
}

# ── Hardcore hyperparameters (zoo BipedalWalkerHardcore-v3 configs) ────────────
#
# Hardcore is a substantially harder environment and requires different
# hyperparameters from standard v3. All values taken directly from zoo
# BipedalWalkerHardcore-v3 entries. Single-env adaptations noted below.
#
# Key differences from standard v3:
#   - All off-policy: larger buffer (1M), scheduled LR, gamma=0.99
#   - PPO: ent_coef=0.001 (not 0.0), lin_2.5e-4 schedule, lin_0.2 clip_range
#   - SAC: ent_coef=0.005 fixed (not auto), tau=0.01, train_freq=1
#   - TD3: lin_7e-4 scheduled LR, buffer=1M, train_freq=1
#   - TQC: tau=0.01, buffer=1M, train_freq=1
#   - A2C: ent_coef=0.001, lin_0.0008 LR (different from standard lin_0.00096)
#
HARDCORE_HYPERPARAMS = {
    "PPO": dict(
        n_steps       = 2048,
        batch_size    = 64,
        n_epochs      = 10,
        learning_rate = _linear_schedule(2.5e-4),
        clip_range    = _linear_schedule(0.2),
        ent_coef      = 0.001,
        vf_coef       = 0.5,
        max_grad_norm = 0.5,
        gae_lambda    = 0.95,
        gamma         = 0.99,
    ),
    "SAC": dict(
        learning_rate   = _linear_schedule(7.3e-4),
        buffer_size     = 1_000_000,
        batch_size      = 256,
        gamma           = 0.99,
        tau             = 0.01,
        train_freq      = 8,
        gradient_steps  = 8,
        learning_starts = 10_000,
        ent_coef        = 0.005,
        policy_kwargs   = dict(net_arch=[400, 300]),
    ),
    "TD3": dict(
        learning_rate       = _linear_schedule(7e-4),
        buffer_size         = 1_000_000,
        batch_size          = 256,
        gamma               = 0.99,
        tau                 = 0.005,
        train_freq          = 8,
        gradient_steps      = 8,
        policy_delay        = 2,
        target_policy_noise = 0.2,
        target_noise_clip   = 0.5,
        learning_starts     = 10_000,
        policy_kwargs       = dict(net_arch=[400, 300]),
    ),
    "A2C": dict(
        n_steps       = 16,
        gamma         = 0.99,
        gae_lambda    = 0.9,
        ent_coef      = 0.001,
        vf_coef       = 0.4,
        max_grad_norm = 0.5,
        learning_rate = _linear_schedule(8e-4),
        use_rms_prop  = True,
        use_sde       = True,
        policy_kwargs = dict(log_std_init=-2, ortho_init=False),
    ),
    "TQC": dict(
        learning_rate                = _linear_schedule(7.3e-4),
        buffer_size                  = 1_000_000,
        batch_size                   = 256,
        gamma                        = 0.99,
        tau                          = 0.01,
        train_freq                   = 8,
        gradient_steps               = 8,
        learning_starts              = 10_000,
        ent_coef                     = "auto",
        use_sde                      = True,
        sde_sample_freq              = 64,
        top_quantiles_to_drop_per_net = 2,
        policy_kwargs                = dict(log_std_init=-3, net_arch=[400, 300]),
    ),
}


# ══════════════════════════════════════════════════════════════════════════════
# Resumption helpers
# ══════════════════════════════════════════════════════════════════════════════

def _find_latest_checkpoint(
    model_dir:   str,
    run_name:    str,
    after_steps: int = 0,
) -> tuple:
    """
    Returns (checkpoint_path, steps) for the latest checkpoint above after_steps,
    or (None, 0) if none exists. after_steps separates Phase 1 from Phase 2 scans.
    """
    checkpoint_dir = os.path.join(model_dir, "checkpoints")
    if not os.path.isdir(checkpoint_dir):
        return None, 0

    best_path  = None
    best_steps = 0

    for fname in os.listdir(checkpoint_dir):
        if not (fname.startswith(run_name) and fname.endswith("_steps.zip")):
            continue
        try:
            steps = int(fname[len(run_name) + 1 : -len("_steps.zip")])
        except ValueError:
            continue
        if steps > best_steps and steps > after_steps:
            best_steps = steps
            best_path  = os.path.join(checkpoint_dir, fname)

    if best_path:
        print(f"  [Resume] Checkpoint: {os.path.basename(best_path)} ({best_steps:,} steps)")

    return best_path, best_steps


def _load_vecnorm_stats(model_dir: str) -> tuple:
    """Loads obs_rms and ret_rms from vecnormalize.pkl. Returns (None, None) if absent."""
    vn_path = os.path.join(model_dir, "vecnormalize.pkl")
    if not os.path.exists(vn_path):
        return None, None
    try:
        with open(vn_path, "rb") as fh:
            vn = pickle.load(fh)
        return deepcopy(vn.obs_rms), deepcopy(vn.ret_rms)
    except Exception as exc:
        print(f"  [Warning] Could not load VecNormalize stats: {exc}")
        return None, None


# ══════════════════════════════════════════════════════════════════════════════
# Environment factories
# ══════════════════════════════════════════════════════════════════════════════

def _make_train_thunk(condition: str, seed: int, log_dir: str):
    """Named thunk — captures arguments by value, avoids lambda closure bug."""
    def _thunk():
        os.makedirs(log_dir, exist_ok=True)
        if condition == "no_curriculum":
            env = make_env_no_curriculum(seed=seed)
        elif condition == "manual":
            env = make_env_manual_curriculum(seed=seed, roughness=0.2)
        elif condition == "adaptive":
            env = make_env_adaptive_curriculum(seed=seed)
        elif condition == "hardcore":
            env = gym.make("BipedalWalker-v3", hardcore=True)
            env.reset(seed=seed)
        else:
            raise ValueError(f"Unknown condition: '{condition}'")
        return Monitor(env, log_dir)
    return _thunk


def _make_std_v3_thunk(seed: int, log_dir: str = ""):
    """
    Phase 2 standard v3 thunk. Uses seed+1 so Phase 2 terrain is genuinely
    novel and the agent cannot memorise Phase 1 layouts.
    """
    def _thunk():
        env = gym.make("BipedalWalker-v3")
        env.reset(seed=seed + 1)
        return Monitor(env, log_dir) if log_dir else Monitor(env)
    return _thunk


def make_monitored_env(
    condition: str,
    seed:      int,
    log_dir:   str,
    algo_name: str = "",
) -> Union[DummyVecEnv, VecNormalize]:
    """Single-worker vectorised training environment. A2C gets VecNormalize."""
    vec_env = DummyVecEnv([_make_train_thunk(condition, seed, log_dir)])
    if algo_name in NEEDS_VEC_NORMALIZE:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    return vec_env


def _make_eval_env(algo_name: str = "") -> Union[DummyVecEnv, VecNormalize]:
    """
    Standard v3 evaluation environment — always standard v3 for fair comparison.
    A2C: VecNormalize with training=False so eval does not update running stats.
    EvalCallback calls sync_envs_normalization() automatically before each eval.
    """
    vec_env = DummyVecEnv([lambda: Monitor(gym.make("BipedalWalker-v3"))])
    if algo_name in NEEDS_VEC_NORMALIZE:
        vec_env = VecNormalize(
            vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False,
        )
    return vec_env


# ══════════════════════════════════════════════════════════════════════════════
# Model factory
# ══════════════════════════════════════════════════════════════════════════════

def make_model(
    algo_name: str,
    env:       Union[DummyVecEnv, VecNormalize],
    log_dir:   str,
    seed:      int,
    device:    str,
    hyperparams: dict = None,
) -> Union[PPO, SAC, TD3, A2C]:
    """Fresh model with zoo-tuned hyperparameters. TD3 gets NormalActionNoise."""
    params = hyperparams if hyperparams is not None else HYPERPARAMS[algo_name]
    kwargs = dict(
        policy          = "MlpPolicy",
        env             = env,
        verbose         = 1,
        tensorboard_log = log_dir,
        seed            = seed,
        device          = device,
        **params,
    )
    if algo_name == "TD3":
        n_actions = env.action_space.shape[-1]
        kwargs["action_noise"] = NormalActionNoise(
            mean  = np.zeros(n_actions),
            sigma = 0.1 * np.ones(n_actions),
        )
    return ALGORITHMS[algo_name](**kwargs)

# ══════════════════════════════════════════════════════════════════════════════
# Callback factory
# ══════════════════════════════════════════════════════════════════════════════

def _make_callbacks(
    eval_env:          Union[DummyVecEnv, VecNormalize],
    model_dir:         str,
    eval_log_dir:      str,
    run_name:          str,
    initial_best_mean: float = -np.inf,
) -> list:
    """
    Returns [EvalCallback, CheckpointCallback] for one training phase.

    initial_best_mean: set to Phase 1's best reward when building Phase 2
    callbacks so early Phase 2 evals cannot overwrite a good Phase 1 model.
    """
    stop_on_solve = StopTrainingOnRewardThreshold(
        reward_threshold = SOLVED_REWARD_THRESHOLD,
        verbose          = 1,
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path = f"{model_dir}/best",
        log_path             = eval_log_dir,
        eval_freq            = EVAL_FREQ,
        n_eval_episodes      = EVAL_EPISODES,
        deterministic        = True,
        render               = False,
        verbose              = 1,
        callback_on_new_best = stop_on_solve,
    )
    eval_callback.best_mean_reward = initial_best_mean

    checkpoint_callback = CheckpointCallback(
        save_freq   = CHECKPOINT_FREQ,
        save_path   = f"{model_dir}/checkpoints",
        name_prefix = run_name,
        verbose     = 1,
    )
    return [eval_callback, checkpoint_callback]


# ══════════════════════════════════════════════════════════════════════════════
# VecNormalize save helper
# ══════════════════════════════════════════════════════════════════════════════

def _save_vecnormalize(
    model:     Union[PPO, SAC, TD3, A2C],
    model_dir: str,
    algo_name: str,
) -> None:
    """Saves VecNormalize stats to disk. Must be called before closing the env."""
    if algo_name not in NEEDS_VEC_NORMALIZE:
        return
    vec_norm = model.get_vec_normalize_env()
    if vec_norm is not None:
        vn_path = os.path.join(model_dir, "vecnormalize.pkl")
        vec_norm.save(vn_path)
        print(f"  ✓ VecNormalize stats saved → {vn_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Main training function
# ══════════════════════════════════════════════════════════════════════════════

def train(
    algo_name:      str,
    condition:      str,
    seed:           int,
    timesteps:      int = TOTAL_TIMESTEPS,
    model_base_dir: str = "models",
) -> str:
    """
    Trains one model. Resumes from latest checkpoint if interrupted.

    Returns path to saved final model (without .zip extension).

    Side effect (A2C): saves {model_dir}/vecnormalize.pkl for evaluate.py.
    Side effect (manual): saves {model_dir}/phase1_model.zip as Phase 1 marker.
    """
    print(f"\n{'='*60}")
    print(f"  Algorithm : {algo_name}")
    print(f"  Condition : {condition}")
    print(f"  Seed      : {seed}")
    print(f"  Timesteps : {timesteps:,}")
    if algo_name in NEEDS_VEC_NORMALIZE:
        print(f"  VecNorm   : enabled (obs + reward)")
    print(f"{'='*60}\n")

    run_name     = f"{algo_name}_{condition}_seed{seed}"
    log_dir      = f"logs/{run_name}"
    model_dir    = os.path.join(model_base_dir, run_name)
    eval_log_dir = f"eval_logs/{run_name}"
    os.makedirs(model_dir,    exist_ok=True)
    os.makedirs(eval_log_dir, exist_ok=True)

    device = (
        "cuda"
        if torch.cuda.is_available() and algo_name in GPU_ALGORITHMS
        else "cpu"
    )
    print(f"  Device    : {device.upper()}")
    if device == "cuda":
        print(f"  GPU       : {torch.cuda.get_device_name(0)}")

    eval_env = _make_eval_env(algo_name)

    # ══════════════════════════════════════════════════════════════════════════
    # Manual curriculum
    # ══════════════════════════════════════════════════════════════════════════
    if condition == "manual":

        phase1_marker   = os.path.join(model_dir, "phase1_model.zip")
        phase1_complete = os.path.exists(phase1_marker)

        # ── Phase 1: simplified terrain ────────────────────────────────────────
        if not phase1_complete:
            ckpt_path, ckpt_steps = _find_latest_checkpoint(model_dir, run_name)
            p1_remaining          = max(0, MANUAL_TRANSFER_TIMESTEPS - ckpt_steps)

            print(
                f"[ManualCurriculum] Phase 1: Simplified terrain "
                f"({p1_remaining:,} of {MANUAL_TRANSFER_TIMESTEPS:,} steps remaining)"
            )

            train_env_p1 = make_monitored_env("manual", seed, log_dir, algo_name)
            callbacks_p1 = _make_callbacks(eval_env, model_dir, eval_log_dir, run_name)

            if ckpt_path is not None and p1_remaining > 0:
                model = ALGORITHMS[algo_name].load(ckpt_path, env=train_env_p1, device=device)
                model.learn(
                    total_timesteps     = p1_remaining,
                    callback            = callbacks_p1,
                    tb_log_name         = run_name,
                    progress_bar        = True,
                    reset_num_timesteps = False,
                )
            elif ckpt_path is not None and p1_remaining == 0:
                print(f"  [Resume] Phase 1 already at target ({ckpt_steps:,} steps).")
                model = ALGORITHMS[algo_name].load(ckpt_path, env=train_env_p1, device=device)
            else:
                model = make_model(algo_name, train_env_p1, log_dir, seed, device, HYPERPARAMS[algo_name])
                model.learn(
                    total_timesteps     = MANUAL_TRANSFER_TIMESTEPS,
                    callback            = callbacks_p1,
                    tb_log_name         = run_name,
                    progress_bar        = True,
                    reset_num_timesteps = True,
                )

            p1_obs_rms = (
                deepcopy(train_env_p1.obs_rms)
                if isinstance(train_env_p1, VecNormalize) else None
            )

            _save_vecnormalize(model, model_dir, algo_name)

            p1_save      = os.path.join(model_dir, "phase1_model")
            model.save(p1_save)
            phase1_steps = int(model.num_timesteps)
            print(f"  Phase 1 complete at {phase1_steps:,} steps → {p1_save}.zip")

            train_env_p1.close()

        else:
            print("[ManualCurriculum] Phase 1 complete (phase1_model.zip found).")
            _tmp         = ALGORITHMS[algo_name].load(
                os.path.join(model_dir, "phase1_model"), device=device
            )
            phase1_steps = int(_tmp.num_timesteps)
            del _tmp
            print(f"  Phase 1 ended at {phase1_steps:,} steps")

            p1_obs_rms, _ = _load_vecnorm_stats(model_dir)
            p1_obs_rms    = p1_obs_rms  # ret_rms intentionally not transferred

        # ── Phase 2: standard v3 ───────────────────────────────────────────────
        p2_budget  = timesteps - MANUAL_TRANSFER_TIMESTEPS
        p2_target  = phase1_steps + p2_budget

        p2_ckpt_path, p2_ckpt_steps = _find_latest_checkpoint(
            model_dir, run_name, after_steps=phase1_steps
        )

        p2_start_path  = p2_ckpt_path or os.path.join(model_dir, "phase1_model.zip")
        p2_start_steps = p2_ckpt_steps if p2_ckpt_path else phase1_steps
        p2_remaining   = max(0, p2_target - p2_start_steps)

        print(
            f"\n[ManualCurriculum] Phase 2: Standard v3 "
            f"({p2_remaining:,} remaining of {p2_budget:,} budget)"
        )

        if p2_remaining == 0:
            print("[ManualCurriculum] Phase 2 already complete.")
            model = ALGORITHMS[algo_name].load(p2_start_path, device=device)

        else:
            base_env_p2 = DummyVecEnv([_make_std_v3_thunk(seed, log_dir)])

            if algo_name in NEEDS_VEC_NORMALIZE:
                train_env_p2 = VecNormalize(
                    base_env_p2, norm_obs=True, norm_reward=True, clip_obs=10.0
                )
                if p1_obs_rms is not None:
                    train_env_p2.obs_rms = p1_obs_rms
                    # ret_rms NOT transferred — Phase 2 return distribution differs
                    print("[ManualCurriculum] obs_rms transferred to Phase 2.")
            else:
                train_env_p2 = base_env_p2

            model = ALGORITHMS[algo_name].load(
                p2_start_path, env=train_env_p2, device=device
            )

            # Gate Phase 2 gradient updates until the buffer has fresh data.
            # SB3 doesn't save the replay buffer in checkpoints, so the buffer
            # is empty after load(). Without this gate, num_timesteps > learning_starts
            # is already True and SB3 would start updating after only 8 transitions.
            if p2_ckpt_path is None and hasattr(model, "replay_buffer"):
                model.learning_starts = model.num_timesteps + 10_000
                print(
                    f"[ManualCurriculum] Gradient updates gated until step "
                    f"{model.learning_starts:,}."
                )

            # Read Phase 1's best eval reward so Phase 2 callbacks protect that checkpoint
            p1_best = -np.inf
            p1_eval_log = os.path.join(eval_log_dir, "evaluations.npz")
            if os.path.exists(p1_eval_log):
                try:
                    data    = np.load(p1_eval_log)
                    p1_best = float(data["results"].mean(axis=1).max())
                    print(f"[ManualCurriculum] Phase 1 best eval: {p1_best:.1f}")
                except Exception:
                    pass

            callbacks_p2 = _make_callbacks(
                eval_env, model_dir, eval_log_dir, run_name,
                initial_best_mean=p1_best,
            )

            model.learn(
                total_timesteps     = p2_remaining,
                callback            = callbacks_p2,
                tb_log_name         = run_name,
                progress_bar        = True,
                reset_num_timesteps = False,
            )

            _save_vecnormalize(model, model_dir, algo_name)
            train_env_p2.close()

    # ══════════════════════════════════════════════════════════════════════════
    # Single-phase training (no_curriculum, adaptive, hardcore)
    # ══════════════════════════════════════════════════════════════════════════
    else:
        ckpt_path, ckpt_steps = _find_latest_checkpoint(model_dir, run_name)
        remaining             = max(0, timesteps - ckpt_steps)

        print(f"[{condition}] {remaining:,} steps remaining of {timesteps:,}")

        train_env = make_monitored_env(condition, seed, log_dir, algo_name)
        callbacks = _make_callbacks(eval_env, model_dir, eval_log_dir, run_name)

        # Hardcore uses its own zoo-tuned hyperparameters
        hparams = HARDCORE_HYPERPARAMS[algo_name] if condition == "hardcore" else HYPERPARAMS[algo_name]

        if ckpt_path is not None and remaining > 0:
            print(f"  [Resume] from {ckpt_steps:,} steps ({remaining:,} remaining)")
            model = ALGORITHMS[algo_name].load(ckpt_path, env=train_env, device=device)
            model.learn(
                total_timesteps     = remaining,
                callback            = callbacks,
                tb_log_name         = run_name,
                progress_bar        = True,
                reset_num_timesteps = False,
            )
        elif ckpt_path is not None and remaining == 0:
            print(f"  [Resume] Checkpoint already at target. Saving final model.")
            model = ALGORITHMS[algo_name].load(ckpt_path, env=train_env, device=device)
        else:
            model = make_model(algo_name, train_env, log_dir, seed, device, hparams)
            model.learn(
                total_timesteps = timesteps,
                callback        = callbacks,
                tb_log_name     = run_name,
                progress_bar    = True,
            )

        _save_vecnormalize(model, model_dir, algo_name)
        train_env.close()

    final_path = os.path.join(model_dir, "final_model")
    model.save(final_path)
    print(f"\n  ✓ Model saved → {final_path}.zip")

    eval_env.close()
    return final_path


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train a single model. Use run_experiments.py for batch runs."
    )
    parser.add_argument("--algo",      type=str, default="PPO",
                        choices=list(ALGORITHMS.keys()),
                        help="RL algorithm (default: PPO)")
    parser.add_argument("--condition", type=str, default="no_curriculum",
                        choices=["no_curriculum", "manual", "adaptive", "hardcore"],
                        help="Curriculum condition (default: no_curriculum)")
    parser.add_argument("--seed",      type=int, default=0,
                        help="Random seed (default: 0)")
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS,
                        help=f"Total timesteps (default: {TOTAL_TIMESTEPS:,})")
    parser.add_argument("--model-dir", type=str, default="models",
                        help="Base directory for saved models (default: models)")
    args = parser.parse_args()

    train(
        algo_name      = args.algo,
        condition      = args.condition,
        seed           = args.seed,
        timesteps      = args.timesteps,
        model_base_dir = args.model_dir,
    )
