# Imports
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym
import argparse
from stable_baselines3 import PPO, SAC, TD3, A2C
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Constants
ALGORITHMS = { "PPO": PPO, "SAC": SAC, "TD3": TD3, "A2C": A2C }
CONDITIONS = ["no_curriculum", "manual", "adaptive"]
SEEDS = [0, 1]
N_EVAL_EPISODES = 10
SUCCESS_THRESHOLD = 200.0
SAMPLE_EFF_THRESHOLD = 100.0

CONDITION_LABELS = { "no_curriculum": "No Curriculum", "manual": "Manual Curriculum", "adaptive": "Adaptive Curriculum" }

CONDITION_COLORS = { "no_curriculum": "#2196F3", "manual": "#4CAF50", "adaptive": "#FF9800" }

ALGORITHM_COLORS = { "PPO": "#E91E63", "SAC": "#9C27B0", "TD3": "#00BCD4", "A2C": "#FF5722"}


# Loads a model (best checkpoint or final) and evaluates it for n_episodes; A2C requires VecNormalize stats
def evaluate_model( algo_name: str, run_dir: str,  env_id: str  = "BipedalWalker-v3", hardcore: bool = False, n_episodes: int  = N_EVAL_EPISODES, render: bool = False, use_best: bool = True ) -> tuple:

    best_path = os.path.join(run_dir, "best", "best_model")
    final_path = os.path.join(run_dir, "final_model")

    if use_best and os.path.exists(best_path + ".zip"):
        model_path = best_path
        print(f"[Best] {best_path}.zip")
    elif os.path.exists(final_path + ".zip"):
        if use_best:
            print(f"[Warn] best_model.zip not found using final_model.zip")
        model_path = final_path
        print(f"  [Final] {final_path}.zip")
    else:
        raise FileNotFoundError( f"No model found in {run_dir}.\n"  f"  Looked for: {best_path}.zip and {final_path}.zip" )

    render_mode = "human" if render else None
    tag = " [HC]" if hardcore else ""

    if hardcore:
        raw_env = gym.make("BipedalWalker-v3", hardcore=True,  render_mode=render_mode)
    else:
        raw_env = gym.make(env_id, render_mode=render_mode)

    algo_class = ALGORITHMS[algo_name]
    model = algo_class.load(model_path, device="cpu")

    # A2C needs saved normalization stats to evaluate correctly
    if algo_name == "A2C":
        vn_path = os.path.join(run_dir, "vecnormalize.pkl")
        if not os.path.exists(vn_path):
            raise FileNotFoundError( f"vecnormalize.pkl not found at {vn_path}.\n"
                                     f"A2C evaluation requires normalisation stats from training.\n"
                                     f"Re-run: python run_experiments.py --algo A2C --mode all --no-skip-done" )

        def _make_a2c_eval_thunk(env):
            def _thunk():
                return Monitor(env)
            return _thunk

        vec_env = DummyVecEnv([_make_a2c_eval_thunk(raw_env)])
        vec_env = VecNormalize.load(vn_path, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False

        episode_rewards = []
        for episode in range(n_episodes):
            obs = vec_env.reset()
            done = False
            total = 0.0
            while not done:
                action, _  = model.predict(obs, deterministic=True)
                obs, reward, done_arr, _ = vec_env.step(action)
                done = bool(done_arr[0])
                total += float(reward[0])
            episode_rewards.append(total)
            print(f"  Episode {episode+1:02d}/{n_episodes}{tag}: {total:.2f}")
        vec_env.close()

    else:
        episode_rewards = []
        for episode in range(n_episodes):
            obs, _ = raw_env.reset()
            done = False
            total = 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = raw_env.step(action)
                done  = terminated or truncated
                total += reward
            episode_rewards.append(total)
            print(f"  Episode {episode+1:02d}/{n_episodes}{tag}: {total:.2f}")
        raw_env.close()

    mean_reward = float(np.mean(episode_rewards))
    std_reward = float(np.std(episode_rewards))
    success_rate = float( sum(1 for r in episode_rewards if r > SUCCESS_THRESHOLD) / len(episode_rewards) * 100 )

    print(f"  → Mean: {mean_reward:.2f} ± {std_reward:.2f} | " f"Success: {success_rate:.0f}%")

    return mean_reward, std_reward, success_rate


# Evaluates every completed primary run (all algos × conditions × seeds)
def evaluate_all( model_base_dir: str  = "models", env_id: str  = "BipedalWalker-v3", n_episodes: int  = N_EVAL_EPISODES, use_best: bool = True, render: bool = False,  ) -> pd.DataFrame:

    results = []

    for algo in ALGORITHMS.keys():
        for condition in CONDITIONS:
            for seed in SEEDS:
                run_name = f"{algo}_{condition}_seed{seed}"
                run_dir  = os.path.join(model_base_dir, run_name)

                if not os.path.exists(os.path.join(run_dir, "final_model.zip")):
                    print(f"[SKIP] Run not complete: {run_name}")
                    continue

                print(f"\nEvaluating: {algo} | {condition} | seed {seed}")
                try:
                    mean, std, success = evaluate_model( algo, run_dir, env_id = env_id, n_episodes = n_episodes, use_best = use_best, render = render)

                except FileNotFoundError as e:
                    print(f"  [ERROR] {e}")
                    continue

                results.append({ "algorithm": algo, "condition": condition, "seed": seed, "mean_reward": mean, "std_reward": std, "success_rate": success })

    df = pd.DataFrame(results)

    for algo in ALGORITHMS.keys():
        for condition in CONDITIONS:
            subset = df[ (df["algorithm"] == algo) & (df["condition"] == condition)]

            if not subset.empty and len(subset) > 1:
                print( f"\n  [{algo} | {condition}] Across seeds: "
                       f"{subset['mean_reward'].mean():.2f} ± ")
    return df


# Aggregates per-seed results into per-(algo, condition) summary including seed_sensitivity = |seed0 - seed1|
def compute_seed_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for algo in ALGORITHMS.keys():
        for condition in CONDITIONS:
            subset = df[ (df["algorithm"] == algo) & (df["condition"] == condition)]

            if subset.empty:
                continue
            seed_sensitivity = None
            if len(subset) == 2:
                rewards = subset["mean_reward"].values
                seed_sensitivity = round(float(abs(rewards[0] - rewards[1])), 2)
            rows.append({ "algorithm": algo, "condition": condition, "mean_reward": round(float(subset["mean_reward"].mean()), 2), "std_reward": round(float(subset["std_reward"].mean()), 2),
                           "success_rate": round(float(subset["success_rate"].mean()), 1), "seed_sensitivity": seed_sensitivity,})

    return pd.DataFrame(rows)


# First timestep where mean reward crosses each threshold (None = never reached)
def compute_steps_to_threshold( curves: dict, thresholds: list = [100, 150, 200, 250, 300] ) -> pd.DataFrame:

    results = []
    for (algo, condition, seed), (timesteps, mean_rewards, _) in curves.items():
        if condition not in CONDITIONS:
            continue
        row = {"algorithm": algo, "condition": condition, "seed": seed}
        for threshold in thresholds:
            indices = np.where(mean_rewards >= threshold)[0]
            row[f"steps_to_{threshold}"] = ( int(timesteps[indices[0]]) if len(indices) > 0 else None )
        results.append(row)
    return pd.DataFrame(results)


# Reward improvement of manual/adaptive over no_curriculum baseline same-seed paired comparison
def compute_curriculum_benefit(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for algo in ALGORITHMS.keys():
        for seed in SEEDS:
            baseline_row = df[ (df["algorithm"] == algo) & (df["condition"] == "no_curriculum") & (df["seed"] == seed) ]

            if baseline_row.empty:
                continue
            baseline = float(baseline_row["mean_reward"].iloc[0])

            for condition in ["manual", "adaptive"]:
                curr_row = df[ (df["algorithm"] == algo) & (df["condition"] == condition) & (df["seed"] == seed) ]

                if curr_row.empty:
                    continue
                curr = float(curr_row["mean_reward"].iloc[0])
                improvement = curr - baseline
                results.append({ "algorithm": algo, "condition": condition,  "seed": seed, "baseline_reward": round(baseline, 2), "curriculum_reward": round(curr, 2), "improvement": round(improvement, 2),
                                 "improvement_pct": round( improvement / abs(baseline) * 100 if baseline != 0 else 0.0, 1 ) })

    return pd.DataFrame(results)


# Loads saved eval_logs/*.npz into dict keyed by (algo, condition, seed)
def load_learning_curves(eval_log_base_dir: str = "eval_logs") -> dict:
    curves = {}
    for algo in ALGORITHMS.keys():
        for condition in CONDITIONS + ["hardcore"]:
            for seed in SEEDS:
                run_name = f"{algo}_{condition}_seed{seed}"
                npz_path = os.path.join( eval_log_base_dir, run_name, "evaluations.npz" )
                if not os.path.exists(npz_path):
                    continue
                data = np.load(npz_path)
                timesteps = data["timesteps"]
                results_arr = data["results"]
                curves[(algo, condition, seed)] = ( timesteps, results_arr.mean(axis=1), results_arr.std(axis=1) )

    print(f"Loaded {len(curves)} learning curves")
    return curves


# Trims all seed arrays to the shortest length so they can be stacked into one array
def _align_and_stack(curves: dict, algo: str, condition: str):
    all_timesteps = None
    all_means  = []

    for seed in SEEDS:
        key = (algo, condition, seed)
        if key not in curves:
            continue
        timesteps, mean_rewards, _ = curves[key]
        if all_timesteps is None:
            all_timesteps = timesteps.copy()
            all_means.append(mean_rewards.copy())
        else:
            min_len = min(len(all_timesteps), len(mean_rewards))
            all_timesteps = all_timesteps[:min_len]
            all_means = [m[:min_len] for m in all_means]
            all_means.append(mean_rewards[:min_len])

    if not all_means:
        return None, []
    return all_timesteps, np.array(all_means)


# First timestep where mean reward exceeds SAMPLE_EFF_THRESHOLD averaged across seeds
def compute_sample_efficiency(curves: dict) -> dict:
    efficiency = {}
    for algo in ALGORITHMS.keys():
        for condition in CONDITIONS:
            steps_list = []
            for seed in SEEDS:
                key = (algo, condition, seed)
                if key not in curves:
                    continue
                timesteps, mean_rewards, _ = curves[key]
                above = np.where(mean_rewards >= SAMPLE_EFF_THRESHOLD)[0]
                steps_list.append( int(timesteps[above[0]]) if len(above) > 0 else None )
            if steps_list:
                valid = [s for s in steps_list if s is not None]
                efficiency[(algo, condition)] = ( int(np.mean(valid)) if valid else None )
    return efficiency


# Evaluates models trained directly on hardcore (no zero-shot transfer)
def evaluate_hardcore_trained( model_base_dir: str  = "models", n_episodes: int  = N_EVAL_EPISODES, use_best: bool = True, render: bool = False) -> pd.DataFrame:
    print("\n" + "="*60)
    print("  HARDCORE TRAINED MODELS EVALUATION")
    print("="*60)

    results = []
    for algo in ALGORITHMS.keys():
        for seed in SEEDS:
            run_name = f"{algo}_hardcore_seed{seed}"
            run_dir  = os.path.join(model_base_dir, run_name)
            if not os.path.exists(os.path.join(run_dir, "final_model.zip")):
                print(f"[SKIP] Run not complete: {run_name}")
                continue
            print(f"\nEvaluating hardcore-trained: {algo} | seed {seed}")
            try:
                mean, std, success = evaluate_model( algo, run_dir, hardcore = True, n_episodes = n_episodes,  use_best = use_best, render = render )

            except FileNotFoundError as e:
                print(f"  [ERROR] {e}")
                continue
            results.append({ "algorithm": algo, "seed": seed, "mean_reward": mean, "std_reward": std, "success_rate": success })

            print(f"  Result: {mean:.2f} ± {std:.2f}")
    return pd.DataFrame(results)


# Transfers the best v3-trained model per algorithm onto hardcore with no extra training falling back to scanning models/ if results_df is missing
def evaluate_zero_shot_hardcore( model_base_dir: str = "models", results_df: pd.DataFrame = None, n_episodes: int = N_EVAL_EPISODES, use_best: bool = True, render: bool = False) -> pd.DataFrame:

    print("\n" + "="*60)
    print("  ZERO-SHOT HARDCORE EVALUATION")
    print("="*60)

    results = []

    for algo in ALGORITHMS.keys():

        # Pick best v3 model from existing results or scan disk if none provided
        if results_df is not None and not results_df.empty:
            algo_df = results_df[results_df["algorithm"] == algo]
            if algo_df.empty:
                print(f"[SKIP] No v3 results for {algo}")
                continue
            best_row = algo_df.loc[algo_df["mean_reward"].idxmax()]
            best_condition = str(best_row["condition"])
            best_seed = int(best_row["seed"])
            best_v3_mean = float(best_row["mean_reward"])
            run_dir = os.path.join( model_base_dir, f"{algo}_{best_condition}_seed{best_seed}")

        else:
            print(f"  [Info] No results_df for {algo} — scanning models directory.")
            best_v3_mean = -np.inf
            run_dir = None
            best_condition = None
            best_seed = None

            for condition in CONDITIONS:
                for seed in SEEDS:
                    rd = os.path.join( model_base_dir, f"{algo}_{condition}_seed{seed}")
                    if not os.path.exists(os.path.join(rd, "final_model.zip")):
                        continue
                    try:
                        mean, _, _ = evaluate_model( algo, rd, env_id = "BipedalWalker-v3", n_episodes = n_episodes, use_best = use_best, render = render)

                    except FileNotFoundError:
                        continue
                    if mean > best_v3_mean:
                        best_v3_mean = mean
                        run_dir = rd
                        best_condition = condition
                        best_seed = seed

            if run_dir is None:
                print(f"[SKIP] No v3 models found for {algo}")
                continue

        if not os.path.exists(os.path.join(run_dir, "final_model.zip")):
            print(f"[SKIP] Model files missing for {algo}")
            continue

        print( f"\n{algo} best v3: {best_condition} seed {best_seed} "
               f"(v3 mean: {best_v3_mean:.2f})" )
        print("Testing zero-shot on Hardcore")

        try:
            mean_hc, std_hc, success_hc = evaluate_model( algo, run_dir, hardcore = True, n_episodes = n_episodes, use_best = use_best, render = render )

        except FileNotFoundError as e:
            print(f"  [ERROR] {e}")
            continue

        # Ratio undefined when v3 baseline is non-positive
        transfer_ratio = (  round(mean_hc / best_v3_mean * 100, 1) if best_v3_mean > 0 else None )

        print(f"  Zero-shot hardcore: {mean_hc:.2f} ± {std_hc:.2f}")
        ratio_str = f"{transfer_ratio:.1f}%" if transfer_ratio is not None \
                    else "N/A (negative v3 baseline)"
        print(f"  Transfer ratio    : {ratio_str}")

        results.append({ "algorithm": algo, "best_v3_condition":  best_condition, "best_v3_seed": best_seed, "v3_mean_reward": best_v3_mean, "hardcore_mean_reward": mean_hc,
                          "hardcore_std_reward": std_hc,  "hardcore_success_rate": success_hc, "transfer_ratio": transfer_ratio, })

    return pd.DataFrame(results)


# Prints the 5-metric comparison table (mean, std, success%, sensitivity, sample efficiency)
def print_results_table( df_summary: pd.DataFrame, efficiency: dict = None ):

    print("\n" + "="*90)
    print( f"{'Algorithm':<8} {'Condition':<18} "
           f"{'Mean':>10} {'Std':>7} "
           f"{'Success%':>10} {'Sensitivity':>13} {'Sample Eff.':>13}")

    print("="*90)

    for algo in ALGORITHMS.keys():
        for condition in CONDITIONS:
            subset = df_summary[ (df_summary["algorithm"] == algo) & (df_summary["condition"] == condition) ]

            if subset.empty:
                continue
            row = subset.iloc[0]
            eff = efficiency.get((algo, condition)) if efficiency else None
            eff_str = f"{eff:,}" if eff is not None else "Never"
            sens = row["seed_sensitivity"]
            sens_str = f"{sens:.1f}" if sens is not None else "N/A"
            print( f"  {algo:<8} {condition:<18} " f"{row['mean_reward']:>10.1f} " f"{row['std_reward']:>7.1f} " f"{row['success_rate']:>9.0f}% " f"{sens_str:>13} " f"{eff_str:>13}" )

        print("-"*90)


# One figure per algorithm: learning curves across all 3 conditions with threshold lines
def plot_learning_curves_by_condition(curves, save_dir="results/learning_curves"):
    os.makedirs(save_dir, exist_ok=True)
    for algo in ALGORITHMS.keys():
        fig, ax = plt.subplots(figsize=(10, 6))
        plotted = False
        for condition in CONDITIONS:
            ts, stacked = _align_and_stack(curves, algo, condition)
            if ts is None:
                continue
            mean  = stacked.mean(axis=0)
            std   = stacked.std(axis=0)
            ax.plot(ts, mean, color=CONDITION_COLORS[condition],
                    label=CONDITION_LABELS[condition], linewidth=2)
            ax.fill_between(ts, mean - std, mean + std,
                            color=CONDITION_COLORS[condition], alpha=0.15)
            plotted = True
        if not plotted:
            plt.close()
            continue
        ax.axhline(y=SAMPLE_EFF_THRESHOLD, color="orange", linewidth=1.2,
                   linestyle=":", alpha=0.7,
                   label=f"Sample efficiency ({SAMPLE_EFF_THRESHOLD:.0f})")
        ax.axhline(y=SUCCESS_THRESHOLD, color="blue", linewidth=1.2,
                   linestyle=":", alpha=0.7,
                   label=f"Success ({SUCCESS_THRESHOLD:.0f})")
        ax.axhline(y=300, color="green", linewidth=0.8,
                   linestyle="--", alpha=0.5, label="Solved (300)")
        ax.set_xlabel("Timesteps", fontsize=13)
        ax.set_ylabel("Mean Evaluation Reward", fontsize=13)
        ax.set_title(
            f"{algo} — Learning Curves by Curriculum Condition\n"
            f"(shaded = ± std across {len(SEEDS)} seeds)", fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        save_path = os.path.join(save_dir, f"{algo}_by_condition.png")
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
        plt.close()


# One figure per condition: learning curves across all 4 algorithms
def plot_learning_curves_by_algorithm(curves, save_dir="results/learning_curves"):
    os.makedirs(save_dir, exist_ok=True)
    for condition in CONDITIONS:
        fig, ax = plt.subplots(figsize=(10, 6))
        plotted = False
        for algo in ALGORITHMS.keys():
            ts, stacked = _align_and_stack(curves, algo, condition)
            if ts is None:
                continue
            mean = stacked.mean(axis=0)
            std  = stacked.std(axis=0)
            ax.plot(ts, mean, color=ALGORITHM_COLORS[algo],
                    label=algo, linewidth=2)
            ax.fill_between(ts, mean - std, mean + std,
                            color=ALGORITHM_COLORS[algo], alpha=0.15)
            plotted = True
        if not plotted:
            plt.close()
            continue
        ax.axhline(y=SAMPLE_EFF_THRESHOLD, color="orange", linewidth=1.2,
                   linestyle=":", alpha=0.7,
                   label=f"Sample efficiency ({SAMPLE_EFF_THRESHOLD:.0f})")
        ax.axhline(y=300, color="green", linewidth=0.8,
                   linestyle="--", alpha=0.5, label="Solved (300)")
        ax.set_xlabel("Timesteps", fontsize=13)
        ax.set_ylabel("Mean Evaluation Reward", fontsize=13)
        ax.set_title(
            f"{CONDITION_LABELS[condition]} — Learning Curves by Algorithm",
            fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        save_path = os.path.join(save_dir, f"{condition}_by_algorithm.png")
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
        plt.close()


# Single figure: learning curves for algorithms trained directly on hardcore
def plot_hardcore_learning_curves(curves, save_dir="results/learning_curves"):
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = False
    for algo in ALGORITHMS.keys():
        ts, stacked = _align_and_stack(curves, algo, "hardcore")
        if ts is None:
            continue
        mean = stacked.mean(axis=0)
        std  = stacked.std(axis=0)
        ax.plot(ts, mean, color=ALGORITHM_COLORS[algo], label=algo, linewidth=2)
        ax.fill_between(ts, mean - std, mean + std,
                        color=ALGORITHM_COLORS[algo], alpha=0.15)
        plotted = True
    if not plotted:
        print("No hardcore learning curves  ( skipping )")
        plt.close()
        return
    ax.axhline(y=0, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("Timesteps", fontsize=13)
    ax.set_ylabel("Mean Evaluation Reward", fontsize=13)
    ax.set_title("Hardcore Training — Learning Curves by Algorithm", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(save_dir, "hardcore_by_algorithm.png")
    plt.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")
    plt.close()


# Grouped bar chart: mean reward by algorithm and condition
def plot_results(df, save_path="results/comparison_bar.png"):
    os.makedirs("results", exist_ok=True)
    grouped = df.groupby(["algorithm", "condition"])["mean_reward"]
    means = grouped.mean().unstack()
    stds = grouped.std(ddof=0).unstack()
    valid = means.index[means.notna().any(axis=1)]
    means = means.loc[valid]
    stds = stds.loc[valid]
    if means.empty:
        print("No data to plot")
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(means.index))
    width = 0.25
    for i, condition in enumerate(CONDITIONS):
        if condition not in means.columns:
            continue
        ax.bar(x + i * width, means[condition], width, yerr=stds[condition].fillna(0), label=CONDITION_LABELS[condition], color=CONDITION_COLORS[condition], capsize=4, alpha=0.85)

    ax.axhline(y=0, color="black", linewidth=0.8,linestyle="--", alpha=0.4)
    ax.axhline(y=SUCCESS_THRESHOLD, color="blue", linewidth=1.0, linestyle=":", alpha=0.6, label=f"Success ({SUCCESS_THRESHOLD:.0f})")
    ax.axhline(y=300, color="green", linewidth=0.8, linestyle="--", alpha=0.5, label="Solved (300)")
    ax.set_xlabel("Algorithm", fontsize=13)
    ax.set_ylabel("Mean Reward (± std across seeds)", fontsize=13)
    ax.set_title( "BipedalWalker-v3: Final Performance by Algorithm and Curriculum\n" "(Best checkpoint reward, 10 evaluation episodes)", fontsize=13)
    ax.set_xticks(x + width)
    ax.set_xticklabels(means.index, fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")
    plt.close()


# Grouped bar chart: success rate by algorithm and condition
def plot_success_rate(df, save_path="results/success_rate_bar.png"):
    os.makedirs("results", exist_ok=True)
    grouped = df.groupby(["algorithm", "condition"])["success_rate"]
    means = grouped.mean().unstack()
    valid = means.index[means.notna().any(axis=1)]
    means = means.loc[valid]
    if means.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(means.index))
    width = 0.25
    for i, condition in enumerate(CONDITIONS):
        if condition not in means.columns:
            continue
        ax.bar(x + i * width, means[condition], width, label=CONDITION_LABELS[condition], color=CONDITION_COLORS[condition], alpha=0.85)

    ax.set_xlabel("Algorithm", fontsize=13)
    ax.set_ylabel("Success Rate (%)", fontsize=13)
    ax.set_title(f"BipedalWalker-v3: Success Rate (reward > {SUCCESS_THRESHOLD:.0f})", fontsize=14)

    ax.set_xticks(x + width)
    ax.set_xticklabels(means.index, fontsize=12)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")
    plt.close()


# Bar chart of reward improvement over no_curriculum baseline within-algorithm so VecNormalize scale differences cancel out
def plot_curriculum_benefit(df_benefit, save_path="results/curriculum_benefit.png"):
    os.makedirs("results", exist_ok=True)
    if df_benefit.empty:
        return
    grouped = df_benefit.groupby(["algorithm", "condition"])["improvement"]
    means = grouped.mean().unstack()
    stds = grouped.std(ddof=0).unstack().fillna(0)
    algos = [a for a in ALGORITHMS.keys() if a in means.index]
    if not algos:
        return
    means = means.loc[algos]
    stds = stds.loc[algos]
    x = np.arange(len(algos))
    width = 0.35
    conditions_to_plot = [c for c in ["manual","adaptive"] if c in means.columns]
    offsets = [-width/2, width/2] if len(conditions_to_plot) == 2 else [0.0]
    fig, ax = plt.subplots(figsize=(12, 6))
    for j, condition in enumerate(conditions_to_plot):
        ax.bar(x + offsets[j], means[condition], width,
               yerr=stds[condition], label=CONDITION_LABELS[condition],
               color=CONDITION_COLORS[condition], capsize=4, alpha=0.85)
    ax.axhline(y=0, color="black", linewidth=1.5, linestyle="-", alpha=0.6)
    ax.set_xlabel("Algorithm", fontsize=13)
    ax.set_ylabel("Reward Improvement over No Curriculum", fontsize=13)
    ax.set_title( "Curriculum Benefit: Improvement over No Curriculum Baseline\n"  "(↑ Positive = helped  |  ↓ Negative = hurt)\n" "Within-algorithm comparison — invariant to VecNormalize asymmetry", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(algos, fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")
    plt.close()


# Bar chart comparing zero-shot hardcore transfer vs models trained directly on hardcore
def plot_hardcore_comparison(df_zero_shot, df_trained=None,  save_path="results/hardcore_comparison.png"):

    os.makedirs("results", exist_ok=True)
    algos = list(ALGORITHMS.keys())
    x = np.arange(len(algos))
    width = 0.35
    has_trained = df_trained is not None and not df_trained.empty
    zs_offset = -width / 2 if has_trained else 0.0
    zs_means =[float(df_zero_shot[df_zero_shot["algorithm"]==a]["hardcore_mean_reward"].iloc[0]) if not df_zero_shot[df_zero_shot["algorithm"]==a].empty else 0.0 for a in algos]
    zs_stds = [float(df_zero_shot[df_zero_shot["algorithm"]==a]["hardcore_std_reward"].iloc[0]) if not df_zero_shot[df_zero_shot["algorithm"]==a].empty else 0.0 for a in algos]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x + zs_offset, zs_means, width, yerr=zs_stds,
           label="Zero-shot (best v3)", color="#607D8B", capsize=4, alpha=0.85)
    if has_trained:
        tr_means = [float(df_trained[df_trained["algorithm"]==a]["mean_reward"].mean()) if not df_trained[df_trained["algorithm"]==a].empty else 0.0 for a in algos]

        tr_stds = [float(df_trained[df_trained["algorithm"]==a]["mean_reward"].std(ddof=0)) if not df_trained[df_trained["algorithm"]==a].empty else 0.0 for a in algos]

        ax.bar(x + width/2, tr_means, width, yerr=tr_stds, label="Trained on Hardcore", color="#FF5722", capsize=4, alpha=0.85)

    ax.axhline(y=0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_xlabel("Algorithm", fontsize=13)
    ax.set_ylabel("Mean Reward on Hardcore", fontsize=13)
    ax.set_title("BipedalWalker Hardcore: Zero-shot vs Direct Training", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(algos, fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")
    plt.close()


# Full pipeline: primary eval -> learning curves -> hardcore eval saving all CSVs and plots to results/
def generate_all_results( model_base_dir: str = "models", eval_log_base_dir: str  = "eval_logs", n_eval_episodes: int  = N_EVAL_EPISODES, use_best: bool = True, render: bool = False):

    os.makedirs("results", exist_ok=True)
    os.makedirs("results/learning_curves", exist_ok=True)

    # Step 1: Primary evaluation
    print("\n" + "="*60)
    print(f"  STEP 1: Primary evaluation [use_best={use_best}]")
    print("="*60)
    df_primary = evaluate_all( model_base_dir = model_base_dir, n_episodes = n_eval_episodes, use_best = use_best, render = render)
    df_summary = pd.DataFrame()
    efficiency = {}

    if not df_primary.empty:
        df_primary.to_csv("results/primary_results.csv", index=False)
        print("Saved: results/primary_results.csv")

        df_summary = compute_seed_sensitivity(df_primary)

        df_benefit = compute_curriculum_benefit(df_primary)
        if not df_benefit.empty:
            df_benefit.to_csv("results/curriculum_benefit.csv", index=False)
            print("Saved: results/curriculum_benefit.csv")
            plot_curriculum_benefit(df_benefit)

        plot_results(df_primary)
        plot_success_rate(df_primary)

    # Step 2: Learning curves
    print("\n" + "="*60)
    print("  STEP 2: Learning curves + Sample Efficiency + Steps-to-threshold")
    print("="*60)
    curves = load_learning_curves(eval_log_base_dir=eval_log_base_dir)

    if curves:
        efficiency = compute_sample_efficiency(curves)

        df_steps = compute_steps_to_threshold(curves)
        if not df_steps.empty:
            df_steps.to_csv("results/steps_to_threshold.csv", index=False)
            print("Saved: results/steps_to_threshold.csv")
            print("\nSteps-to-threshold summary:")
            for algo in ALGORITHMS.keys():
                for condition in CONDITIONS:
                    subset = df_steps[ (df_steps["algorithm"] == algo) & (df_steps["condition"] == condition)]

                    if subset.empty:
                        continue
                    s200 = subset["steps_to_200"].mean()
                    s300 = subset["steps_to_300"].mean()
                    s200_str = f"{s200:,.0f}" if pd.notna(s200) else "Never"
                    s300_str = f"{s300:,.0f}" if pd.notna(s300) else "Never"
                    print(f"  {algo:<4} {condition:<18} "  f"→200: {s200_str:>10}  →300: {s300_str:>10}")

        plot_learning_curves_by_condition(curves)
        plot_learning_curves_by_algorithm(curves)
        plot_hardcore_learning_curves(curves)

    if not df_summary.empty:
        df_summary["sample_efficiency"] = df_summary.apply( lambda r: efficiency.get((r["algorithm"], r["condition"])), axis=1 )

        df_summary.to_csv("results/summary_results.csv", index=False)
        print("Saved: results/summary_results.csv")
        print_results_table(df_summary, efficiency)

    # Step 3: Hardcore
    print("\n" + "="*60)
    print(f"  STEP 3: Hardcore evaluation [use_best={use_best}]")
    print("="*60)
    df_zero_shot = evaluate_zero_shot_hardcore( model_base_dir = model_base_dir, results_df = df_primary if not df_primary.empty else None, n_episodes = n_eval_episodes, use_best = use_best, render = render)

    df_trained = evaluate_hardcore_trained( model_base_dir = model_base_dir, n_episodes = n_eval_episodes, use_best = use_best, render = render )

    if not df_zero_shot.empty:
        df_zero_shot.to_csv("results/hardcore_zeroshot_results.csv", index=False)
        print("Saved: results/hardcore_zeroshot_results.csv")
        print("\nTransfer ratios:")
        for _, row in df_zero_shot.iterrows():
            ratio = row.get("transfer_ratio")
            print(f"  {row['algorithm']}: "
                  f"{f'{ratio:.1f}%' if ratio is not None else 'N/A'}")

    if not df_trained.empty:
        df_trained.to_csv("results/hardcore_trained_results.csv", index=False)
        print("Saved: results/hardcore_trained_results.csv")

    if not df_zero_shot.empty:
        plot_hardcore_comparison( df_zero_shot, df_trained if not df_trained.empty else None)

    print("\n" + "="*60)
    print("  ALL DONE")
    print("="*60)
    print("Primary results → results/primary_results.csv")
    print("Summary (5 metrics) → results/summary_results.csv")
    print("Steps to threshold  → results/steps_to_threshold.csv")
    print("Curriculum benefit  → results/curriculum_benefit.csv")
    print("Learning curves → results/learning_curves/")

    return df_primary, df_zero_shot, df_trained


# Entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser( description="Evaluate all trained BipedalWalker models")
    parser.add_argument( "--render", action = "store_true", default = False, help = "Render robot visually during evaluation (default: False). ""Slows evaluation to real-time speed.")

    parser.add_argument( "--model-dir", type = str, default = "models", help = "Base directory for saved models (default: models)")

    parser.add_argument( "--eval-log-dir", type = str, default = "eval_logs", help = "Base directory for evaluation logs (default: eval_logs)")
    parser.add_argument( "--episodes", type = int, default = N_EVAL_EPISODES, help = f"Episodes per model evaluation (default: {N_EVAL_EPISODES})")
    parser.add_argument( "--no-best", action = "store_true", default = False, help = "Use final model instead of best checkpoint (default: False)")
    args = parser.parse_args()

    if args.render:
        print("\n[Render mode ON] Robot will be displayed in a window")
        print("[Render mode ON] Evaluation runs at real-time speed")
        print("[Render mode ON] Close the window between episodes to advance\n")

    generate_all_results( model_base_dir = args.model_dir, eval_log_base_dir = args.eval_log_dir, n_eval_episodes = args.episodes, use_best = not args.no_best, render = args.render)