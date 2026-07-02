"""
run_experiments.py

Runs all BipedalWalker experiments on a single machine.

Execution order (all algorithms, single PC):
    python run_experiments.py --mode all

    This runs experiments in the following order:
      1. SAC  — GPU
      2. TD3  — GPU
      3. TQC  — GPU
      4. PPO  — CPU
      5. A2C  — CPU

    Each algorithm's 8 runs (6 primary + 2 hardcore) complete before the next starts.
    Within each algorithm, runs execute sequentially by default.

    To run only one algorithm:
      python run_experiments.py --mode all --algo TQC

    To check progress:
      python run_experiments.py --mode progress

    To force rerun of completed runs:
      python run_experiments.py --mode all --no-skip-done

Statistics:
    Primary runs : 5 algorithms × 3 conditions × 2 seeds = 30 runs
    Hardcore runs: 5 algorithms × 1 condition  × 2 seeds = 10 runs
    Total        :                                          40 runs
"""

import os
import sys
import time
import itertools
import traceback
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from train import train, TOTAL_TIMESTEPS

# Execution order: GPU algorithms first, CPU algorithms after.
# TQC runs alongside SAC and TD3 on GPU.
ALGORITHM_ORDER     = ["SAC", "TD3", "TQC", "PPO", "A2C"]
CONDITIONS          = ["no_curriculum", "manual", "adaptive"]
SEEDS               = [0, 1]
HARDCORE_CONDITIONS = ["hardcore"]
HARDCORE_SEEDS      = [0, 1]


def get_primary_runs(algo: str) -> list:
    """3 conditions × 2 seeds = 6 primary runs per algorithm."""
    return list(itertools.product([algo], CONDITIONS, SEEDS))


def get_hardcore_runs(algo: str) -> list:
    """1 condition × 2 seeds = 2 hardcore runs per algorithm."""
    return list(itertools.product([algo], HARDCORE_CONDITIONS, HARDCORE_SEEDS))


def get_pending_runs(runs: list, model_base_dir: str = "models") -> list:
    """Filters out already-completed runs. Interrupted runs resume from checkpoint."""
    pending = []
    for algo, condition, seed in runs:
        run_name   = f"{algo}_{condition}_seed{seed}"
        model_path = os.path.join(model_base_dir, run_name, "final_model.zip")
        if os.path.exists(model_path):
            print(f"  [SKIP] {run_name}")
        else:
            pending.append((algo, condition, seed))
    return pending


def run_sequential(
    runs:           list,
    timesteps:      int = TOTAL_TIMESTEPS,
    model_base_dir: str = "models",
) -> dict:
    """
    Runs experiments one at a time. A failed run logs the error and continues
    with the next — one crash does not stop the batch.
    """
    total      = len(runs)
    completed  = 0
    failed     = []
    wall_start = time.time()

    print(f"\nMode       : Sequential")
    print(f"Total runs : {total}")
    print(f"Timesteps  : {timesteps:,} per run\n")

    for i, (algo, condition, seed) in enumerate(runs):
        run_name  = f"{algo}_{condition}_seed{seed}"
        print(f"\n[{i+1}/{total}] {run_name}")
        run_start = time.time()

        try:
            train(
                algo_name      = algo,
                condition      = condition,
                seed           = seed,
                timesteps      = timesteps,
                model_base_dir = model_base_dir,
            )
            elapsed = time.time() - run_start
            completed += 1
            print(f"  ✓ Completed in {elapsed/60:.1f} min")

        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            traceback.print_exc()
            failed.append((algo, condition, seed))

    total_elapsed = time.time() - wall_start
    return {"completed": completed, "failed": failed, "elapsed": total_elapsed}


def _run_single_subprocess(
    algo:           str,
    condition:      str,
    seed:           int,
    timesteps:      int,
    log_path:       str,
    model_base_dir: str = "models",
) -> tuple:
    """
    Launches one training run as an isolated subprocess.
    Stdout/stderr are captured to log_path so the console stays readable.
    """
    run_name = f"{algo}_{condition}_seed{seed}"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    cmd = [
        sys.executable, "train.py",
        "--algo",      algo,
        "--condition", condition,
        "--seed",      str(seed),
        "--timesteps", str(timesteps),
        "--model-dir", model_base_dir,
    ]

    try:
        with open(log_path, "w", encoding="utf-8") as log_file:
            proc = subprocess.run(
                cmd, stdout=log_file, stderr=subprocess.STDOUT, check=False
            )
        return proc.returncode == 0, run_name
    except Exception as e:
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(f"\n[ERROR] {e}\n{traceback.format_exc()}")
        return False, run_name


def run_parallel(
    runs:           list,
    n_jobs:         int,
    timesteps:      int = TOTAL_TIMESTEPS,
    model_base_dir: str = "models",
) -> dict:
    """
    Runs n_jobs experiments simultaneously as subprocesses.
    Each job writes to logs/parallel/{run_name}.log.

    Recommended for within-algorithm parallelism (e.g. seed 0 and seed 1
    of the same algorithm at the same time). Do not mix GPU and CPU algorithms
    in the same parallel batch.
    """
    total      = len(runs)
    completed  = 0
    failed     = []
    wall_start = time.time()
    log_base   = os.path.join("logs", "parallel")
    os.makedirs(log_base, exist_ok=True)

    print(f"\nMode       : Parallel ({n_jobs} jobs)")
    print(f"Total runs : {total}")
    print(f"Timesteps  : {timesteps:,} per run")
    print(f"Job logs   : {log_base}/\n")
    print(f"  {'Run':<42} Status")
    print(f"  {'-'*55}")

    futures_map = {}
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        for algo_name, condition, seed in runs:
            run_name = f"{algo_name}_{condition}_seed{seed}"
            log_path = os.path.join(log_base, f"{run_name}.log")
            future   = executor.submit(
                _run_single_subprocess,
                algo_name, condition, seed, timesteps, log_path, model_base_dir,
            )
            futures_map[future] = (algo_name, condition, seed, log_path)
            print(f"  {run_name:<42} Submitted")

        print()
        for future in as_completed(futures_map):
            algo_name, condition, seed, log_path = futures_map[future]
            run_name = f"{algo_name}_{condition}_seed{seed}"
            try:
                success, _ = future.result()
            except Exception:
                success = False

            if success:
                completed += 1
                print(f"  {run_name:<42} ✓ Done   (log: {log_path})")
            else:
                failed.append((algo_name, condition, seed))
                print(f"  {run_name:<42} ✗ FAILED (log: {log_path})")

    total_elapsed = time.time() - wall_start
    return {"completed": completed, "failed": failed, "elapsed": total_elapsed}


def print_summary(result: dict, total: int):
    print(f"\n{'='*52}")
    print(f"  SUMMARY")
    print(f"{'='*52}")
    print(f"  Completed  : {result['completed']}/{total}")
    print(f"  Failed     : {len(result['failed'])}")
    print(f"  Wall time  : {result['elapsed']/3600:.1f} h ({result['elapsed']/60:.0f} min)")
    if result["failed"]:
        print(f"\n  Failed runs (re-run same command to retry):")
        for run in result["failed"]:
            print(f"    ✗  {run[0]} | {run[1]} | seed {run[2]}")
    print(f"{'='*52}")


def print_progress(algos: list, model_base_dir: str = "models") -> None:
    """Shows completion status for one or more algorithms."""
    for algo in algos:
        all_runs = get_primary_runs(algo) + get_hardcore_runs(algo)
        total    = len(all_runs)
        done     = 0

        print(f"\n{'='*60}")
        print(f"  PROGRESS — {algo}")
        print(f"{'='*60}")
        print(f"  {'Condition':<20} {'Seed':<6} Status")
        print(f"  {'-'*40}")

        for algo_name, condition, seed in all_runs:
            run_name   = f"{algo_name}_{condition}_seed{seed}"
            model_path = os.path.join(model_base_dir, run_name, "final_model.zip")
            exists     = os.path.exists(model_path)
            status     = "✓ Done" if exists else "○ Pending"
            if exists:
                done += 1
            print(f"  {condition:<20} {seed:<6} {status}")

        print(f"\n  Progress: {done}/{total} runs completed")

    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run all BipedalWalker experiments on a single machine.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run everything (recommended — SAC and TD3 go first)
  python run_experiments.py --mode all

  # Run only one algorithm
  python run_experiments.py --mode all --algo SAC

  # Run primary conditions only (no hardcore)
  python run_experiments.py --mode primary

  # Check what has been completed
  python run_experiments.py --mode progress

  # Force a complete rerun (ignores existing final_model.zip files)
  python run_experiments.py --mode all --no-skip-done

  # Run two seeds of the same algorithm in parallel (within-algo only)
  python run_experiments.py --mode all --algo SAC --parallel --n-jobs 2
        """,
    )
    parser.add_argument(
        "--mode", type=str,
        choices=["primary", "hardcore", "all", "progress"],
        default="all",
        help="Which runs to execute (default: all)",
    )
    parser.add_argument(
        "--algo", type=str, default=None, choices=ALGORITHM_ORDER,
        help="Restrict to one algorithm (default: all five in order)",
    )
    parser.add_argument(
        "--timesteps", type=int, default=TOTAL_TIMESTEPS,
        help=f"Timesteps per run (default: {TOTAL_TIMESTEPS:,})",
    )
    parser.add_argument(
        "--skip-done", action=argparse.BooleanOptionalAction, default=True,
        help="Skip completed runs. Use --no-skip-done to force rerun.",
    )
    parser.add_argument(
        "--parallel", action="store_true", default=False,
        help="Run seeds in parallel within each algorithm (subprocess isolation).",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=2,
        help="Number of parallel jobs (default: 2). Only use within one algorithm.",
    )
    parser.add_argument(
        "--model-dir", type=str, default="models",
        help="Base directory for saved models (default: models)",
    )
    args = parser.parse_args()

    algo_list = [args.algo] if args.algo else ALGORITHM_ORDER

    if args.mode == "progress":
        print_progress(algo_list, model_base_dir=args.model_dir)
        sys.exit(0)

    all_failed = []

    for algo in algo_list:
        if args.mode == "primary":
            runs = get_primary_runs(algo)
        elif args.mode == "hardcore":
            runs = get_hardcore_runs(algo)
        else:
            runs = get_primary_runs(algo) + get_hardcore_runs(algo)

        if args.skip_done:
            runs = get_pending_runs(runs, model_base_dir=args.model_dir)

        if not runs:
            print(f"\n✓ All {algo} runs already completed.")
            continue

        print(f"\n{'#'*60}")
        print(f"#  Starting {algo} — {len(runs)} runs")
        print(f"{'#'*60}")

        n_jobs = min(max(1, args.n_jobs), len(runs))

        if args.parallel and n_jobs > 1:
            if n_jobs > 2:
                print(f"\n  [Warning] --n-jobs {n_jobs} is high (recommended max: 2).")
                print(f"  Proceed? [y/N] ", end="")
                if input().strip().lower() != "y":
                    print("  Skipped.")
                    continue
            result = run_parallel(
                runs=runs, n_jobs=n_jobs, timesteps=args.timesteps,
                model_base_dir=args.model_dir,
            )
        else:
            result = run_sequential(
                runs=runs, timesteps=args.timesteps,
                model_base_dir=args.model_dir,
            )

        print_summary(result, len(runs))
        all_failed.extend(result["failed"])

    print_progress(algo_list, model_base_dir=args.model_dir)

    if all_failed:
        print(f"\n  {len(all_failed)} run(s) failed across all algorithms.")
        print("  Re-run the same command — completed runs will be skipped.")
        sys.exit(1)

    sys.exit(0)
