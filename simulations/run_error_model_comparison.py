"""
Run the uniform vs. distance-graded prediction-error comparison (Table 3 in the
CS 388D final paper) using fast_simulator.c with multiprocessing, and save
summary JSON to results/error_model_comparison_results.json.

Setup (Paper Section 8, Table 3):
  - N = 30 grid, s = (0, 0), g = (29, 29), wall density rho = 0.2 (Reach-conditioned)
  - Sensing window radius n = 3 (no line of sight), unlimited memory M = |V| = 900
  - 100 maps x 2 noise draws per cell (Naive ignores predictions and runs 1 draw/map)
  - Planners: Naive (baseline), Greedy (beta = |V|), AdaptiveGuard
    (beta_max = |V|, eps_ref = 0.2, lam0 = 0.5, lam_max = 0.9)
  - Error models: uniform (pred_mode = 0) and distance-graded f(d) = eps * min(1, d/10)
    (pred_mode = 2), across eps in {0.01, 0.1, 0.2, 0.3, 0.4}
  - Metric: average ratio E[T] / E[OPT]
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

from run_all_experiments import RESULTS_DIR, _ensure_shared_lib, _load_lib

# Paper Table 3 defaults (Section 8)
N = 30
V = N * N
RHO = 0.2
WINDOW_N = 3
MEMORY = V  # M = infinity on an N x N grid
LOS = 0
HORIZON = 20 * V

EPS_LIST = (0.01, 0.1, 0.2, 0.3, 0.4)
MODELS = (
    ("uniform", 0),
    ("graded", 2),
)
# (label, key, algo_id)
PLANNERS = (
    ("Greedy", "greedy", 1),
    ("AdaptiveGuard", "ag", 4),
)

# AdaptiveGuard parameters (Paper Section 8 Setup)
AG_BETA_MAX = float(V)
AG_EPS_REF = 0.2
AG_LAM0 = 0.5
AG_LAM_MAX = 0.9

DEFAULT_MAPS = 100
DEFAULT_DRAWS = 2
BASE_SEED = 6000


def _worker_map_batch(task):
    """Simulate Naive + all (planner, model, eps, draw) runs on a batch of maps."""
    map_indices, n_draws, base_seed = task
    lib = _load_lib()
    buf = (ctypes.c_uint8 * V)()
    arr = ctypes.c_int()
    sw = ctypes.c_int()
    rows = []

    for map_idx in map_indices:
        map_rng = ctypes.c_uint64(base_seed + map_idx * 1009)
        opt = lib.sample_reachable_map_c(
            N, RHO, ctypes.byref(map_rng), 0, 0, N - 1, N - 1, buf
        )

        # Naive baseline (ignores predictions, 1 deterministic run per map)
        naive_rng = ctypes.c_uint64(base_seed + map_idx * 1009 + 1)
        steps = lib.simulate_run_c(
            N, buf, 0, 0, N - 1, N - 1,
            WINDOW_N, MEMORY, LOS, 0, 0, 0.0, ctypes.byref(naive_rng),
            0.0, 0.5, AG_BETA_MAX, AG_EPS_REF, AG_LAM0, AG_LAM_MAX,
            HORIZON, ctypes.byref(arr), ctypes.byref(sw),
        )
        rows.append(("naive", "none", 0.0, steps, opt, arr.value, sw.value))

        # Greedy and AdaptiveGuard across both error models and all eps values
        for eps in EPS_LIST:
            for model_name, pred_mode in MODELS:
                for _, planner_key, algo_id in PLANNERS:
                    for draw in range(n_draws):
                        # Paired noise seed by (map_idx, draw) across planners/models
                        noise_rng = ctypes.c_uint64(
                            base_seed + 1_000_000 + map_idx * 1009 + draw * 97
                        )
                        steps = lib.simulate_run_c(
                            N, buf, 0, 0, N - 1, N - 1,
                            WINDOW_N, MEMORY, LOS, algo_id, pred_mode, eps,
                            ctypes.byref(noise_rng),
                            float(V), 0.5,
                            AG_BETA_MAX, AG_EPS_REF, AG_LAM0, AG_LAM_MAX,
                            HORIZON, ctypes.byref(arr), ctypes.byref(sw),
                        )
                        rows.append((planner_key, model_name, eps, steps, opt, arr.value, sw.value))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Run the uniform vs. distance-graded error comparison (Paper Table 3)."
    )
    parser.add_argument("--maps", type=int, default=DEFAULT_MAPS, help=f"Number of maps (default: {DEFAULT_MAPS})")
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS, help=f"Noise draws per map (default: {DEFAULT_DRAWS})")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1), help="Worker processes")
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(RESULTS_DIR, "error_model_comparison_results.json"),
        help="Path to write JSON summary",
    )
    parser.add_argument("--csv", type=str, default=None, help="Optional path to also write Table 3 CSV")
    args = parser.parse_args()

    t_start = time.time()
    _ensure_shared_lib()

    chunk = 4
    tasks = [
        (list(range(i, min(i + chunk, args.maps))), args.draws, BASE_SEED)
        for i in range(0, args.maps, chunk)
    ]

    grouped = defaultdict(lambda: {"steps": [], "opts": [], "fails": 0, "switches": 0})
    total_runs = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for batch_rows in ex.map(_worker_map_batch, tasks):
            for planner_key, model_name, eps, steps, opt, arrived, switched in batch_rows:
                g = grouped[(planner_key, model_name, eps)]
                g["steps"].append(steps)
                g["opts"].append(opt)
                if not arrived:
                    g["fails"] += 1
                g["switches"] += switched
                total_runs += 1

    def summarize(entry):
        steps_arr = np.asarray(entry["steps"], dtype=float)
        opts_arr = np.asarray(entry["opts"], dtype=float)
        n_runs = len(steps_arr)
        return {
            "runs": n_runs,
            "mean_T": float(np.mean(steps_arr)),
            "mean_OPT": float(np.mean(opts_arr)),
            "avg_ratio": float(np.mean(steps_arr) / np.mean(opts_arr)),
            "mean_per_run_ratio": float(np.mean(steps_arr / opts_arr)),
            "fail_rate": entry["fails"] / n_runs,
            "switch_rate": entry["switches"] / n_runs,
        }

    naive_stats = summarize(grouped[("naive", "none", 0.0)])

    results = {
        "config": {
            "N": N,
            "rho": RHO,
            "n": WINDOW_N,
            "M": "inf",
            "los": False,
            "dsat": 10,
            "maps": args.maps,
            "draws": args.draws,
            "eps_list": list(EPS_LIST),
            "adaptive_guard": {
                "beta_max": AG_BETA_MAX,
                "eps_ref": AG_EPS_REF,
                "lam0": AG_LAM0,
                "lam_max": AG_LAM_MAX,
            },
        },
        "naive": naive_stats,
        "table3": {},
    }

    header = ["Row"] + [f"{eps:g}" for eps in EPS_LIST]
    table_rows = []
    for label, planner_key, _ in PLANNERS:
        for model_name, _ in MODELS:
            row_key = f"{planner_key}_{model_name}"
            results["table3"][row_key] = {}
            vals = []
            for eps in EPS_LIST:
                st = summarize(grouped[(planner_key, model_name, eps)])
                results["table3"][row_key][f"{eps:g}"] = st
                vals.append(f"{st['avg_ratio']:.3f}")
            table_rows.append([f"{label}, {model_name}"] + vals)

    print(
        f"\nTable 3: Average ratio E[T]/E[OPT] vs. eps "
        f"(N={N}, rho={RHO}, n={WINDOW_N}, M=inf, {args.maps} maps x {args.draws} draws)"
    )
    print(f"Naive baseline (ignores predictions): {naive_stats['avg_ratio']:.3f}\n")

    col_w = [max(len(r[i]) for r in [header] + table_rows) for i in range(len(header))]
    fmt = "  ".join(
        f"{{:<{col_w[0]}}}" if i == 0 else f"{{:>{col_w[i]}}}" for i in range(len(header))
    )
    print(fmt.format(*header))
    print("  ".join("-" * w for w in col_w))
    for r in table_rows:
        print(fmt.format(*r))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nCompleted {total_runs} runs in {time.time() - t_start:.2f}s. Saved to {args.out}")

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(table_rows)
        print(f"Saved CSV to {args.csv}")


if __name__ == "__main__":
    main()
