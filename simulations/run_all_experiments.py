"""
Run all 4 simulation suites (1,000 reachable maps per data point) using fast_simulator.c
with multiprocessing across CPU cores, and save summary JSON to results/experiment_results.json.
"""

from __future__ import annotations
import ctypes
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
C_PATH = os.path.join(SIM_DIR, "fast_simulator.c")
SO_PATH = os.path.join(SIM_DIR, "fast_simulator.so")
RESULTS_DIR = os.path.abspath(os.path.join(SIM_DIR, "..", "results"))


def _ensure_shared_lib():
    if not os.path.exists(SO_PATH) or os.path.getmtime(C_PATH) > os.path.getmtime(SO_PATH):
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", C_PATH, "-o", SO_PATH], check=True)


def _load_lib():
    _ensure_shared_lib()
    lib = ctypes.CDLL(SO_PATH)
    lib.sample_reachable_map_c.argtypes = [
        ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.sample_reachable_map_c.restype = ctypes.c_int
    lib.bfs_dist_c.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.bfs_dist_c.restype = ctypes.c_int
    lib.simulate_run_c.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.simulate_run_c.restype = ctypes.c_int
    return lib


# ---------------- Worker functions ----------------

def _worker_exp1(task):
    """Exp 1: Consistency vs Robustness for a single (eps, pred_mode) over 1000 maps."""
    idx, eps, pred_mode, n_maps, seed = task
    lib = _load_lib()
    N, rho, n, M = 16, 0.25, 2, 30
    V = N * N
    horizon = 20 * V
    rng = ctypes.c_uint64(seed)
    buf = (ctypes.c_uint8 * V)()
    arr = ctypes.c_int()
    sw = ctypes.c_int()

    algos = [
        ("naive", 0, 0.0, 0.5),
        ("greedy", 1, float(V), 0.5),
        ("wg", 2, 64.0, 0.5),
        ("wg_lb", 3, 64.0, 0.5),
        ("ag", 4, 64.0, 0.5),
    ]
    stats = {name: {"ratios_all": [], "ratios_arr": [], "fails": 0, "switches": 0} for name, *_ in algos}

    for _ in range(n_maps):
        opt = lib.sample_reachable_map_c(N, rho, ctypes.byref(rng), 0, 0, N - 1, N - 1, buf)
        for name, algo_i, beta_val, lam_val in algos:
            steps = lib.simulate_run_c(
                N, buf, 0, 0, N - 1, N - 1,
                n, M, 0, algo_i, pred_mode, eps, ctypes.byref(rng),
                beta_val, lam_val, 64.0, 0.28, 0.40, 0.60,
                horizon, ctypes.byref(arr), ctypes.byref(sw),
            )
            r = steps / opt
            stats[name]["ratios_all"].append(r)
            if arr.value:
                stats[name]["ratios_arr"].append(r)
            else:
                stats[name]["fails"] += 1
            stats[name]["switches"] += sw.value

    out = {"eps": eps, "pred_mode": pred_mode}
    for name in stats:
        ra = stats[name]["ratios_all"]
        rr = stats[name]["ratios_arr"]
        out[name] = {
            "mean_ratio_all": float(np.mean(ra)),
            "mean_ratio_arr": float(np.mean(rr)) if rr else None,
            "fail_rate": stats[name]["fails"] / n_maps,
            "switch_rate": stats[name]["switches"] / n_maps,
        }
    return idx, out


def _worker_exp2(task):
    """Exp 2: WG vs WG-LB on S-baffle maps of depth d under perfect predictions (1000 maps)."""
    idx, depth, n_maps, seed = task
    lib = _load_lib()
    N, n, M = 24, 2, 24 * 24
    V = N * N
    sr, sc = 1, 12
    gr, gc = 21, 12
    horizon = 20 * V
    rng = ctypes.c_uint64(seed)
    buf = (ctypes.c_uint8 * V)()
    arr = ctypes.c_int()
    sw = ctypes.c_int()

    wg_ratios, wglb_ratios = [], []
    detour_ratios = []
    wglb_sw = 0
    l1_sg = abs(gr - sr) + abs(gc - sc)

    collected = 0
    while collected < n_maps:
        _ = lib.sample_reachable_map_c(N, 0.05, ctypes.byref(rng), sr, sc, gr, gc, buf)
        if depth > 0:
            # S-baffle: row 7 blocks left->right, row 15 blocks right->left
            for cc in range(0, min(N - 1, 12 + depth)):
                buf[7 * N + cc] = 1
            for cc in range(max(1, 12 - depth), N):
                buf[15 * N + cc] = 1
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                if abs(dr) + abs(dc) <= 2:
                    rr, cc = sr + dr, sc + dc
                    if 0 <= rr < N and 0 <= cc < N:
                        buf[rr * N + cc] = 0
        buf[gr * N + gc] = 0
        opt = lib.bfs_dist_c(N, buf, sr, sc, gr, gc)
        if opt <= 0:
            continue
        collected += 1
        detour_ratios.append(opt / l1_sg)
        s_wg = lib.simulate_run_c(
            N, buf, sr, sc, gr, gc, n, M, 0, 2, 0, 0.0, ctypes.byref(rng),
            256.0, 0.4, 256.0, 0.28, 0.4, 0.6, horizon, ctypes.byref(arr), ctypes.byref(sw)
        )
        s_lb = lib.simulate_run_c(
            N, buf, sr, sc, gr, gc, n, M, 0, 3, 0, 0.0, ctypes.byref(rng),
            256.0, 0.4, 256.0, 0.28, 0.4, 0.6, horizon, ctypes.byref(arr), ctypes.byref(sw)
        )
        wg_ratios.append(s_wg / opt)
        wglb_ratios.append(s_lb / opt)
        wglb_sw += sw.value

    return idx, {
        "depth": depth,
        "mean_opt_over_l1": float(np.mean(detour_ratios)),
        "wg_mean_ratio": float(np.mean(wg_ratios)),
        "wglb_mean_ratio": float(np.mean(wglb_ratios)),
        "wglb_switch_rate": wglb_sw / n_maps,
    }


def _worker_exp3(task):
    """Exp 3: Memory sweep M = 0..256 (1000 maps per M)."""
    idx, M, n_maps, seed = task
    lib = _load_lib()
    N, rho, n = 16, 0.25, 2
    V = N * N
    horizon = 20 * V
    rng = ctypes.c_uint64(seed)
    buf = (ctypes.c_uint8 * V)()
    arr = ctypes.c_int()
    sw = ctypes.c_int()

    algos = [
        ("naive", 0, 0.0),
        ("greedy", 1, 0.20),
        ("wg", 2, 0.20),
        ("ag", 4, 0.20),
    ]
    stats = {name: {"arr_ratios": [], "fails": 0} for name, *_ in algos}

    for _ in range(n_maps):
        opt = lib.sample_reachable_map_c(N, rho, ctypes.byref(rng), 0, 0, N - 1, N - 1, buf)
        for name, algo_i, eps in algos:
            steps = lib.simulate_run_c(
                N, buf, 0, 0, N - 1, N - 1,
                n, M, 0, algo_i, 0, eps, ctypes.byref(rng),
                64.0, 0.5, 64.0, 0.15, 0.4, 0.6,
                horizon, ctypes.byref(arr), ctypes.byref(sw),
            )
            if arr.value:
                stats[name]["arr_ratios"].append(steps / opt)
            else:
                stats[name]["fails"] += 1

    out = {"M": M}
    for name in stats:
        rr = stats[name]["arr_ratios"]
        out[name] = {
            "fail_rate": stats[name]["fails"] / n_maps,
            "mean_ratio_arr": float(np.mean(rr)) if rr else None,
        }
    return idx, out


def _worker_exp4(task):
    """Exp 4: LoS OFF vs LoS ON across sensor radius n=1..6 (1000 maps each)."""
    idx, n, los, n_maps, seed = task
    lib = _load_lib()
    N, rho = 16, 0.25
    V = N * N
    M = V  # M = infinity on 16x16 grid
    horizon = 20 * V
    rng = ctypes.c_uint64(seed)
    buf = (ctypes.c_uint8 * V)()
    arr = ctypes.c_int()
    sw = ctypes.c_int()

    algos = [
        ("naive", 0, 0.0),
        ("wg", 2, 0.15),
        ("ag", 4, 0.15),
    ]
    stats = {name: {"ratios": [], "fails": 0} for name, *_ in algos}

    for _ in range(n_maps):
        opt = lib.sample_reachable_map_c(N, rho, ctypes.byref(rng), 0, 0, N - 1, N - 1, buf)
        for name, algo_i, eps in algos:
            steps = lib.simulate_run_c(
                N, buf, 0, 0, N - 1, N - 1,
                n, M, los, algo_i, 0, eps, ctypes.byref(rng),
                64.0, 0.5, 64.0, 0.20, 0.4, 0.6,
                horizon, ctypes.byref(arr), ctypes.byref(sw),
            )
            stats[name]["ratios"].append(steps / opt)
            if not arr.value:
                stats[name]["fails"] += 1

    out = {"n": n, "los": bool(los)}
    for name in stats:
        out[name] = {
            "mean_ratio": float(np.mean(stats[name]["ratios"])),
            "max_ratio": float(np.max(stats[name]["ratios"])),
            "fail_rate": stats[name]["fails"] / n_maps,
        }
    return idx, out


def main():
    t_start = time.time()
    n_maps = 1000

    # Exp 1 tasks
    eps_list = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    exp1_tasks = [(i, eps, 0, n_maps, 1000 + i) for i, eps in enumerate(eps_list)]
    exp1_tasks.append((len(eps_list), 0.0, 1, n_maps, 2000))  # Adversarial

    # Exp 2 tasks (S-baffle depths 0..10 on 24x24 grid)
    hw_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    exp2_tasks = [(i, hw, n_maps, 3000 + i) for i, hw in enumerate(hw_list)]

    # Exp 3 tasks (M sweep)
    M_list = [0, 6, 13, 18, 30, 60, 120, 256]
    exp3_tasks = [(i, M, n_maps, 4000 + i) for i, M in enumerate(M_list)]

    # Exp 4 tasks (n sweep, LoS 0 and 1 — paired seeds so LoS 0 and 1 test identical maps!)
    n_list = [1, 2, 3, 4, 5, 6]
    exp4_tasks = []
    idx = 0
    for los in (0, 1):
        for j, n in enumerate(n_list):
            exp4_tasks.append((idx, n, los, n_maps, 5000 + j))
            idx += 1

    results = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        t0 = time.time()
        r1 = [None] * len(exp1_tasks)
        for i, res in ex.map(_worker_exp1, exp1_tasks):
            r1[i] = res
        results["exp1"] = r1
        print(f"Exp 1 done in {time.time()-t0:.2f}s")

        t0 = time.time()
        r2 = [None] * len(exp2_tasks)
        for i, res in ex.map(_worker_exp2, exp2_tasks):
            r2[i] = res
        results["exp2"] = r2
        print(f"Exp 2 done in {time.time()-t0:.2f}s")

        t0 = time.time()
        r3 = [None] * len(exp3_tasks)
        for i, res in ex.map(_worker_exp3, exp3_tasks):
            r3[i] = res
        results["exp3"] = r3
        print(f"Exp 3 done in {time.time()-t0:.2f}s")

        t0 = time.time()
        r4 = [None] * len(exp4_tasks)
        for i, res in ex.map(_worker_exp4, exp4_tasks):
            r4[i] = res
        results["exp4"] = r4
        print(f"Exp 4 done in {time.time()-t0:.2f}s")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "experiment_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"All 4 experiments (1,000 maps/point) completed in {time.time()-t_start:.2f}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
