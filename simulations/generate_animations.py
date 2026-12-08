"""
Generate:
1) results/figures/qualitative_same_map_planner_race.png -- Static 1x4 comparison of Naive, Greedy, WindowGuard, AdaptiveGuard on the exact same map (M=12)
2) results/animations/qualitative_same_map_planner_race.gif -- Synchronized live animation of all 4 algorithms racing on that map
3) results/animations/qualitative_line_of_sight_xray_vs_flashlight.gif -- 1x2 animation showing Naive with No-LoS (X-ray) vs With-LoS (Flashlight shadows)
"""

import os
import random
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

import sys
SIM_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SIM_DIR)
from grid_simulator_reference import sample_reachable_map, bfs_shortest_path, simulate_run, get_window

RESULTS_DIR = os.path.abspath(os.path.join(SIM_DIR, "..", "results"))
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
ANIM_DIR = os.path.join(RESULTS_DIR, "animations")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ANIM_DIR, exist_ok=True)

COLORS = {
    "naive": "#64748b",
    "greedy": "#e11d48",
    "wg": "#2563eb",
    "ag": "#d97706",
}


def draw_grid_panel(ax, grid, s, g, opt_path, path, color, title, subtitle,
                    win_cells=None, mem_cells=None, switch_step=None, show_trail_arrows=True,
                    max_t=None):
    N = len(grid)
    bg = np.ones((N, N, 3), dtype=float)
    for r in range(N):
        for c in range(N):
            if grid[r][c] == 1:
                bg[r, c] = [0.15, 0.19, 0.27]
            else:
                bg[r, c] = [0.97, 0.98, 0.99]

    if mem_cells:
        for (r, c) in mem_cells:
            if grid[r][c] == 0:
                bg[r, c] = [0.89, 0.93, 0.99]
            else:
                bg[r, c] = [0.27, 0.33, 0.44]

    if win_cells:
        for (r, c) in win_cells:
            if grid[r][c] == 0:
                bg[r, c] = [0.74, 0.87, 1.00]
            else:
                bg[r, c] = [0.35, 0.43, 0.58]

    ax.imshow(bg, origin="upper", interpolation="nearest")

    ax.set_xticks(np.arange(-0.5, N, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N, 1), minor=True)
    ax.grid(which="minor", color="#cbd5e1", linestyle="-", linewidth=0.5)
    ax.set_xticks([])
    ax.set_yticks([])

    opt_r = [p[0] for p in opt_path]
    opt_c = [p[1] for p in opt_path]
    ax.plot(opt_c, opt_r, ls="--", lw=1.6, color="#94a3b8", alpha=0.85, zorder=2)

    sub = path if max_t is None else path[: max_t + 1]
    if len(sub) >= 2:
        pr = [p[0] for p in sub]
        pc = [p[1] for p in sub]
        ax.plot(pc, pr, color=color, lw=2.5, alpha=0.92, zorder=3)
        if show_trail_arrows and len(sub) > 3:
            step_every = max(3, len(sub) // 10)
            for k in range(0, len(sub) - 1, step_every):
                r0, c0 = sub[k]
                r1, c1 = sub[k + 1]
                ax.annotate("", xy=(c1, r1), xytext=(c0, r0),
                            arrowprops=dict(arrowstyle="->", color=color, lw=1.7, mutation_scale=10),
                            zorder=4)

    if switch_step is not None and switch_step < len(sub):
        sr, sc = sub[switch_step]
        ax.scatter([sc], [sr], marker="*", s=220, color="#facc15", edgecolor="#0f172a", linewidth=1.0, zorder=6)

    ax.scatter([s[1]], [s[0]], marker="s", s=85, color="#16a34a", edgecolor="white", linewidth=1.2, zorder=5)
    ax.scatter([g[1]], [g[0]], marker="D", s=85, color="#9333ea", edgecolor="white", linewidth=1.2, zorder=5)

    cur = sub[-1]
    ax.scatter([cur[1]], [cur[0]], marker="o", s=110, color=color, edgecolor="white", linewidth=1.6, zorder=7)

    ax.set_title(title, fontsize=12.5, fontweight="bold", color="#0f172a", pad=6)
    ax.set_xlabel(subtitle, fontsize=10, color="#334155", labelpad=6)


def make_same_map_visuals():
    rng = random.Random(101)
    for i in range(98):
        grid, opt = sample_reachable_map(14, 0.28, rng, (0, 0), (13, 13))
    s, g = (0, 0), (13, 13)
    opt_path = bfs_shortest_path(grid, s, g)
    opt = len(opt_path) - 1

    n, M = 2, 12
    prng_seed = 5000 + 97
    horizon = 130

    res_naive = simulate_run(grid, s, g, n, M, False, "naive", horizon=horizon, record_trace=True)
    res_greedy = simulate_run(grid, s, g, n, M, False, "greedy", eps=0.25, rng=random.Random(prng_seed), horizon=horizon, record_trace=True)
    res_wg = simulate_run(grid, s, g, n, M, False, "wg", eps=0.25, rng=random.Random(prng_seed), beta=30.0, lam=0.45, horizon=140, record_trace=True)
    res_ag = simulate_run(grid, s, g, n, M, False, "ag", eps=0.25, rng=random.Random(prng_seed), beta_max=30.0, eps_ref=0.18, lam0=0.35, lam_max=0.60, horizon=140, record_trace=True)

    print(f"Race Map OPT = {opt}")
    for nm, r in [("Naive", res_naive), ("Greedy", res_greedy), ("WG", res_wg), ("AG", res_ag)]:
        print(f"  {nm:7s}: steps={r.steps}, arrived={r.arrived}, loop={r.loop_detected}, switched_at={r.switched_at}, path_len={len(r.path)}")

    configs = [
        ("Naive (M=12)", res_naive, COLORS["naive"]),
        ("Greedy (ε=0.25)", res_greedy, COLORS["greedy"]),
        ("WindowGuard", res_wg, COLORS["wg"]),
        ("AdaptiveGuard", res_ag, COLORS["ag"]),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.5))
    for ax, (title, res, col) in zip(axes, configs):
        if res.arrived:
            sub = f"Arrived: T = {res.steps} ({res.steps/opt:.2f}×OPT)"
            if res.switched_at is not None:
                sub += f"\n★ GridBug1 switch @ t={res.switched_at}"
        elif res.loop_detected:
            sub = f"Trapped in infinite loop!\n(repeated state @ t={len(res.path)-1})"
        else:
            sub = f"Did not arrive by t={len(res.path)-1}\n(misled by noisy predictions)"
        draw_grid_panel(
            ax, grid, s, g, opt_path, res.path, col, title, sub,
            switch_step=res.switched_at, show_trail_arrows=True
        )

    legend_handles = [
        mpatches.Patch(color="#16a34a", label="Start (s)"),
        mpatches.Patch(color="#9333ea", label="Goal (g)"),
        plt.Line2D([0], [0], color="#94a3b8", ls="--", lw=1.8, label=f"True OPT ({opt} steps)"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#facc15", markeredgecolor="#0f172a", markersize=13, label="Switch to GridBug1"),
    ]
    fig.suptitle("All 4 Algorithms on the Same Map (14×14, n=2, M=12, ε=0.25)",
                 fontsize=14, fontweight="bold", y=0.98)
    fig.legend(handles=legend_handles, loc="upper center", ncol=4, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.92))
    plt.tight_layout(rect=[0, 0, 1, 0.85])
    out_png = os.path.join(FIG_DIR, "qualitative_same_map_planner_race.png")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_png)

    max_frames = max(len(r.path) for _, r, _ in configs)
    frames = []
    step_list = list(range(0, max_frames, 1)) + [max_frames - 1] * 10
    for t in step_list:
        fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.5))
        for ax, (title, res, col) in zip(axes, configs):
            cur_t = min(t, len(res.path) - 1)
            win = res.windows[cur_t] if cur_t < len(res.windows) else get_window(grid, res.path[cur_t], n, False)
            mem = res.memories[cur_t] if cur_t < len(res.memories) else []
            if cur_t == len(res.path) - 1 and res.arrived:
                sub = f"DONE: T = {res.steps} ({res.steps/opt:.2f}×OPT)"
            elif cur_t == len(res.path) - 1 and res.loop_detected:
                sub = "LOOP DETECTED (stuck)"
            elif cur_t == len(res.path) - 1 and not res.arrived:
                sub = f"STUCK / TIMEOUT (t={cur_t})"
            elif res.switched_at is not None and cur_t >= res.switched_at:
                sub = f"t = {cur_t} [★ GridBug1 mode]"
            else:
                sub = f"t = {cur_t} [Planner mode]"
            draw_grid_panel(
                ax, grid, s, g, opt_path, res.path, col, title, sub,
                win_cells=win, mem_cells=mem, switch_step=res.switched_at,
                show_trail_arrows=False, max_t=cur_t
            )
        fig.suptitle(f"Live Race on Same 14×14 Map (OPT = {opt}, M = 12, ε = 0.25)  |  Step t = {min(t, max_frames-1)}",
                     fontsize=13.5, fontweight="bold", y=0.97)
        plt.tight_layout(rect=[0, 0.04, 1, 0.93])
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        frames.append(Image.fromarray(buf))
        plt.close(fig)

    out_gif = os.path.join(ANIM_DIR, "qualitative_same_map_planner_race.gif")
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=100, loop=0)
    print("Saved", out_gif)


def make_los_gif():
    rng2 = random.Random(202)
    for i in range(107):
        grid, opt = sample_reachable_map(12, 0.25, rng2, (1, 1), (10, 10))
    s, g = (1, 1), (10, 10)
    opt_path = bfs_shortest_path(grid, s, g)
    opt = len(opt_path) - 1

    n = 4
    M = 144
    res_off = simulate_run(grid, s, g, n, M, False, "naive", record_trace=True)
    res_on = simulate_run(grid, s, g, n, M, True, "naive", record_trace=True)
    print(f"LoS demo OPT={opt}: No-LoS={res_off.steps}, With-LoS={res_on.steps}")

    max_frames = max(len(res_off.path), len(res_on.path))
    frames = []
    step_list = list(range(max_frames)) + [max_frames - 1] * 10
    for t in step_list:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.7))
        for ax, title, res, col, is_los in [
            (ax1, "No Line of Sight (X-Ray Window, n=4)", res_off, "#2563eb", False),
            (ax2, "With Line of Sight (Flashlight Shadows, n=4)", res_on, "#e11d48", True),
        ]:
            cur_t = min(t, len(res.path) - 1)
            win = res.windows[cur_t] if cur_t < len(res.windows) else get_window(grid, res.path[cur_t], n, is_los)
            mem = res.memories[cur_t] if cur_t < len(res.memories) else []
            if cur_t == len(res.path) - 1 and res.arrived:
                sub = f"DONE: T = {res.steps} steps ({res.steps/opt:.2f}×OPT)"
            else:
                sub = f"Step t = {cur_t}"
            draw_grid_panel(
                ax, grid, s, g, opt_path, res.path, col, title, sub,
                win_cells=win, mem_cells=mem, show_trail_arrows=False, max_t=cur_t
            )
        fig.suptitle(f"Line-of-Sight Shadows Hide Corner Walls (Naive, M=∞, OPT={opt})",
                     fontsize=13.5, fontweight="bold", y=0.99)
        plt.tight_layout()
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        frames.append(Image.fromarray(buf))
        plt.close(fig)

    out_gif = os.path.join(ANIM_DIR, "qualitative_line_of_sight_xray_vs_flashlight.gif")
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=180, loop=0)
    print("Saved", out_gif)


if __name__ == "__main__":
    make_same_map_visuals()
    make_los_gif()
