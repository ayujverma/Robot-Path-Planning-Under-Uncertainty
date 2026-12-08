"""
Generate 4 uncluttered, presentation-ready PNG charts from results/experiment_results.json.
"""

import json
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.abspath(os.path.join(SIM_DIR, "..", "results"))
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

with open(os.path.join(RESULTS_DIR, "experiment_results.json")) as f:
    DATA = json.load(f)

# Consistent palette across all slides
COLORS = {
    "naive": "#64748b",   # Slate
    "greedy": "#e11d48",  # Crimson
    "wg": "#2563eb",      # Royal Blue
    "wg_lb": "#0d9488",   # Teal
    "ag": "#d97706",      # Amber
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def make_fig1():
    exp1 = DATA["exp1"]
    rand_pts = [r for r in exp1 if r["pred_mode"] == 0]
    adv_pt = [r for r in exp1 if r["pred_mode"] == 1][0]

    eps = [r["eps"] for r in rand_pts]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )

    # Left: Random error sweep
    for key, label, ls, mk in [
        ("greedy", "Greedy (β=|V|)", "-", "o"),
        ("wg", "WindowGuard", "-", "s"),
        ("ag", "AdaptiveGuard", "-", "^"),
        ("wg_lb", "WindowGuard-LB", "--", "D"),
    ]:
        ys = [r[key]["mean_ratio_all"] for r in rand_pts]
        ax1.plot(eps, ys, label=label, color=COLORS[key], linestyle=ls, marker=mk, lw=2.4, ms=6)

    # Naive arriving reference (note 8-11% fail at M=30)
    naive_arr = [r["naive"]["mean_ratio_arr"] for r in rand_pts]
    ax1.plot(eps, naive_arr, label="Naive (arriving; ~9.5% loop)", color=COLORS["naive"], ls=":", lw=2.0)

    ax1.axhline(1.0, color="#94a3b8", lw=1.0, ls="-.")
    ax1.set_title("Random Prediction Error (1,000 maps/point)")
    ax1.set_xlabel("Prediction Error Rate (ε)")
    ax1.set_ylabel("Mean Competitive Ratio (ALG / OPT)")
    ax1.set_ylim(0.7, 9.6)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=9.5, loc="upper left")
    ax1.annotate("Perfect predictions:\nall ML planners = 1.0", xy=(0.0, 1.0), xytext=(0.06, 2.3),
                 arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2),
                 fontsize=9.5, fontweight="bold", color="#1e293b")

    # Right: Adversarial predictions
    names = ["Greedy", "WindowGuard", "AdaptiveGuard", "WG-LB"]
    keys = ["greedy", "wg", "ag", "wg_lb"]
    vals = [adv_pt[k]["mean_ratio_all"] for k in keys]
    cols = [COLORS["greedy"], COLORS["wg"], COLORS["ag"], COLORS["wg_lb"]]

    bars = ax2.bar(names, vals, color=cols, width=0.58, edgecolor="#1e293b", linewidth=0.8)
    ax2.set_yscale("log")
    ax2.set_ylim(1, 500)
    ax2.set_title("Adversarial Predictions (Log Scale)")
    ax2.set_ylabel("Mean Ratio (Horizon = 20|V|)")
    ax2.tick_params(axis="x", rotation=18)
    for bar, v, k in zip(bars, vals, keys):
        txt = f"{v:.0f}×\n(100% loop)" if k == "greedy" else f"{v:.1f}×"
        ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.15, txt,
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0f172a")

    fig.suptitle("Consistency vs. Robustness Across Prediction Regimes (N=16, M=30, n=2)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "exp1_consistency_vs_robustness.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig2():
    exp2 = DATA["exp2"]
    adv_pt = [r for r in DATA["exp1"] if r["pred_mode"] == 1][0]

    xs = [r["mean_opt_over_l1"] for r in exp2]
    wg_y = [r["wg_mean_ratio"] for r in exp2]
    lb_y = [r["wglb_mean_ratio"] for r in exp2]
    sw_y = [r["wglb_switch_rate"] * 100 for r in exp2]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [2.0, 1.0]}
    )

    ax1.plot(xs, wg_y, label="WindowGuard (budget via L̂)", color=COLORS["wg"], marker="s", lw=2.5, ms=6)
    ax1.plot(xs, lb_y, label="WindowGuard-LB (budget via h₀)", color=COLORS["wg_lb"], marker="D", lw=2.5, ms=6)

    thresh = 1.0 / (1.0 - 0.4)  # 1.667
    ax1.axvline(thresh, color="#dc2626", ls="--", lw=1.8)
    ax1.text(thresh + 0.04, 4.6, "Prop 2 Threshold\n1 / (1 - λ) = 1.67",
             color="#dc2626", fontsize=9.5, fontweight="bold")

    ax1.set_title("Perfect Predictions on High-Detour Maps (λ = 0.4)")
    ax1.set_xlabel("Map Detour Ratio (OPT / ||s - g||₁)")
    ax1.set_ylabel("Mean Competitive Ratio (ALG / OPT)")
    ax1.set_ylim(0.7, 5.8)
    ax1.legend(frameon=True, facecolor="white", fontsize=9.5, loc="upper left")

    # Right: Adversarial recovery comparison
    names = ["WindowGuard\n(β=64)", "AdaptiveGuard\n(βmax=64)", "WG-LB\n(h₀ ignores β)"]
    vals = [adv_pt["wg"]["mean_ratio_all"], adv_pt["ag"]["mean_ratio_all"], adv_pt["wg_lb"]["mean_ratio_all"]]
    cols = [COLORS["wg"], COLORS["ag"], COLORS["wg_lb"]]
    bars = ax2.bar(names, vals, color=cols, width=0.55, edgecolor="#1e293b", linewidth=0.8)
    ax2.set_title("Adversarial Predictions (from Exp 1)")
    ax2.set_ylabel("Mean Competitive Ratio")
    ax2.set_ylim(0, 145)
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 3, f"{v:.1f}×",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")

    fig.suptitle("The WindowGuard vs. WindowGuard-LB Trade-off (§5.3 vs. §6.3.4, 1,000 maps/point)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "exp2_windowguard_vs_lb_baffle_tradeoff.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig3():
    exp3 = DATA["exp3"]
    Ms = [r["M"] for r in exp3]
    x_pos = np.arange(len(Ms))
    labels_x = [str(m) if m < 256 else "256\n(|V|)" for m in Ms]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    for key, label, mk in [
        ("naive", "Naive (no predictions)", "o"),
        ("greedy", "Greedy (ε=0.20)", "s"),
        ("wg", "WindowGuard (ε=0.20)", "^"),
        ("ag", "AdaptiveGuard (ε=0.20)", "D"),
    ]:
        fails = [r[key]["fail_rate"] * 100 for r in exp3]
        ax1.plot(x_pos, fails, label=label, color=COLORS[key], marker=mk, lw=2.4, ms=6)

    # Vertical threshold lines between discrete ticks: |W|=13 (idx 2), 2(n+1)^2=18 (idx 3)
    ax1.axvline(2, color="#475569", ls=":", lw=1.4)
    ax1.text(2.08, 76, "|W| = 13", fontsize=9, color="#334155", fontweight="bold")
    ax1.axvline(3, color="#0f172a", ls="--", lw=1.4)
    ax1.text(3.08, 60, "2(n+1)² = 18\n(no period-2 loops)", fontsize=9, color="#0f172a", fontweight="bold")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_x)
    ax1.set_title("Failure / Infinite-Loop Rate vs. Memory")
    ax1.set_xlabel("Memory Capacity M (FIFO cells)")
    ax1.set_ylabel("Non-Arrival Rate (%)")
    ax1.set_ylim(-3, 98)
    ax1.legend(frameon=True, facecolor="white", fontsize=9, loc="upper right")

    for key, label, mk in [
        ("naive", "Naive (arriving runs)", "o"),
        ("greedy", "Greedy (arriving, ε=0.20)", "s"),
        ("wg", "WindowGuard (ε=0.20)", "^"),
        ("ag", "AdaptiveGuard (ε=0.20)", "D"),
    ]:
        ratios = [r[key]["mean_ratio_arr"] for r in exp3]
        ax2.plot(x_pos, ratios, label=label, color=COLORS[key], marker=mk, lw=2.4, ms=6)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels_x)
    ax2.set_title("Mean Competitive Ratio (Arriving Runs)")
    ax2.set_xlabel("Memory Capacity M (FIFO cells)")
    ax2.set_ylabel("Mean ALG / OPT")
    ax2.set_ylim(0.9, 3.1)
    ax2.legend(frameon=True, facecolor="white", fontsize=9, loc="upper right")

    fig.suptitle("Effect of Bounded Memory Capacity M (N=16, ρ=0.25, n=2, 1,000 maps/point)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "exp3_bounded_memory_thresholds.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig4():
    exp4 = DATA["exp4"]
    no_los = sorted([r for r in exp4 if not r["los"]], key=lambda x: x["n"])
    with_los = sorted([r for r in exp4 if r["los"]], key=lambda x: x["n"])
    ns = [r["n"] for r in no_los]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)

    # Left: Naive (Proof 2)
    n_off = [r["naive"]["mean_ratio"] for r in no_los]
    n_on = [r["naive"]["mean_ratio"] for r in with_los]
    ax1.plot(ns, n_off, label="No Line of Sight (κₙ bound)", color=COLORS["naive"], lw=2.6, marker="o", ms=6)
    ax1.plot(ns, n_on, label="With Line of Sight (κ₁ bound)", color="#0f172a", ls="--", lw=2.6, marker="o", ms=6)
    ax1.fill_between(ns, n_off, n_on, color="#94a3b8", alpha=0.22, label="Shadow penalty gap")
    ax1.set_title("Naive (M=∞, No Predictions) — §6.4")
    ax1.set_xlabel("Sensor Radius n")
    ax1.set_ylabel("Mean Competitive Ratio (ALG / OPT)")
    ax1.set_xticks(ns)
    ax1.set_ylim(1.0, 1.80)
    ax1.legend(frameon=True, facecolor="white", fontsize=9.5, loc="upper right")

    # Right: WindowGuard (§6.4)
    w_off = [r["wg"]["mean_ratio"] for r in no_los]
    w_on = [r["wg"]["mean_ratio"] for r in with_los]
    ax2.plot(ns, w_off, label="WindowGuard: No LoS", color=COLORS["wg"], lw=2.6, marker="s", ms=6)
    ax2.plot(ns, w_on, label="WindowGuard: With LoS", color="#1e3a8a", ls="--", lw=2.6, marker="s", ms=6)
    ax2.fill_between(ns, w_off, w_on, color="#60a5fa", alpha=0.20, label="Shadow penalty (0% failures)")
    ax2.set_title("WindowGuard (M=∞, ε=0.15) — §6.4")
    ax2.set_xlabel("Sensor Radius n")
    ax2.set_xticks(ns)
    ax2.legend(frameon=True, facecolor="white", fontsize=9.5, loc="upper right")

    fig.suptitle("Cost of Line-of-Sight Shadows Across Sensor Radius n (Paired 1,000 maps/point, N=16, ρ=0.25)",
                 fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "exp4_line_of_sight_shadow_cost.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
