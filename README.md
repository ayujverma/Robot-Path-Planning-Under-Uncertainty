# Robot Path Planning Under Uncertainty

Simulation code and experiment outputs for our CS 388D project on 2D grid navigation with noisy occupancy predictions, sensing radius `n`, optional line-of-sight occlusion, bounded LRU memory `M`, and the `GridBug1` fallback.

## Layout

```text
simulations/
  fast_simulator.c              C backend used for the multi-map sweeps
  grid_simulator_reference.py   Pure-Python reference implementation (used for step traces)
  run_all_experiments.py        Compiles fast_simulator.c and writes results/experiment_results.json
  run_error_model_comparison.py Runs the uniform vs. distance-graded error sweep (Paper Table 3)
  generate_plots.py             Generates the 4 PNG charts from experiment_results.json
  generate_animations.py        Generates the qualitative trace PNG and GIFs
results/
  experiment_results.json       Summary metrics across Experiments 1–4 (1,000 maps/point)
  error_model_comparison_results.json  Summary metrics for the Table 3 error-model sweep
  figures/                      PNG plots for Experiments 1–4 and the same-map race
  animations/                   GIFs for the planner race and line-of-sight shadows
```

## Reproducing Results

Requires Python 3 (`numpy`, `matplotlib`, `pillow`) and a C compiler (`cc`).

```bash
# Run all 4 experiments (1,000 reachable maps per point)
python simulations/run_all_experiments.py

# Run the uniform vs. distance-graded error comparison (Paper Table 3)
python simulations/run_error_model_comparison.py

# Plot static PNG figures into results/figures/
python simulations/generate_plots.py

# Generate the qualitative same-map figure and GIFs
python simulations/generate_animations.py
```

## Experiments Included

1. **Consistency vs. robustness (`exp1_consistency_vs_robustness.png`):** 16×16 grids (`ρ = 0.25`, `n = 2`, `M = 30`) sweeping prediction error `ε ∈ [0, 0.5]`, plus an adversarial ring predictor.
2. **WindowGuard vs. WindowGuard-LB (`exp2_windowguard_vs_lb_baffle_tradeoff.png`):** 24×24 S-baffle detour maps under perfect predictions (`λ = 0.4`) alongside adversarial recovery.
3. **Bounded memory sweep (`exp3_bounded_memory_thresholds.png`):** LRU memory `M ∈ [0, 256]` on 16×16 grids (`ε = 0.20`), measuring non-arrival rates and arriving competitive ratios.
4. **Line-of-sight shadows (`exp4_line_of_sight_shadow_cost.png`):** Paired 1,000-map sweep with line-of-sight off vs. on across sensor radii `n = 1..6` (`M = ∞`).
5. **Uniform vs. distance-graded errors (`run_error_model_comparison.py`, Paper Table 3):** 30×30 grids (`ρ = 0.2`, `n = 3`, `M = ∞`, 100 maps × 2 draws) comparing `Greedy` and `AdaptiveGuard` under uniform and distance-graded (`f(d) = ε · min(1, d/10)`) errors against `Naive` across `ε ∈ {0.01, 0.1, 0.2, 0.3, 0.4}`.
