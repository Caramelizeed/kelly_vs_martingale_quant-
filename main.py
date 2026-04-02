"""
main.py
-------
Entry point for the kelly_vs_martingale_quant research project.

Usage:
    python main.py                  # Full run (experiment + scenarios + plots)
    python main.py --no-plots       # Skip plotting (faster CI/headless)
    python main.py --quick          # 500 sims for quick testing
    python main.py --dynamic        # Use DynamicEdgeCoin (noisy p)
"""

import argparse
import sys
import os

# Ensure project root is on path when called as `python main.py`
sys.path.insert(0, os.path.dirname(__file__))

from config.params import PARAMS
from experiments.run_experiment import run as run_experiment
from experiments.scenario_analysis import run_all as run_scenarios
from visualization.plots import generate_all


def parse_args():
    p = argparse.ArgumentParser(description="Kelly vs Martingale Quant Simulator")
    p.add_argument("--no-plots",  action="store_true", help="Skip plot generation")
    p.add_argument("--quick",     action="store_true", help="500 simulations (fast)")
    p.add_argument("--dynamic",   action="store_true", help="Use dynamic edge coin")
    p.add_argument("--seed",      type=int, default=42, help="Random seed")
    return p.parse_args()


def main():
    args = parse_args()

    params = dict(PARAMS)
    if args.quick:
        params["simulations"] = 500
        print("[quick mode] Using 500 simulations.")

    print("\n" + "━" * 60)
    print("  KELLY vs MARTINGALE — QUANT RESEARCH SIMULATOR")
    print("━" * 60)
    print(f"  p={params['p']}  |  rounds={params['rounds']:,}  |  "
          f"sims={params['simulations']:,}  |  TC={params['transaction_cost']:.2%}")
    print("━" * 60)

    # ── 1. Main Monte Carlo experiment ───────────────────────────────────────
    all_metrics, all_results = run_experiment(
        params=params,
        dynamic_edge=args.dynamic,
        seed=args.seed,
    )

    # ── 2. Scenario analysis ──────────────────────────────────────────────────
    scenario_data = run_scenarios()

    # ── 3. Plots ──────────────────────────────────────────────────────────────
    if not args.no_plots:
        try:
            saved_paths = generate_all(all_results, all_metrics, scenario_data)
            print("Figures saved:")
            for p in saved_paths:
                print(f"  {p}")
        except Exception as e:
            print(f"[Warning] Plotting failed: {e}")
            print("  (Run with --no-plots to suppress)")
    else:
        print("[--no-plots] Skipping figure generation.")

    print("\nDone. ✓\n")


if __name__ == "__main__":
    main()
