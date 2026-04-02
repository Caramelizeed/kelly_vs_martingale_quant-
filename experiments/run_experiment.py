"""
experiments/run_experiment.py
------------------------------
Full Monte Carlo experiment: runs all strategies, collects structured results,
computes and prints a comprehensive risk/performance report.

Usage:
    python -m experiments.run_experiment
    or called via main.py
"""

from __future__ import annotations
import numpy as np
from typing import Dict, List

from core.coin import Coin, DynamicEdgeCoin
from core.strategies import (
    KellyStrategy,
    HalfKellyStrategy,
    QuarterKellyStrategy,
    MartingaleStrategy,
    AntiMartingaleStrategy,
    FixedFractionStrategy,
    FixedBetStrategy,
)
from core.simulator import Simulator, SimulationResult
from metrics import risk as R
from metrics import performance as P
from config.params import PARAMS


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _build_strategies(params: dict) -> Dict[str, object]:
    """Instantiate all strategies from config. Central factory."""
    p   = params["p"]
    bb  = params["base_bet"]
    ff  = params["fixed_fraction"]

    return {
        "Full Kelly":         KellyStrategy(p, fraction=1.0),
        "Half Kelly":         HalfKellyStrategy(p),
        "Quarter Kelly":      QuarterKellyStrategy(p),
        "Martingale":         MartingaleStrategy(bb),
        "Anti-Martingale":    AntiMartingaleStrategy(bb, max_streak=4),
        "Fixed Fraction 5%":  FixedFractionStrategy(ff),
        "Fixed Bet":          FixedBetStrategy(bb),
    }


def run_strategy(
    strategy,
    params: dict,
    dynamic_edge: bool = False,
    seed: int = None,
) -> List[SimulationResult]:
    """
    Run `params['simulations']` Monte Carlo paths for a single strategy.

    Parameters
    ----------
    strategy     : Strategy instance
    params       : global PARAMS dict
    dynamic_edge : if True, use DynamicEdgeCoin (noisy p)
    seed         : random seed for reproducibility

    Returns
    -------
    List[SimulationResult]
    """
    if seed is not None:
        np.random.seed(seed)

    results: List[SimulationResult] = []
    n_sim = params["simulations"]

    for _ in range(n_sim):
        if dynamic_edge:
            coin = DynamicEdgeCoin(params["p"], noise_std=params["edge_noise_std"])
        else:
            coin = Coin(params["p"])

        sim = Simulator(coin, strategy, params)
        results.append(sim.run())

        # Reset strategy state for next path
        strategy.reset()

    return results


# ─────────────────────────────────────────────────────────────────────────────
# REPORTING
# ─────────────────────────────────────────────────────────────────────────────

def _report(name: str, results: List[SimulationResult], params: dict) -> dict:
    """Compute all metrics for one strategy and return as dict."""
    init = params["initial_capital"]
    finals = [r.final_capital for r in results]
    # Use median path for path-level metrics (avoid cherry-picking)
    median_idx = np.argsort(finals)[len(finals) // 2]
    rep_history = results[median_idx].history

    mdd           = R.max_drawdown(rep_history)
    emp_ruin      = R.empirical_ruin_probability(results)
    theo_ruin     = R.theoretical_ruin_probability(params["p"], init, params["base_bet"])
    var_95        = R.value_at_risk(finals, confidence=0.95)
    es_95         = R.expected_shortfall(finals, init, confidence=0.95)
    sharpe        = P.sharpe_ratio(rep_history)
    sortino       = P.sortino_ratio(rep_history)
    omega         = P.omega_ratio(rep_history)
    calmar        = R.calmar_ratio(rep_history)
    median_cap    = P.median_final_capital(results)
    mean_cap      = P.mean_final_capital(results)
    win_rt        = P.win_rate(results)
    growth_stats  = P.growth_rate_statistics(results)

    return {
        "Strategy":           name,
        "Mean Capital ($)":   round(mean_cap, 2),
        "Median Capital ($)": round(median_cap, 2),
        "Win Rate":           f"{win_rt:.1%}",
        "Ruin (Empirical)":   f"{emp_ruin:.2%}",
        "Ruin (Theoretical)": f"{theo_ruin:.4%}",
        "Max Drawdown":       f"{mdd:.2%}",
        "VaR 95% ($)":        round(var_95, 2),
        "ES 95% ($)":         round(es_95, 2),
        "Sharpe":             round(sharpe, 3),
        "Sortino":            round(sortino, 3),
        "Omega":              round(omega, 3),
        "Calmar":             round(calmar, 3),
        "Geo. Growth (median)": f"{growth_stats.get('median', 0):.4%}",
    }


def print_report(all_metrics: List[dict]) -> None:
    """Pretty-print comparison table to stdout."""
    keys = list(all_metrics[0].keys())
    col_w = 22

    header = "".join(k.ljust(col_w) for k in keys)
    print("\n" + "=" * len(header))
    print("  KELLY vs MARTINGALE — MONTE CARLO RESULTS")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for row in all_metrics:
        print("".join(str(row[k]).ljust(col_w) for k in keys))
    print("=" * len(header))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def run(params: dict = None, dynamic_edge: bool = False, seed: int = 42) -> List[dict]:
    """
    Full experiment: all strategies × params['simulations'] paths each.

    Parameters
    ----------
    params       : override PARAMS (default uses config/params.py)
    dynamic_edge : use DynamicEdgeCoin if True
    seed         : global random seed

    Returns
    -------
    List[dict]  one metrics dict per strategy (for further analysis / plotting)
    """
    params = params or PARAMS
    strategies = _build_strategies(params)

    all_results: Dict[str, List[SimulationResult]] = {}
    all_metrics: List[dict] = []

    print(f"\nRunning {params['simulations']:,} Monte Carlo simulations × "
          f"{len(strategies)} strategies × {params['rounds']:,} rounds each...")
    print(f"Edge: p={params['p']}, TC={params['transaction_cost']:.2%}, "
          f"Dynamic: {dynamic_edge}")

    for name, strategy in strategies.items():
        results = run_strategy(strategy, params, dynamic_edge=dynamic_edge, seed=seed)
        all_results[name] = results
        metrics = _report(name, results, params)
        all_metrics.append(metrics)
        print(f"  ✓  {name:<22} | median=${P.median_final_capital(results):>10,.0f} "
              f"| ruin={R.empirical_ruin_probability(results):.1%}")

    print_report(all_metrics)
    return all_metrics, all_results


if __name__ == "__main__":
    run()
