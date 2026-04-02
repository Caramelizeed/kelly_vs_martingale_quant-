"""
experiments/scenario_analysis.py
----------------------------------
Stress-test strategies across a grid of parameters.

Scenarios tested:
    1. Edge sweep          — p from 0.48 (negative) to 0.60
    2. Transaction cost    — TC from 0% to 2%
    3. Kelly fraction      — α from 0.1 to 1.0 (full)
    4. Dynamic vs static   — compare DynamicEdgeCoin vs Coin
    5. Capital adequacy    — effect of initial capital on ruin probability

Each scenario returns a list of metric dicts suitable for plotting.
"""

from __future__ import annotations
import numpy as np
from copy import deepcopy
from typing import List, Dict, Any

from core.coin import Coin, DynamicEdgeCoin
from core.strategies import (
    KellyStrategy, MartingaleStrategy, FixedFractionStrategy
)
from core.simulator import Simulator, SimulationResult
from metrics import risk as R
from metrics import performance as P
from config.params import PARAMS


def _quick_run(strategy, coin_cls, coin_kwargs, params) -> List[SimulationResult]:
    """Run N_SIM paths quickly with given coin & strategy."""
    results = []
    n_sim = min(params["simulations"], 2000)  # cap for speed in scenarios
    for _ in range(n_sim):
        coin = coin_cls(**coin_kwargs)
        sim = Simulator(coin, strategy, params)
        results.append(sim.run())
        strategy.reset()
    return results


# ─────────────────────────────────────────────────────────────────────────────
# SCENARIO 1: Edge Sweep
# ─────────────────────────────────────────────────────────────────────────────

def scenario_edge_sweep(p_values=None) -> List[Dict]:
    """
    Vary win probability p from sub-fair to strong edge.
    Compare Kelly and Martingale ruin rates and median capital.
    """
    p_values = p_values or np.round(np.arange(0.48, 0.61, 0.02), 3)
    records = []

    for p in p_values:
        params = deepcopy(PARAMS)
        params["p"] = float(p)

        for strategy_name, strategy in [
            ("Kelly",      KellyStrategy(p, fraction=1.0)),
            ("Martingale", MartingaleStrategy(params["base_bet"])),
        ]:
            results = _quick_run(
                strategy, Coin, {"p": p}, params
            )
            records.append({
                "p":            float(p),
                "strategy":     strategy_name,
                "median_cap":   P.median_final_capital(results),
                "ruin_rate":    R.empirical_ruin_probability(results),
                "sharpe":       P.sharpe_ratio(results[0].history),
                "max_dd":       R.max_drawdown(results[0].history),
            })

    return records


# ─────────────────────────────────────────────────────────────────────────────
# SCENARIO 2: Transaction Cost Sweep
# ─────────────────────────────────────────────────────────────────────────────

def scenario_tc_sweep(tc_values=None) -> List[Dict]:
    """
    Vary transaction cost from 0% to 2%.
    Even a small TC dramatically erodes Kelly's edge.
    """
    tc_values = tc_values or np.round(np.arange(0.0, 0.021, 0.002), 4)
    records = []

    for tc in tc_values:
        params = deepcopy(PARAMS)
        params["transaction_cost"] = float(tc)
        p = params["p"]

        for strategy_name, strategy in [
            ("Kelly",             KellyStrategy(p, fraction=1.0)),
            ("Half Kelly",        KellyStrategy(p, fraction=0.5)),
            ("Martingale",        MartingaleStrategy(params["base_bet"])),
            ("Fixed Fraction 5%", FixedFractionStrategy(0.05)),
        ]:
            results = _quick_run(strategy, Coin, {"p": p}, params)
            records.append({
                "tc":          float(tc),
                "strategy":    strategy_name,
                "median_cap":  P.median_final_capital(results),
                "ruin_rate":   R.empirical_ruin_probability(results),
            })

    return records


# ─────────────────────────────────────────────────────────────────────────────
# SCENARIO 3: Kelly Fraction Sweep
# ─────────────────────────────────────────────────────────────────────────────

def scenario_kelly_fraction_sweep(fractions=None) -> List[Dict]:
    """
    Vary Kelly fraction α ∈ [0.1, 1.0].

    Theory predicts:
        - Median wealth maximised at α = 1.0 (full Kelly)
        - BUT: variance falls quadratically as α decreases
        - α = 0.5 (half Kelly) is the classic practitioner trade-off
    """
    fractions = fractions or np.round(np.arange(0.1, 1.05, 0.05), 3)
    records = []
    params = deepcopy(PARAMS)
    p = params["p"]

    for α in fractions:
        strategy = KellyStrategy(p, fraction=float(α))
        results = _quick_run(strategy, Coin, {"p": p}, params)

        growth = P.growth_rate_statistics(results)
        records.append({
            "fraction":       float(α),
            "median_cap":     P.median_final_capital(results),
            "mean_cap":       P.mean_final_capital(results),
            "ruin_rate":      R.empirical_ruin_probability(results),
            "geo_growth_med": growth.get("median", 0),
            "geo_growth_std": growth.get("std", 0),
            "max_dd":         R.max_drawdown(results[0].history),
        })

    return records


# ─────────────────────────────────────────────────────────────────────────────
# SCENARIO 4: Dynamic Edge (regime uncertainty)
# ─────────────────────────────────────────────────────────────────────────────

def scenario_dynamic_vs_static() -> Dict[str, List[SimulationResult]]:
    """
    Compare static edge (known p) vs dynamic edge (noisy p ~ N(p, σ²)).

    Real markets never have constant edge. This scenario shows
    how much strategy performance degrades under estimation uncertainty.
    """
    params = deepcopy(PARAMS)
    p = params["p"]

    out = {}
    for label, coin_cls, coin_kw in [
        ("Kelly Static",  Coin,            {"p": p}),
        ("Kelly Dynamic", DynamicEdgeCoin, {"p_base": p, "noise_std": params["edge_noise_std"]}),
        ("Martingale Static",  Coin,            {"p": p}),
        ("Martingale Dynamic", DynamicEdgeCoin, {"p_base": p, "noise_std": params["edge_noise_std"]}),
    ]:
        if "Kelly" in label:
            strategy = KellyStrategy(p, fraction=1.0)
        else:
            strategy = MartingaleStrategy(params["base_bet"])

        results = _quick_run(strategy, coin_cls, coin_kw, params)
        out[label] = results

    return out


# ─────────────────────────────────────────────────────────────────────────────
# SCENARIO 5: Capital Adequacy (ruin vs bankroll)
# ─────────────────────────────────────────────────────────────────────────────

def scenario_capital_adequacy(capital_multiples=None) -> List[Dict]:
    """
    Vary initial capital from 1× to 100× base_bet.
    Compares empirical ruin to Gambler's Ruin formula.

    Shows: Martingale ruin probability falls slowly; Kelly falls exponentially.
    """
    capital_multiples = capital_multiples or [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    records = []
    params = deepcopy(PARAMS)
    p = params["p"]
    bb = params["base_bet"]

    for mult in capital_multiples:
        params["initial_capital"] = bb * mult

        for strategy_name, strategy in [
            ("Kelly",      KellyStrategy(p, fraction=1.0)),
            ("Martingale", MartingaleStrategy(bb)),
        ]:
            results = _quick_run(strategy, Coin, {"p": p}, params)
            theo = R.theoretical_ruin_probability(p, bb * mult, bb)
            records.append({
                "capital_multiple": mult,
                "capital":          bb * mult,
                "strategy":         strategy_name,
                "ruin_empirical":   R.empirical_ruin_probability(results),
                "ruin_theoretical": theo,
                "median_cap":       P.median_final_capital(results),
            })

    return records


# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL
# ─────────────────────────────────────────────────────────────────────────────

def run_all() -> Dict[str, Any]:
    """Run every scenario and return results dict."""
    print("Running scenario analyses...")

    results = {}

    print("  1/5 Edge sweep...")
    results["edge_sweep"] = scenario_edge_sweep()

    print("  2/5 TC sweep...")
    results["tc_sweep"] = scenario_tc_sweep()

    print("  3/5 Kelly fraction sweep...")
    results["kelly_fraction"] = scenario_kelly_fraction_sweep()

    print("  4/5 Dynamic vs static edge...")
    results["dynamic_vs_static"] = scenario_dynamic_vs_static()

    print("  5/5 Capital adequacy...")
    results["capital_adequacy"] = scenario_capital_adequacy()

    print("All scenarios complete.\n")
    return results


if __name__ == "__main__":
    run_all()
