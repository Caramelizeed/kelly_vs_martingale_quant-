"""
metrics/risk.py
---------------
Risk metrics used by institutional quant funds.

All formulae are implementation-grade with proper edge-case handling.

References:
    - Magdon-Ismail & Atiya (2004): Exact MDD distribution
    - Rockafellar & Uryasev (2000): CVaR / Expected Shortfall
    - Lo (2002): Sharpe ratio statistics
"""

from __future__ import annotations
import numpy as np
from typing import List


# ─────────────────────────────────────────────────────────────────────────────
# DRAWDOWN METRICS
# ─────────────────────────────────────────────────────────────────────────────

def max_drawdown(history: List[float]) -> float:
    """
    Maximum Drawdown (MDD).

    MDD = max over time of [ (peak_t - trough_t) / peak_t ]

    Ranges from 0 (no drawdown ever) to 1 (total ruin).
    Industry threshold for strategy rejection: MDD > 0.20 (20%).

    Parameters
    ----------
    history : list of capital values (chronological)

    Returns
    -------
    float  MDD as a fraction [0, 1]
    """
    if len(history) < 2:
        return 0.0

    arr  = np.array(history, dtype=float)
    peak = np.maximum.accumulate(arr)

    # Avoid division by zero if peak is somehow 0
    peak = np.where(peak == 0, 1e-9, peak)
    drawdowns = (peak - arr) / peak
    return float(np.max(drawdowns))


def calmar_ratio(history: List[float], periods_per_year: int = 252) -> float:
    """
    Calmar Ratio = Annualised Return / Max Drawdown.

    Used by CTAs and hedge funds to measure risk-adjusted performance.
    A Calmar > 1.0 is considered good; > 3.0 is excellent.

    Parameters
    ----------
    history          : capital history
    periods_per_year : 252 for daily, 52 for weekly, 12 for monthly
    """
    mdd = max_drawdown(history)
    if mdd == 0:
        return float("inf")

    arr = np.array(history, dtype=float)
    total_return = (arr[-1] - arr[0]) / arr[0]
    n_periods = len(arr) - 1
    ann_return = (1 + total_return) ** (periods_per_year / n_periods) - 1

    return ann_return / mdd


def drawdown_series(history: List[float]) -> np.ndarray:
    """Return the full drawdown time-series (not just the max)."""
    arr  = np.array(history, dtype=float)
    peak = np.maximum.accumulate(arr)
    peak = np.where(peak == 0, 1e-9, peak)
    return (peak - arr) / peak


# ─────────────────────────────────────────────────────────────────────────────
# VALUE AT RISK & EXPECTED SHORTFALL
# ─────────────────────────────────────────────────────────────────────────────

def value_at_risk(final_capitals: List[float], confidence: float = 0.95) -> float:
    """
    Historical Value at Risk (VaR) at given confidence level.

    VaR_α = -Q_{1-α}(P&L distribution)

    Interpretation: "With probability α we will not lose more than VaR_α."
    Regulatory standard: 95% and 99% VaR.

    Parameters
    ----------
    final_capitals : list of terminal capital values across Monte Carlo paths
    confidence     : e.g. 0.95 → 95% VaR

    Returns
    -------
    float  Dollar loss at VaR threshold (positive = loss)
    """
    arr = np.array(final_capitals, dtype=float)
    quantile = np.percentile(arr, (1 - confidence) * 100)
    return float(arr[0] - quantile) if len(arr) > 0 else 0.0


def expected_shortfall(
    final_capitals: List[float],
    initial_capital: float,
    confidence: float = 0.95
) -> float:
    """
    Expected Shortfall (ES) / Conditional VaR (CVaR).

    ES_α = E[ Loss | Loss > VaR_α ]

    Coherent risk measure (unlike VaR). Required under Basel III / FRTB.
    Always ≥ VaR; captures tail risk that VaR ignores.

    Parameters
    ----------
    final_capitals  : terminal capitals across Monte Carlo paths
    initial_capital : starting capital (for P&L calculation)
    confidence      : tail threshold (e.g. 0.95)

    Returns
    -------
    float  Expected dollar loss in the worst (1-α)% of scenarios
    """
    arr = np.array(final_capitals, dtype=float)
    pnl = arr - initial_capital            # P&L (negative = loss)
    var_threshold = np.percentile(pnl, (1 - confidence) * 100)
    tail = pnl[pnl <= var_threshold]

    if len(tail) == 0:
        return 0.0
    return float(-np.mean(tail))


# ─────────────────────────────────────────────────────────────────────────────
# RUIN PROBABILITY
# ─────────────────────────────────────────────────────────────────────────────

def empirical_ruin_probability(results) -> float:
    """
    P(ruin) estimated from Monte Carlo paths.

    Parameters
    ----------
    results : list of SimulationResult objects

    Returns
    -------
    float  Fraction of paths that were ruined
    """
    if not results:
        return 0.0
    return sum(1 for r in results if r.ruined) / len(results)


def theoretical_ruin_probability(p: float, capital: float, base_bet: float) -> float:
    """
    Gambler's Ruin formula for finite capital game.

    For a random walk with P(win)=p, P(lose)=q=1-p,
    starting at capital C, with absorbing barrier at 0 and target T→∞:

        P(ruin) = (q/p)^(C / unit_bet)   if p ≠ 0.5
        P(ruin) = 1                        if p ≤ 0.5

    This is exact for fixed-bet strategies and an approximation for others.

    Parameters
    ----------
    p        : win probability
    capital  : starting bankroll (in units of base_bet)
    base_bet : unit stake

    Returns
    -------
    float  Theoretical ruin probability ∈ [0, 1]
    """
    q = 1 - p
    if p <= 0.5:
        return 1.0  # Negative or zero edge → eventual ruin is certain
    n = capital / base_bet           # Number of base units
    ratio = q / p                    # < 1 when p > 0.5
    ruin_prob = ratio ** n
    return float(np.clip(ruin_prob, 0.0, 1.0))
