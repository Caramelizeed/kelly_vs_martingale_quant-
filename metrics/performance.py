"""
metrics/performance.py
----------------------
Return and performance metrics used in quantitative finance.

All metrics are consistent with industry standards (CFA, GIPS, academic literature).

References:
    - Sharpe (1966): Mutual fund performance
    - Sortino & van der Meer (1991): Downside risk
    - Lo (2002): Statistics of Sharpe ratios
"""

from __future__ import annotations
import numpy as np
from typing import List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# RETURN SERIES
# ─────────────────────────────────────────────────────────────────────────────

def period_returns(history: List[float]) -> np.ndarray:
    """
    Simple period-over-period returns: r_t = (W_t - W_{t-1}) / W_{t-1}

    Parameters
    ----------
    history : capital values

    Returns
    -------
    np.ndarray  returns of length (n-1)
    """
    arr = np.array(history, dtype=float)
    denom = arr[:-1]
    safe_denom = np.where(denom == 0, 1e-9, denom)
    return np.diff(arr) / safe_denom


def log_returns(history: List[float]) -> np.ndarray:
    """
    Log returns: r_t = ln(W_t / W_{t-1})

    Preferred in continuous-time finance. Additive over time.
    More appropriate for compounding strategies like Kelly.
    """
    arr = np.array(history, dtype=float)
    arr = np.where(arr <= 0, 1e-9, arr)
    return np.diff(np.log(arr))


def total_return(history: List[float]) -> float:
    """Total return over the full history: (W_n - W_0) / W_0"""
    if len(history) < 2 or history[0] == 0:
        return -1.0
    return (history[-1] - history[0]) / history[0]


def geometric_mean_return(history: List[float]) -> float:
    """
    Geometric mean period return (CAGR basis per round).

        G = (W_n / W_0)^(1/n) - 1

    This is the correct measure of compound growth — not the arithmetic mean.
    Kelly maximises this quantity.
    """
    if len(history) < 2 or history[0] <= 0 or history[-1] <= 0:
        return -1.0
    n = len(history) - 1
    return (history[-1] / history[0]) ** (1.0 / n) - 1


# ─────────────────────────────────────────────────────────────────────────────
# RISK-ADJUSTED METRICS
# ─────────────────────────────────────────────────────────────────────────────

def sharpe_ratio(
    history: List[float],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252
) -> float:
    """
    Annualised Sharpe Ratio.

        SR = (μ_r - r_f) / σ_r  ×  √(periods_per_year)

    where μ_r and σ_r are the mean and std of period returns.

    Interpretation: SR > 1.0 good; > 2.0 excellent; > 3.0 exceptional.
    Note: Lo (2002) shows SR is biased upward with autocorrelated returns.

    Parameters
    ----------
    risk_free_rate   : per-period risk-free rate (e.g. 0.0 for this simulation)
    periods_per_year : annualisation factor
    """
    rets = period_returns(history)
    if len(rets) == 0 or np.std(rets) < 1e-12:
        return 0.0
    excess = rets - risk_free_rate
    return float(np.mean(excess) / np.std(rets) * np.sqrt(periods_per_year))


def sortino_ratio(
    history: List[float],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252
) -> float:
    """
    Sortino Ratio — penalises only downside volatility.

        Sortino = (μ_r - r_f) / σ_downside  ×  √(periods_per_year)

    where σ_downside = std of returns below the risk-free rate (MAR).

    Better than Sharpe for asymmetric return distributions (like Martingale).
    """
    rets = period_returns(history)
    if len(rets) == 0:
        return 0.0
    excess   = rets - risk_free_rate
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf")
    downside_std = np.sqrt(np.mean(downside ** 2))
    if downside_std < 1e-12:
        return 0.0
    return float(np.mean(excess) / downside_std * np.sqrt(periods_per_year))


def omega_ratio(history: List[float], threshold: float = 0.0) -> float:
    """
    Omega Ratio.

        Ω(τ) = E[max(r - τ, 0)] / E[max(τ - r, 0)]

    Ratio of probability-weighted gains above threshold τ
    to probability-weighted losses below τ. Ω > 1 means more gain than loss.
    Captures full return distribution (not just first two moments like Sharpe).
    """
    rets = period_returns(history)
    if len(rets) == 0:
        return 1.0
    gains  = np.sum(np.maximum(rets - threshold, 0))
    losses = np.sum(np.maximum(threshold - rets, 0))
    if losses < 1e-12:
        return float("inf")
    return float(gains / losses)


# ─────────────────────────────────────────────────────────────────────────────
# AGGREGATE (MONTE CARLO) METRICS
# ─────────────────────────────────────────────────────────────────────────────

def median_final_capital(results) -> float:
    """
    Median terminal capital across all Monte Carlo paths.

    Median is more informative than mean for skewed distributions
    (Martingale can have large means driven by rare lucky streaks).
    Kelly maximises median wealth in the long run.
    """
    caps = [r.final_capital for r in results]
    return float(np.median(caps)) if caps else 0.0


def mean_final_capital(results) -> float:
    vals = [r.final_capital for r in results]
    return float(np.mean(vals)) if vals else 0.0


def win_rate(results) -> float:
    """Fraction of simulations ending with more capital than initial."""
    if not results:
        return 0.0
    initial = results[0].history[0] if results[0].history else 0
    return sum(1 for r in results if r.final_capital > initial) / len(results)


def growth_rate_statistics(results) -> dict:
    """
    Summary statistics of the geometric growth rate across paths.

    g_i = (W_n / W_0)^(1/n) - 1 per simulation i
    Returns mean, std, median, p5, p95 of g.
    """
    rates = []
    for r in results:
        if r.history and r.history[0] > 0 and r.final_capital > 0:
            n = r.rounds_played
            g = (r.final_capital / r.history[0]) ** (1.0 / max(n, 1)) - 1
            rates.append(g)

    if not rates:
        return {}

    arr = np.array(rates)
    return {
        "mean":   float(np.mean(arr)),
        "std":    float(np.std(arr)),
        "median": float(np.median(arr)),
        "p5":     float(np.percentile(arr, 5)),
        "p95":    float(np.percentile(arr, 95)),
    }
