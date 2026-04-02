"""
visualization/plots.py
-----------------------
Publication-quality plots for the Kelly vs Martingale project.

Each function accepts pre-computed data and returns a matplotlib Figure.
All figures are saved to results/figures/ automatically.

Design principles:
    - Dark quant-terminal aesthetic (dark background, neon accents)
    - Every axis is labelled; every plot has a meaningful title
    - Confidence bands (5th–95th percentile) shown where applicable
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from typing import Dict, List

from metrics import risk as R
from metrics import performance as P

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    "Full Kelly":         "#00FFB2",
    "Half Kelly":         "#00CCFF",
    "Quarter Kelly":      "#0088FF",
    "Martingale":         "#FF4444",
    "Anti-Martingale":    "#FF8800",
    "Fixed Fraction 5%":  "#FFD700",
    "Fixed Bet":          "#AAAAAA",
    "Kelly":              "#00FFB2",
}
DEFAULT_COLORS = list(PALETTE.values())

STYLE = {
    "figure.facecolor":  "#0D1117",
    "axes.facecolor":    "#161B22",
    "axes.edgecolor":    "#30363D",
    "axes.labelcolor":   "#C9D1D9",
    "xtick.color":       "#8B949E",
    "ytick.color":       "#8B949E",
    "text.color":        "#C9D1D9",
    "grid.color":        "#21262D",
    "grid.linestyle":    "--",
    "grid.alpha":        0.6,
    "legend.facecolor":  "#161B22",
    "legend.edgecolor":  "#30363D",
    "font.family":       "monospace",
}

def _save(fig: plt.Figure, filename: str) -> str:
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=STYLE["figure.facecolor"])
    print(f"  Saved → {path}")
    return path


def _apply_style():
    for k, v in STYLE.items():
        plt.rcParams[k] = v


# ─────────────────────────────────────────────────────────────────────────────
# 1. CAPITAL EVOLUTION — fan chart (all Monte Carlo paths)
# ─────────────────────────────────────────────────────────────────────────────

def plot_capital_evolution(
    all_results: Dict[str, list],
    max_paths: int = 200,
    filename: str = "01_capital_evolution.png",
) -> str:
    """
    Overlay Monte Carlo paths for each strategy.
    Shows median ± [5th, 95th] percentile bands.
    """
    _apply_style()
    strategies = list(all_results.keys())
    n_strategies = len(strategies)
    fig, axes = plt.subplots(
        1, n_strategies,
        figsize=(5 * n_strategies, 6),
        sharey=False
    )
    if n_strategies == 1:
        axes = [axes]

    fig.suptitle("Capital Evolution — Monte Carlo Paths", fontsize=14,
                 color="#C9D1D9", y=1.01)

    for ax, name in zip(axes, strategies):
        results = all_results[name]
        color = PALETTE.get(name, "#FFFFFF")

        # Align all paths to same length
        min_len = min(len(r.history) for r in results)
        matrix = np.array([r.history[:min_len] for r in results])

        # Fan chart
        p5   = np.percentile(matrix, 5,  axis=0)
        p50  = np.percentile(matrix, 50, axis=0)
        p95  = np.percentile(matrix, 95, axis=0)
        xs   = np.arange(min_len)

        # Plot sample paths (semi-transparent)
        n_plot = min(max_paths, len(results))
        for i in np.random.choice(len(results), n_plot, replace=False):
            ax.plot(results[i].history[:min_len], color=color, alpha=0.04, lw=0.5)

        ax.fill_between(xs, p5, p95, color=color, alpha=0.20, label="5th–95th %ile")
        ax.plot(xs, p50, color=color, lw=2, label="Median")

        # Initial capital reference line
        init = matrix[0, 0]
        ax.axhline(init, color="#FFFFFF", lw=0.8, ls=":", alpha=0.5, label="Initial")

        ax.set_title(name, color=color, fontsize=11)
        ax.set_xlabel("Round")
        ax.set_ylabel("Capital ($)" if ax == axes[0] else "")
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax.legend(fontsize=7)
        ax.grid(True)

    plt.tight_layout()
    return _save(fig, filename)


# ─────────────────────────────────────────────────────────────────────────────
# 2. TERMINAL CAPITAL DISTRIBUTION (histogram)
# ─────────────────────────────────────────────────────────────────────────────

def plot_terminal_distributions(
    all_results: Dict[str, list],
    filename: str = "02_terminal_distributions.png",
) -> str:
    """
    KDE/histogram of final capital for each strategy.
    Mean and median annotated. Reveals skewness differences.
    """
    _apply_style()
    strategies = list(all_results.keys())
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title("Terminal Capital Distribution — Monte Carlo", fontsize=13)

    for name in strategies:
        results = all_results[name]
        finals  = np.array([r.final_capital for r in results])
        color   = PALETTE.get(name, "#FFFFFF")

        # Clip extreme outliers for visual clarity (Martingale can blow up)
        cap = np.percentile(finals, 99)
        finals_clipped = np.clip(finals, 0, cap)

        ax.hist(finals_clipped, bins=80, alpha=0.4, color=color, label=name,
                density=True, histtype="stepfilled")
        ax.axvline(np.median(finals), color=color, lw=1.5, ls="--", alpha=0.9)

    ax.set_xlabel("Final Capital ($)")
    ax.set_ylabel("Density")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend(fontsize=9)
    ax.grid(True)
    plt.tight_layout()
    return _save(fig, filename)


# ─────────────────────────────────────────────────────────────────────────────
# 3. DRAWDOWN PROFILE
# ─────────────────────────────────────────────────────────────────────────────

def plot_drawdown_profiles(
    all_results: Dict[str, list],
    filename: str = "03_drawdown_profiles.png",
) -> str:
    """
    Median drawdown time-series for each strategy.
    Kelly drawdowns are structurally smaller than Martingale.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_title("Median Drawdown Profile Over Time", fontsize=13)

    for name, results in all_results.items():
        color  = PALETTE.get(name, "#FFFFFF")
        min_len = min(len(r.history) for r in results)
        dds = np.array([R.drawdown_series(r.history[:min_len]) for r in results])
        median_dd = np.median(dds, axis=0)
        ax.plot(median_dd, color=color, lw=1.8, label=name)

    ax.set_xlabel("Round")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
    ax.set_ylim(0, None)
    ax.invert_yaxis()
    ax.legend(fontsize=9)
    ax.grid(True)
    plt.tight_layout()
    return _save(fig, filename)


# ─────────────────────────────────────────────────────────────────────────────
# 4. RUIN PROBABILITY vs EDGE (scenario)
# ─────────────────────────────────────────────────────────────────────────────

def plot_edge_sweep(edge_records: List[dict], filename: str = "04_edge_sweep.png") -> str:
    """Edge sweep: ruin rate and median capital vs p."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Strategy Performance vs Win Probability (p)", fontsize=13)

    strategies = list({r["strategy"] for r in edge_records})
    for strat in strategies:
        rows = [r for r in edge_records if r["strategy"] == strat]
        ps   = [r["p"] for r in rows]
        color = PALETTE.get(strat, "#FFFFFF")

        ax1.plot(ps, [r["ruin_rate"] for r in rows],  "o-", color=color, label=strat, lw=2)
        ax2.plot(ps, [r["median_cap"] for r in rows], "o-", color=color, label=strat, lw=2)

    ax1.set_title("Ruin Rate");   ax1.set_xlabel("p"); ax1.set_ylabel("P(ruin)")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1)); ax1.legend(); ax1.grid(True)

    ax2.set_title("Median Terminal Capital"); ax2.set_xlabel("p"); ax2.set_ylabel("Capital ($)")
    ax2.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax2.legend(); ax2.grid(True)

    plt.tight_layout()
    return _save(fig, filename)


# ─────────────────────────────────────────────────────────────────────────────
# 5. KELLY FRACTION OPTIMISATION CURVE
# ─────────────────────────────────────────────────────────────────────────────

def plot_kelly_fraction_curve(
    kelly_records: List[dict],
    filename: str = "05_kelly_fraction_curve.png",
) -> str:
    """
    Shows the Kelly fraction trade-off:
        - Growth rate maximised at f* (full Kelly)
        - Variance minimised near 0
        - Half-Kelly marked
    """
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Kelly Fraction Optimisation", fontsize=13)

    fracs  = [r["fraction"] for r in kelly_records]
    growth = [r["geo_growth_med"] * 100 for r in kelly_records]  # to %
    ruin   = [r["ruin_rate"] for r in kelly_records]

    ax1.plot(fracs, growth, "o-", color="#00FFB2", lw=2)
    ax1.axvline(0.5, color="#FFD700", ls="--", lw=1.2, label="Half Kelly (α=0.5)")
    ax1.axvline(1.0, color="#FF4444", ls="--", lw=1.2, label="Full Kelly (α=1.0)")
    ax1.set_title("Geometric Growth Rate vs Kelly Fraction")
    ax1.set_xlabel("Kelly Fraction α"); ax1.set_ylabel("Median Geo. Growth (%/round)")
    ax1.legend(); ax1.grid(True)

    ax2.plot(fracs, ruin, "o-", color="#FF4444", lw=2)
    ax2.axvline(0.5, color="#FFD700", ls="--", lw=1.2, label="Half Kelly")
    ax2.set_title("Ruin Rate vs Kelly Fraction")
    ax2.set_xlabel("Kelly Fraction α"); ax2.set_ylabel("P(ruin)")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
    ax2.legend(); ax2.grid(True)

    plt.tight_layout()
    return _save(fig, filename)


# ─────────────────────────────────────────────────────────────────────────────
# 6. RISK METRICS HEATMAP
# ─────────────────────────────────────────────────────────────────────────────

def plot_metrics_heatmap(
    all_metrics: List[dict],
    filename: str = "06_metrics_heatmap.png",
) -> str:
    """
    Colour-coded comparison table of key metrics across strategies.
    """
    _apply_style()

    numeric_keys = [
        "Mean Capital ($)", "Median Capital ($)",
        "Max Drawdown", "Sharpe", "Sortino", "Calmar",
        "VaR 95% ($)", "ES 95% ($)",
    ]
    strategies = [m["Strategy"] for m in all_metrics]

    data = []
    for m in all_metrics:
        row = []
        for k in numeric_keys:
            val = m[k]
            if isinstance(val, str):
                val = float(val.strip("%$").replace(",", "")) / (
                    100 if "%" in str(m[k]) else 1
                )
            row.append(float(val))
        data.append(row)

    data_arr = np.array(data, dtype=float)

    # Normalise each column to [0, 1] for colouring
    col_min = data_arr.min(axis=0)
    col_max = data_arr.max(axis=0)
    normed  = (data_arr - col_min) / np.where(col_max - col_min == 0, 1, col_max - col_min)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_title("Strategy Metrics Heatmap", fontsize=13, pad=15)

    im = ax.imshow(normed.T, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)

    ax.set_xticks(range(len(strategies))); ax.set_xticklabels(strategies, rotation=25, ha="right")
    ax.set_yticks(range(len(numeric_keys))); ax.set_yticklabels(numeric_keys)

    for r in range(len(strategies)):
        for c in range(len(numeric_keys)):
            raw = data_arr[r, c]
            txt = f"{raw:,.1f}" if abs(raw) > 10 else f"{raw:.3f}"
            ax.text(r, c, txt, ha="center", va="center", fontsize=8,
                    color="#000000" if 0.3 < normed[r, c] < 0.8 else "#FFFFFF")

    plt.colorbar(im, ax=ax, fraction=0.015, pad=0.02, label="Normalised score")
    plt.tight_layout()
    return _save(fig, filename)


# ─────────────────────────────────────────────────────────────────────────────
# 7. THEORETICAL vs EMPIRICAL RUIN
# ─────────────────────────────────────────────────────────────────────────────

def plot_ruin_validation(
    capital_records: List[dict],
    filename: str = "07_ruin_validation.png",
) -> str:
    """
    Gambler's Ruin theory vs Monte Carlo empirical ruin.
    Validates the simulator against closed-form math.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title("Gambler's Ruin: Theory vs Simulation", fontsize=13)

    strategies = list({r["strategy"] for r in capital_records})
    markers = {"Kelly": "o", "Martingale": "s"}

    for strat in strategies:
        rows  = [r for r in capital_records if r["strategy"] == strat]
        caps  = [r["capital"] for r in rows]
        emp   = [r["ruin_empirical"]   for r in rows]
        theo  = [r["ruin_theoretical"] for r in rows]
        color = PALETTE.get(strat, "#FFFFFF")
        mk    = markers.get(strat, "o")

        ax.plot(caps, emp,  mk + "-", color=color, lw=2, label=f"{strat} (simulated)")
        ax.plot(caps, theo, mk + "--", color=color, lw=1.2, alpha=0.6,
                label=f"{strat} (theory)")

    ax.set_xscale("log")
    ax.set_xlabel("Initial Capital ($, log scale)")
    ax.set_ylabel("P(ruin)")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
    ax.legend(fontsize=9)
    ax.grid(True, which="both")
    plt.tight_layout()
    return _save(fig, filename)


# ─────────────────────────────────────────────────────────────────────────────
# MASTER: GENERATE ALL PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def generate_all(all_results, all_metrics, scenario_data) -> List[str]:
    """Generate every plot. Returns list of saved file paths."""
    print("\nGenerating plots...")
    paths = []

    paths.append(plot_capital_evolution(all_results))
    paths.append(plot_terminal_distributions(all_results))
    paths.append(plot_drawdown_profiles(all_results))

    if "edge_sweep" in scenario_data:
        paths.append(plot_edge_sweep(scenario_data["edge_sweep"]))

    if "kelly_fraction" in scenario_data:
        paths.append(plot_kelly_fraction_curve(scenario_data["kelly_fraction"]))

    if all_metrics:
        paths.append(plot_metrics_heatmap(all_metrics))

    if "capital_adequacy" in scenario_data:
        paths.append(plot_ruin_validation(scenario_data["capital_adequacy"]))

    print(f"All {len(paths)} figures saved to {FIGURES_DIR}/\n")
    return paths
