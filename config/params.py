"""
config/params.py
----------------
Single Source of Truth for all simulation parameters.
All values here are derived from real-world quant trading considerations.
"""

PARAMS = {
    # ── Capital ──────────────────────────────────────────────────────────────
    "initial_capital": 10_000,          # Starting bankroll ($)

    # ── Simulation scale ─────────────────────────────────────────────────────
    "rounds": 1_000,                    # Betting rounds per single simulation run
    "simulations": 5_000,              # Monte Carlo paths (≥5000 for stable CLT convergence)

    # ── Edge / probability ────────────────────────────────────────────────────
    "p": 0.55,                          # P(win) per round — positive edge
    # Real markets: edge rarely exceeds 1–3%; 0.55 is already strong
    # Risk of ruin = ((1-p)/p)^(capital/base_bet) when edge > 0

    # ── Bet sizing ────────────────────────────────────────────────────────────
    "base_bet": 10,                     # Martingale seed bet ($)
    "kelly_fraction": 1.0,             # Full Kelly = 1.0; use 0.25–0.5 in practice
    # Fractional Kelly trades geometric growth for variance reduction

    # ── Costs (real-world friction) ───────────────────────────────────────────
    "transaction_cost": 0.001,          # 0.1% round-trip — realistic for equities/crypto

    # ── Risk controls ─────────────────────────────────────────────────────────
    "stop_loss": 0.50,                  # Halt if capital falls below 50% of initial
    # (set None to disable)
    "take_profit": None,               # Optional: lock gains at X× initial (None = disabled)

    # ── Dynamic edge parameters (for scenario_analysis) ───────────────────────
    "edge_noise_std": 0.02,            # σ of Gaussian noise added to p each round
    # Simulates regime uncertainty / estimation error

    # ── Anti-Martingale & Fixed-Fraction extras ───────────────────────────────
    "fixed_fraction": 0.05,            # Bet 5% of current capital (fixed-fraction strategy)
}
