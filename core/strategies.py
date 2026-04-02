"""
core/strategies.py
------------------
Betting / position-sizing strategies.

Each class inherits Strategy and implements:
    bet(capital) → float      How much to wager this round
    update(win)               Update internal state after outcome

──────────────────────────────────────────────────────────────────────────────
MATHEMATICAL FOUNDATIONS
──────────────────────────────────────────────────────────────────────────────

Kelly Criterion  (Kelly, 1956 — Bell System Technical Journal)
────────────────
For a binary bet with P(win)=p, P(lose)=q=1-p, paying b:1 on wins:

    f* = (b·p - q) / b        General form
       = 2p - 1               When b = 1 (even-money, symmetric bet)

Properties:
    • Maximises E[log(W_n)] — log-utility / geometric growth rate
    • No other strategy produces higher long-run median wealth
    • f > f* → overbetting → certain ruin asymptotically
    • Fractional Kelly f = α·f* reduces variance at cost of lower growth:
        E[log growth] = α·f* - ½·(α·f*)²/p·q   (approx, small f)

Martingale
──────────
Double after every loss. On first win recover all losses + base_bet profit.
    Expected profit per sequence = base_bet  (always)
    BUT: Required capital after k losses = base_bet · (2^k - 1)
    Ruin probability over N rounds is non-trivial even with p > 0.5

Anti-Martingale (Reverse Martingale / Paroli)
─────────────────────────────────────────────
Double after every win, reset on loss.
    Captures winning streaks; limits drawdowns vs classic Martingale.

Fixed Fraction (Constant Proportion)
─────────────────────────────────────
Bet fixed % of current capital each round.
    W_n = W_0 · (1+f)^W · (1-f)^L    where W+L=n, W wins, L losses
    Long-run log growth g = p·ln(1+f) + q·ln(1-f)
    Maximised at f = f* (Kelly).

Partial Kelly
─────────────
f_partial = α · f*,  α ∈ (0, 1]
    Reduces variance by α²,  reduces growth rate by α (approx linear).
    Industry standard: α = 0.25–0.50
"""

import numpy as np


class Strategy:
    """Abstract base class. All strategies must implement bet() and update()."""

    def bet(self, capital: float) -> float:
        raise NotImplementedError

    def update(self, win: bool) -> None:
        """Called after each round outcome."""
        pass

    def reset(self) -> None:
        """Reset internal state between Monte Carlo runs."""
        pass

    def __repr__(self) -> str:
        return self.__class__.__name__


# ─────────────────────────────────────────────────────────────────────────────
# KELLY STRATEGIES
# ─────────────────────────────────────────────────────────────────────────────

class KellyStrategy(Strategy):
    """
    Full or Fractional Kelly Criterion.

    Parameters
    ----------
    p        : float  Win probability (must be > 0.5 for positive edge)
    b        : float  Payout ratio (default 1.0 = even money)
    fraction : float  Kelly fraction α ∈ (0, 1]; 1.0 = full Kelly
    """

    def __init__(self, p: float, b: float = 1.0, fraction: float = 1.0):
        self.p = p
        self.q = 1 - p
        self.b = b
        self.fraction = fraction
        # Kelly formula: f* = (b·p - q) / b
        self.f_star = max(0.0, (self.b * self.p - self.q) / self.b)
        self.f = self.f_star * fraction

    def bet(self, capital: float) -> float:
        return capital * self.f

    @property
    def name(self) -> str:
        label = "Full Kelly" if self.fraction == 1.0 else f"Kelly×{self.fraction}"
        return f"{label} (f={self.f:.4f})"

    def __repr__(self) -> str:
        return self.name


class HalfKellyStrategy(KellyStrategy):
    """Convenience wrapper: Half Kelly (α = 0.5). Most practitioners use this."""
    def __init__(self, p: float, b: float = 1.0):
        super().__init__(p, b, fraction=0.5)


class QuarterKellyStrategy(KellyStrategy):
    """Convenience wrapper: Quarter Kelly (α = 0.25)."""
    def __init__(self, p: float, b: float = 1.0):
        super().__init__(p, b, fraction=0.25)


# ─────────────────────────────────────────────────────────────────────────────
# MARTINGALE STRATEGIES
# ─────────────────────────────────────────────────────────────────────────────

class MartingaleStrategy(Strategy):
    """
    Classic Martingale: double bet on loss, reset on win.

    Theoretical max loss after k consecutive losses = base_bet · (2^k - 1)
    Probability of k consecutive losses = q^k  → exponentially small
    BUT: over 1000 rounds, long losing streaks are near-certain.
    """

    def __init__(self, base_bet: float):
        self.base_bet = base_bet
        self.current_bet = base_bet

    def bet(self, capital: float) -> float:
        # Never bet more than we have (cannot go on margin here)
        return min(self.current_bet, capital)

    def update(self, win: bool) -> None:
        if win:
            self.current_bet = self.base_bet
        else:
            self.current_bet *= 2  # Double on loss

    def reset(self) -> None:
        self.current_bet = self.base_bet

    def __repr__(self) -> str:
        return "Martingale"


class AntiMartingaleStrategy(Strategy):
    """
    Anti-Martingale (Paroli): double bet on win, reset on loss.

    Trend-following in nature: profits from winning streaks,
    naturally limits losses to the initial base_bet after each loss.
    Max consecutive wins before auto-reset guards against over-exposure.
    """

    def __init__(self, base_bet: float, max_streak: int = 4):
        self.base_bet = base_bet
        self.current_bet = base_bet
        self.max_streak = max_streak
        self._streak = 0

    def bet(self, capital: float) -> float:
        return min(self.current_bet, capital)

    def update(self, win: bool) -> None:
        if win:
            self._streak += 1
            if self._streak >= self.max_streak:
                # Lock in profits: reset after max_streak consecutive wins
                self.current_bet = self.base_bet
                self._streak = 0
            else:
                self.current_bet *= 2
        else:
            self.current_bet = self.base_bet
            self._streak = 0

    def reset(self) -> None:
        self.current_bet = self.base_bet
        self._streak = 0

    def __repr__(self) -> str:
        return f"Anti-Martingale (max_streak={self.max_streak})"


# ─────────────────────────────────────────────────────────────────────────────
# FIXED STRATEGIES
# ─────────────────────────────────────────────────────────────────────────────

class FixedFractionStrategy(Strategy):
    """
    Bet a constant fraction of current capital each round.

    Long-run wealth: W_n = W_0 · (1+f)^W · (1-f)^L
    Log growth rate: g(f) = p·ln(1+f) + q·ln(1-f)
    Maximised at f = Kelly fraction.

    This is the most common professional approach:
    it automatically scales down after losses (unlike Martingale)
    and scales up after wins.
    """

    def __init__(self, fraction: float):
        if not 0 < fraction < 1:
            raise ValueError("fraction must be in (0, 1)")
        self.fraction = fraction

    def bet(self, capital: float) -> float:
        return capital * self.fraction

    def __repr__(self) -> str:
        return f"Fixed Fraction ({self.fraction:.1%})"


class FixedBetStrategy(Strategy):
    """
    Flat betting: always wager the same dollar amount.

    Baseline / naive strategy. Expected value per round = (2p-1)·bet
    Variance per round = 4p(1-p)·bet²
    Good benchmark; never ruins from bad sizing, but also never compounds.
    """

    def __init__(self, bet_size: float):
        self.bet_size = bet_size

    def bet(self, capital: float) -> float:
        return min(self.bet_size, capital)

    def __repr__(self) -> str:
        return f"Fixed Bet (${self.bet_size})"
