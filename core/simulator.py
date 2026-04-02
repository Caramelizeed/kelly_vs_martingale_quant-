"""
core/simulator.py
-----------------
Monte Carlo simulation engine.

Runs a single path (capital evolution over N rounds) given:
    - A stochastic outcome model (Coin)
    - A position-sizing strategy (Strategy)
    - Global parameters (PARAMS dict)

Handles all real-world frictions: transaction costs, stop-loss,
take-profit, and minimum bet constraints.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from core.coin import Coin
from core.strategies import Strategy


@dataclass
class SimulationResult:
    """Structured result for a single simulation path."""
    final_capital: float
    history: list          # Capital at end of each round
    ruined: bool           # True if capital hit 0 or stop-loss
    rounds_played: int
    peak_capital: float
    trough_capital: float

    @property
    def total_return(self) -> float:
        if not self.history:
            return -1.0
        return (self.final_capital - self.history[0]) / self.history[0]

    @property
    def survived(self) -> bool:
        return not self.ruined


class Simulator:
    """
    Runs one Monte Carlo path.

    Parameters
    ----------
    coin     : Coin       Outcome generator (Bernoulli or dynamic-edge)
    strategy : Strategy   Position-sizing rule
    params   : dict       Global config (see config/params.py)
    """

    def __init__(self, coin: Coin, strategy: Strategy, params: dict):
        self.coin = coin
        self.strategy = strategy
        self.params = params

        # Derived stop thresholds
        sl = params.get("stop_loss")
        tp = params.get("take_profit")
        init = params["initial_capital"]

        self._stop_floor  = init * (1 - sl) if sl is not None else 0.0
        self._take_ceil   = init * tp        if tp is not None else float("inf")
        self._tc_rate     = params.get("transaction_cost", 0.0)

    def run(self) -> SimulationResult:
        """Execute one full simulation path. Returns SimulationResult."""
        capital  = float(self.params["initial_capital"])
        n_rounds = self.params["rounds"]
        history  = [capital]
        self.strategy.reset()

        peak   = capital
        trough = capital

        for _ in range(n_rounds):
            bet = self.strategy.bet(capital)

            # ── Guard rails ──────────────────────────────────────────────
            if bet <= 0:
                # No positive edge or zero capital remaining
                break
            if bet > capital:
                bet = capital  # Cannot bet more than we have (no leverage)

            # ── Outcome ───────────────────────────────────────────────────
            win = self.coin.flip()
            cost = bet * self._tc_rate  # Transaction cost (slippage / commission)

            if win:
                capital += bet - cost   # Net gain = bet - transaction friction
            else:
                capital -= (bet + cost) # Net loss = bet + transaction friction

            capital = max(capital, 0.0)

            # ── State update ──────────────────────────────────────────────
            self.strategy.update(win)
            history.append(capital)

            peak   = max(peak, capital)
            trough = min(trough, capital)

            # ── Early exit conditions ─────────────────────────────────────
            if capital <= self._stop_floor:
                return SimulationResult(
                    final_capital=capital,
                    history=history,
                    ruined=True,
                    rounds_played=len(history) - 1,
                    peak_capital=peak,
                    trough_capital=trough,
                )

            if capital >= self._take_ceil:
                break  # Take profit — exit gracefully

        ruined = capital <= self._stop_floor
        return SimulationResult(
            final_capital=capital,
            history=history,
            ruined=ruined,
            rounds_played=len(history) - 1,
            peak_capital=peak,
            trough_capital=trough,
        )
