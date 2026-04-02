"""
core/coin.py
------------
Stochastic outcome generator.

Models a biased Bernoulli trial with optional time-varying edge (regime shifts).
In real markets this represents any binary bet: a trade that hits TP or SL,
an options expiry, or a sports bet outcome.

Math:
    X ~ Bernoulli(p)          Static edge
    p_t ~ clip(N(μ, σ²), 0, 1) Dynamic edge (market regimes)
"""

import numpy as np


class Coin:
    """Static edge Bernoulli trial."""

    def __init__(self, p: float):
        if not 0 < p < 1:
            raise ValueError(f"p must be in (0, 1), got {p}")
        self.p = p

    def flip(self) -> bool:
        """Return True (win) with probability p."""
        return np.random.rand() < self.p

    def flip_batch(self, n: int) -> np.ndarray:
        """Vectorised: return n outcomes at once (faster for large simulations)."""
        return np.random.rand(n) < self.p


class DynamicEdgeCoin(Coin):
    """
    Edge drifts each round: p_t = clip(N(p_base, σ²), ε, 1-ε).

    Represents estimation error, changing market microstructure,
    or alpha decay — critical for realistic strategy stress-testing.
    """

    def __init__(self, p_base: float, noise_std: float = 0.02):
        super().__init__(p_base)
        self.p_base = p_base
        self.noise_std = noise_std
        self._eps = 1e-4  # Keep p strictly in (0,1)

    def flip(self) -> bool:
        p_t = float(np.clip(
            np.random.normal(self.p_base, self.noise_std),
            self._eps, 1 - self._eps
        ))
        return np.random.rand() < p_t
