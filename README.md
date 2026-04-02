# 📊 Kelly vs Martingale — Quant Research Simulator

> **Maximizing returns ≠ maximizing survival.**

A research-grade Monte Carlo framework for analyzing **optimal betting and position sizing under uncertainty**. This project demonstrates why fractional Kelly dominates all common betting strategies in risk-adjusted terms.

---

## 🧠 Core Insight

Most traders focus on *edge*. This project proves that **how much you bet matters more than whether you win**.

- ✅ Kelly Criterion maximizes long-term log growth
- ⚠️ Full Kelly creates catastrophic ruin probability (47.5%)
- 🏆 **Half Kelly delivers the best risk-adjusted performance**
- ❌ Martingale creates an illusion of stability — and eventually blows up

---

## 📈 Results

**Simulation Setup:**
- Win probability: `p = 0.55` (5% edge)
- Rounds per simulation: `1,000`
- Total simulations: `5,000`
- Transaction cost: `0.1%`
- Starting capital: `$1,000`

| Strategy       | Median Capital | Ruin Probability | Verdict         |
|----------------|---------------|------------------|-----------------|
| Full Kelly     | $66,725       | 47.5%            | ❌ Too risky    |
| Half Kelly     | $366,951      | 11.9%            | ✅ Best overall |
| Quarter Kelly  | $86,969       | 0.6%             | ⚠️ Too cautious |
| Martingale     | $15,415       | 17.0%            | ❌ Avoid        |

> **Half Kelly wins** — highest median capital with acceptable ruin risk.

---

## ⚙️ Strategies Implemented

| Category         | Strategies                                      |
|------------------|-------------------------------------------------|
| Kelly Variants   | Full Kelly, Half Kelly, Quarter Kelly           |
| Martingale       | Classic Martingale, Anti-Martingale             |
| Baseline         | Fixed Fraction, Fixed Bet                       |

---

## 📐 Mathematical Foundation

**Kelly Criterion** — optimal fraction of capital to bet:

```
f* = (b·p - q) / b
```

Where:
- `p` = probability of winning
- `q = 1 - p` = probability of losing
- `b` = net odds (profit per unit bet)

**Objective:** Maximize expected log-wealth:

```
E[log(W_t)]  →  maximized by f = f*
```

Fractional Kelly (`f = f*/2`) sacrifices some growth for significantly lower volatility and ruin risk — a well-established result in quantitative finance.

---

## 📊 Metrics

### Risk Metrics
- Max Drawdown
- Value at Risk (VaR @ 95%)
- Expected Shortfall (CVaR)
- Ruin Probability (empirical + theoretical)

### Performance Metrics
- Sharpe Ratio
- Sortino Ratio
- Omega Ratio
- Calmar Ratio
- Geometric Growth Rate

---

## 🧪 Experiments

| Experiment               | Description                                      |
|--------------------------|--------------------------------------------------|
| Edge Sensitivity         | Performance sweep across win probabilities       |
| Transaction Cost Impact  | How fees erode edge at different fractions       |
| Kelly Fraction Optimizer | Find optimal `f` for your edge                  |
| Dynamic Edge             | Stochastic edge simulation (non-stationary)     |
| Capital Adequacy         | Minimum capital requirements per strategy       |

---

## 📊 Visualizations

The simulator auto-generates:

```
01_capital_evolution.png        — Path of capital over time
02_terminal_wealth.png          — Distribution of final capital
03_drawdown_profiles.png        — Drawdown depth and recovery
04_edge_vs_performance.png      — Sharpe/ruin vs edge sweep
05_kelly_fraction_curve.png     — Growth vs ruin tradeoff
06_metrics_heatmap.png          — Strategy comparison matrix
07_ruin_probability.png         — Empirical vs theoretical ruin
```

---

## 🚀 Getting Started

### Installation

```bash
git clone https://github.com/Caramelizeed/kelly-martingale-sim
cd kelly-martingale-sim
pip install -r requirements.txt
```

### Running Simulations

```bash
# Full simulation (all strategies, all experiments)
python main.py

# Quick run (fewer simulations, faster output)
python main.py --quick

# Dynamic/stochastic edge mode
python main.py --dynamic
```

---

## 🧱 Project Structure

```
kelly-martingale-sim/
│
├── config/
│   └── params.py               # Global simulation parameters
│
├── core/
│   ├── coin.py                 # Stochastic process engine
│   ├── strategies.py           # Betting strategy implementations
│   └── simulator.py            # Monte Carlo engine
│
├── metrics/
│   ├── risk.py                 # Risk metrics (VaR, drawdown, ruin)
│   └── performance.py          # Performance metrics (Sharpe, Sortino)
│
├── experiments/
│   ├── edge_sweep.py           # Edge sensitivity analysis
│   ├── cost_impact.py          # Transaction cost experiment
│   └── kelly_optimizer.py      # Fraction optimization
│
├── visualization/
│   └── plots.py                # All chart generation
│
├── results/
│   └── figures/                # Output plots saved here
│
├── main.py                     # CLI entry point
├── requirements.txt
└── README.md
```

---

## 🧠 Key Takeaways

1. **Edge alone is useless without proper sizing** — a 55% win rate with full Kelly still risks ruin half the time
2. **Risk of ruin dominates long-run outcomes** — even high-growth strategies fail if they go bust
3. **Kelly is optimal in theory, but only when applied conservatively in practice**
4. **Martingale is a psychological trap** — it delays losses while amplifying tail risk

---

## 🔮 Future Work

- [ ] Multi-asset Kelly (portfolio optimization via covariance)
- [ ] Correlated bets and regime-switching
- [ ] Reinforcement learning-based position sizing
- [ ] Real market data integration (crypto, equities)
- [ ] Interactive dashboard (Streamlit / Plotly Dash)

---

## 📚 References

- Kelly, J. L. (1956). *A New Interpretation of Information Rate*. Bell System Technical Journal.
- Thorp, E. O. (1969). *Optimal Gambling Systems for Favorable Games*.
- MacLean, Thorp & Ziemba (2011). *The Kelly Capital Growth Investment Criterion*.

---

## 📌 About

Built as a **quantitative research project** exploring the intersection of information theory, probability, and risk management in stochastic systems.

> *"The goal is not to maximize expected wealth — it is to survive long enough to compound."*
