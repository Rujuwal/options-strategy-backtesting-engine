# Resume Project Section

## Strategy Backtesting Engine | Python, Pandas, NumPy, Matplotlib

- Built a modular Python options backtesting engine to evaluate short straddle, short strangle, iron condor, bull call spread, bear put spread, and covered call strategies.
- Simulated trade lifecycle using target-DTE entries, expiry exits, stop-loss rules, brokerage costs, slippage assumptions, and contract-level P&L calculations.
- Implemented performance analytics including total return, win rate, average P&L, max drawdown, Sharpe ratio, profit factor, risk-reward ratio, max loss, and expiry-wise P&L.
- Compared strategy performance across high-IV and normal-IV regimes to identify stronger risk-adjusted strategies under different volatility conditions.
- Generated automated CSV reports and visual strategy comparisons covering stop-loss impact, transaction-cost drag, expiry-day behavior, drawdowns, and Sharpe ratio.

## Short Version

- Developed a Python options strategy backtesting engine for 6 strategies, with IV-regime analysis, expiry-wise P&L, stop-loss testing, brokerage/slippage modeling, and risk metrics including Sharpe ratio, max drawdown, profit factor, and win rate.

## Interview Talking Points

- The engine supports both generated sample option-chain data and real CSV option-chain input.
- The project separates strategy construction, execution logic, metrics, reporting, and CLI usage into clean modules.
- The latest sample run ranked `covered_call` highest by Sharpe ratio and `short_strangle` strongest in high-IV total P&L.
- Reports are generated in `outputs/`, including `metrics.csv`, `trades.csv`, `expiry_pnl.csv`, `iv_regime.csv`, `stop_loss_impact.csv`, `cost_impact.csv`, and `strategy_comparison.png`.
