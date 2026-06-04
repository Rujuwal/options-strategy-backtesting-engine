# Strategy Backtesting Engine

Python options backtesting engine for a quant analyst portfolio project. It compares option strategies under high-IV and normal-IV regimes, measures drawdown and risk-adjusted returns, and generates clean research outputs you can discuss in interviews.

## Strategies

- Short straddle
- Short strangle
- Iron condor
- Bull call spread
- Bear put spread
- Covered call

## Metrics Included

- Total return
- Win rate
- Average profit/loss
- Max drawdown
- Sharpe ratio
- Profit factor
- Risk-reward ratio
- Max loss
- Expiry-wise P&L
- Impact of stop loss
- Impact of brokerage and slippage
- High-IV versus normal-IV performance

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m options_backtester.cli --save-sample-data
```

If you do not want to create a virtual environment, run this from the project root after installing the project:

```bash
pip install -e .
python -m options_backtester.cli
```

The default run creates synthetic option-chain data and writes research outputs to `outputs/`.

## Generated Files

- `outputs/metrics.csv`: strategy-level performance metrics.
- `outputs/trades.csv`: trade-by-trade P&L, legs, IV regime, and exit reason.
- `outputs/expiry_pnl.csv`: expiry-wise P&L.
- `outputs/iv_regime.csv`: high-IV versus normal-IV results.
- `outputs/stop_loss_impact.csv`: no-stop versus stop-loss comparison.
- `outputs/cost_impact.csv`: impact of brokerage and slippage.
- `outputs/strategy_comparison.png`: visual comparison of return, win rate, drawdown, and Sharpe.
- `outputs/research_summary.md`: interview-friendly summary of the findings.

## Using Your Own Option Chain

Pass a CSV with these columns:

```text
date, expiry, spot, strike, option_type, bid, ask, mid, iv, dte, iv_regime
```

Then run:

```bash
python -m options_backtester.cli --input path\to\option_chain.csv --output outputs
```

`option_type` must be `call` or `put`. `iv_regime` should be `high` or `normal`.

## Example CLI Options

```bash
python -m options_backtester.cli ^
  --start 2022-01-03 ^
  --end 2024-12-31 ^
  --contracts 2 ^
  --target-dte 30 ^
  --stop-loss-pct 1.0 ^
  --brokerage 1.25 ^
  --slippage-bps 5
```

## Research Questions Answered

The generated reports help answer:

- Which strategy works better in high-IV environments?
- Which strategy has lower drawdown?
- How does stop loss affect performance?
- What happens on expiry day?
- Which strategy gives better risk-adjusted return?

## Project Structure

```text
src/options_backtester/
  cli.py          Command-line entry point
  data.py         Option-chain loader and synthetic data generator
  engine.py       Backtesting engine and execution assumptions
  metrics.py      Performance metric calculations
  models.py       Shared dataclasses
  report.py       Research suite, CSV exports, chart generation
  strategies.py   Strategy leg construction
tests/
  test_engine.py
  test_metrics.py
  test_strategies.py
```

## Resume Bullets

- Built a Python options strategy backtesting engine for short straddles, short strangles, iron condors, bull call spreads, bear put spreads, and covered calls.
- Implemented trade simulation with expiry-based exits, stop-loss rules, brokerage, slippage, and high-IV versus normal-IV regime tagging.
- Calculated total return, win rate, average P&L, max drawdown, Sharpe ratio, profit factor, risk-reward ratio, max loss, and expiry-wise P&L.
- Generated research reports comparing drawdown, stop-loss impact, transaction-cost drag, expiry-day behavior, and risk-adjusted performance across strategies.
