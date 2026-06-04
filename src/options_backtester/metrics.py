from __future__ import annotations

import numpy as np
import pandas as pd

from options_backtester.models import BacktestResult


def calculate_metrics(result: BacktestResult) -> dict[str, float | int | str]:
    trades = result.trades
    equity = result.equity_curve
    if trades.empty:
        return {
            "strategy": result.strategy,
            "trades": 0,
            "total_pnl": 0.0,
            "total_return": 0.0,
            "win_rate": 0.0,
            "average_pl": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "profit_factor": 0.0,
            "risk_reward_ratio": 0.0,
            "max_loss": 0.0,
        }

    pnl = trades["pnl"].astype(float)
    total_pnl = float(pnl.sum())
    total_return = total_pnl / result.initial_capital
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_profit = float(wins.sum())
    gross_loss = float(losses.sum())
    average_win = float(wins.mean()) if len(wins) else 0.0
    average_loss = abs(float(losses.mean())) if len(losses) else 0.0

    return {
        "strategy": result.strategy,
        "trades": int(len(trades)),
        "total_pnl": round(total_pnl, 2),
        "total_return": round(total_return, 6),
        "win_rate": round(float((pnl > 0).mean()), 4),
        "average_pl": round(float(pnl.mean()), 2),
        "max_drawdown": round(max_drawdown(equity), 6),
        "sharpe_ratio": round(sharpe_ratio(equity), 4),
        "profit_factor": round(gross_profit / abs(gross_loss), 4) if gross_loss < 0 else np.inf,
        "risk_reward_ratio": round(average_win / average_loss, 4) if average_loss > 0 else np.inf,
        "max_loss": round(float(pnl.min()), 2),
    }


def max_drawdown(equity_curve: pd.DataFrame) -> float:
    if equity_curve.empty:
        return 0.0
    equity = equity_curve.sort_values("date")["equity"].astype(float)
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def sharpe_ratio(equity_curve: pd.DataFrame, periods_per_year: int = 252) -> float:
    if equity_curve.empty or len(equity_curve) < 3:
        return 0.0
    equity = equity_curve.sort_values("date").drop_duplicates("date", keep="last")
    returns = equity["equity"].astype(float).pct_change().dropna()
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) < 2 or returns.std(ddof=1) == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / returns.std(ddof=1))


def metrics_table(results: dict[str, BacktestResult], scenario: str) -> pd.DataFrame:
    rows = []
    for result in results.values():
        row = calculate_metrics(result)
        row["scenario"] = scenario
        rows.append(row)
    columns = ["scenario"] + [column for column in rows[0].keys() if column != "scenario"] if rows else []
    return pd.DataFrame(rows)[columns] if rows else pd.DataFrame()


def expiry_pnl_table(results: dict[str, BacktestResult], scenario: str) -> pd.DataFrame:
    frames = []
    for strategy, result in results.items():
        if result.trades.empty:
            continue
        grouped = (
            result.trades.groupby(["expiry", "exit_reason"], as_index=False)
            .agg(trades=("pnl", "size"), total_pnl=("pnl", "sum"), average_pnl=("pnl", "mean"))
            .assign(strategy=strategy, scenario=scenario)
        )
        frames.append(grouped)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def iv_regime_table(results: dict[str, BacktestResult], scenario: str) -> pd.DataFrame:
    frames = []
    for strategy, result in results.items():
        if result.trades.empty:
            continue
        grouped = (
            result.trades.groupby("entry_iv_regime", as_index=False)
            .agg(
                trades=("pnl", "size"),
                total_pnl=("pnl", "sum"),
                average_pnl=("pnl", "mean"),
                win_rate=("pnl", lambda values: float((values > 0).mean())),
                average_entry_iv=("entry_iv", "mean"),
            )
            .assign(strategy=strategy, scenario=scenario)
        )
        frames.append(grouped)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
