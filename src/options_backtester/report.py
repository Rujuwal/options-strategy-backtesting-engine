from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from options_backtester.engine import BacktestConfig, BacktestEngine
from options_backtester.metrics import expiry_pnl_table, iv_regime_table, metrics_table
from options_backtester.strategies import available_strategies


def run_research_suite(
    option_chain: pd.DataFrame,
    base_config: BacktestConfig,
    output_dir: str | Path = "outputs",
    strategy_names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    strategies = strategy_names or list(available_strategies())

    scenarios = {
        "no_stop_with_costs": replace(base_config, stop_loss_pct=None),
        "stop_loss_with_costs": replace(base_config, stop_loss_pct=base_config.stop_loss_pct or 1.0),
        "no_stop_no_costs": replace(base_config, stop_loss_pct=None, brokerage_per_contract=0.0, slippage_bps=0.0),
    }

    all_metrics = []
    all_trades = []
    all_expiry = []
    all_iv = []
    scenario_results = {}

    for scenario, config in scenarios.items():
        engine = BacktestEngine(option_chain, config)
        results = engine.run_many(strategies)
        scenario_results[scenario] = results

        metric_frame = metrics_table(results, scenario)
        all_metrics.append(metric_frame)
        all_expiry.append(expiry_pnl_table(results, scenario))
        all_iv.append(iv_regime_table(results, scenario))

        for strategy, result in results.items():
            if result.trades.empty:
                continue
            trades = result.trades.copy()
            trades.insert(0, "scenario", scenario)
            trades.insert(1, "strategy_name", strategy)
            all_trades.append(trades)

    frames = {
        "metrics": pd.concat(all_metrics, ignore_index=True),
        "trades": pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame(),
        "expiry_pnl": pd.concat(all_expiry, ignore_index=True) if all_expiry else pd.DataFrame(),
        "iv_regime": pd.concat(all_iv, ignore_index=True) if all_iv else pd.DataFrame(),
    }

    frames["stop_loss_impact"] = _impact_table(
        frames["metrics"],
        baseline="no_stop_with_costs",
        comparison="stop_loss_with_costs",
        label="stop_loss_impact",
    )
    frames["cost_impact"] = _impact_table(
        frames["metrics"],
        baseline="no_stop_no_costs",
        comparison="no_stop_with_costs",
        label="brokerage_slippage_impact",
    )

    for name, frame in frames.items():
        frame.to_csv(output_path / f"{name}.csv", index=False)

    _plot_strategy_comparison(frames["metrics"], output_path / "strategy_comparison.png")
    _write_research_summary(frames, output_path / "research_summary.md")
    return frames


def _impact_table(metrics: pd.DataFrame, baseline: str, comparison: str, label: str) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    base = metrics[metrics["scenario"] == baseline].set_index("strategy")
    comp = metrics[metrics["scenario"] == comparison].set_index("strategy")
    common = base.index.intersection(comp.index)
    rows = []
    for strategy in common:
        rows.append(
            {
                "analysis": label,
                "strategy": strategy,
                "baseline": baseline,
                "comparison": comparison,
                "delta_total_pnl": round(float(comp.loc[strategy, "total_pnl"] - base.loc[strategy, "total_pnl"]), 2),
                "delta_total_return": round(float(comp.loc[strategy, "total_return"] - base.loc[strategy, "total_return"]), 6),
                "delta_max_drawdown": round(float(comp.loc[strategy, "max_drawdown"] - base.loc[strategy, "max_drawdown"]), 6),
                "delta_sharpe": round(float(comp.loc[strategy, "sharpe_ratio"] - base.loc[strategy, "sharpe_ratio"]), 4),
                "delta_win_rate": round(float(comp.loc[strategy, "win_rate"] - base.loc[strategy, "win_rate"]), 4),
            }
        )
    return pd.DataFrame(rows)


def _plot_strategy_comparison(metrics: pd.DataFrame, output_file: Path) -> None:
    base = metrics[metrics["scenario"] == "no_stop_with_costs"].copy()
    if base.empty:
        return
    base = base.sort_values("sharpe_ratio", ascending=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Options Strategy Backtest Comparison", fontsize=14, fontweight="bold")

    _bar(axes[0, 0], base, "total_pnl", "Total P&L")
    _bar(axes[0, 1], base, "win_rate", "Win Rate")
    _bar(axes[1, 0], base, "max_drawdown", "Max Drawdown")
    _bar(axes[1, 1], base, "sharpe_ratio", "Sharpe Ratio")

    for axis in axes.ravel():
        axis.tick_params(axis="x", rotation=30)
        axis.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_file, dpi=160)
    plt.close(fig)


def _bar(axis, data: pd.DataFrame, column: str, title: str) -> None:
    axis.bar(data["strategy"], data[column], color="#2f6f73")
    axis.set_title(title)
    axis.set_xlabel("")


def _write_research_summary(frames: dict[str, pd.DataFrame], output_file: Path) -> None:
    metrics = frames["metrics"]
    iv = frames["iv_regime"]
    stop = frames["stop_loss_impact"]
    expiry = frames["expiry_pnl"]

    base = metrics[metrics["scenario"] == "no_stop_with_costs"].copy()
    if base.empty:
        output_file.write_text("# Research Summary\n\nNo trades were generated.\n", encoding="utf-8")
        return

    best_high_iv = _best_high_iv_strategy(iv)
    lowest_drawdown = base.loc[base["max_drawdown"].idxmax(), "strategy"]
    best_sharpe = base.loc[base["sharpe_ratio"].idxmax(), "strategy"]
    stop_effect = _stop_loss_effect(stop)
    expiry_note = _expiry_note(expiry)

    text = f"""# Research Summary

## Questions Answered

**Which strategy works better in high-IV environments?**  
{best_high_iv}

**Which strategy has lower drawdown?**  
{lowest_drawdown} had the least severe max drawdown in the base scenario.

**How does stop loss affect performance?**  
{stop_effect}

**What happens on expiry day?**  
{expiry_note}

**Which strategy gives better risk-adjusted return?**  
{best_sharpe} had the highest Sharpe ratio in the base scenario.

## Files Generated

- `metrics.csv`: total return, win rate, average P&L, max drawdown, Sharpe ratio, profit factor, risk-reward ratio, and max loss.
- `trades.csv`: trade-level details, entry IV regime, expiry, exit reason, P&L, and legs.
- `expiry_pnl.csv`: expiry-wise P&L grouped by strategy and exit reason.
- `iv_regime.csv`: performance split by high-IV and normal-IV entry regimes.
- `stop_loss_impact.csv`: strategy-level difference between no-stop and stop-loss scenarios.
- `cost_impact.csv`: brokerage and slippage impact.
- `strategy_comparison.png`: visual comparison of return, win rate, drawdown, and Sharpe ratio.
"""
    output_file.write_text(text, encoding="utf-8")


def _best_high_iv_strategy(iv: pd.DataFrame) -> str:
    high = iv[(iv["scenario"] == "no_stop_with_costs") & (iv["entry_iv_regime"] == "high")]
    if high.empty:
        return "No high-IV trades were available in the generated data."
    row = high.loc[high["total_pnl"].idxmax()]
    return f"{row['strategy']} produced the highest high-IV total P&L: {row['total_pnl']:.2f}."


def _stop_loss_effect(stop: pd.DataFrame) -> str:
    if stop.empty:
        return "No stop-loss comparison was generated."
    improved = int((stop["delta_max_drawdown"] > 0).sum())
    worse_pnl = int((stop["delta_total_pnl"] < 0).sum())
    return (
        f"The stop-loss scenario improved drawdown for {improved} strategies and reduced total P&L "
        f"for {worse_pnl} strategies versus the no-stop baseline."
    )


def _expiry_note(expiry: pd.DataFrame) -> str:
    if expiry.empty:
        return "No expiry-level trades were generated."
    base = expiry[(expiry["scenario"] == "no_stop_with_costs") & (expiry["exit_reason"] == "expiry")]
    if base.empty:
        return "Most trades exited before expiry in the base scenario."
    total = base["total_pnl"].sum()
    average = base["average_pnl"].mean()
    return f"Base-scenario trades that reached expiry generated total P&L of {total:.2f}, with mean expiry P&L of {average:.2f}."
