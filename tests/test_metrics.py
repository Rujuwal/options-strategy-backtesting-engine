import pandas as pd
import pytest

from options_backtester.metrics import calculate_metrics, max_drawdown
from options_backtester.models import BacktestResult


def test_calculate_metrics_uses_trade_pnl_and_equity_curve():
    trades = pd.DataFrame({"pnl": [100.0, -50.0, 25.0]})
    equity = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "equity": [1000.0, 900.0, 1100.0],
        }
    )
    result = BacktestResult("demo", trades, equity, 1000.0)

    metrics = calculate_metrics(result)

    assert metrics["total_pnl"] == 75.0
    assert metrics["total_return"] == 0.075
    assert metrics["win_rate"] == 0.6667
    assert metrics["profit_factor"] == 2.5
    assert metrics["max_loss"] == -50.0


def test_max_drawdown_returns_negative_fraction():
    equity = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "equity": [1000.0, 800.0, 900.0],
        }
    )

    assert max_drawdown(equity) == pytest.approx(-0.2)
