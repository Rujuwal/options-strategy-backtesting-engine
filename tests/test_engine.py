from options_backtester.data import generate_sample_option_chain
from options_backtester.engine import BacktestConfig, BacktestEngine


def test_engine_generates_trades_for_sample_chain():
    chain = generate_sample_option_chain(start="2024-01-02", end="2024-04-30", seed=7)
    engine = BacktestEngine(chain, BacktestConfig(target_dte=21, min_dte=7, brokerage_per_contract=0.0))

    result = engine.run("iron_condor")

    assert not result.trades.empty
    assert {"pnl", "entry_iv_regime", "exit_reason", "legs"}.issubset(result.trades.columns)
    assert not result.equity_curve.empty
