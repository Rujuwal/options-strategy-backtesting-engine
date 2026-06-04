import pandas as pd

from options_backtester.models import StrategyParameters
from options_backtester.strategies import (
    bear_put_spread,
    bull_call_spread,
    covered_call,
    iron_condor,
    short_straddle,
    short_strangle,
)


def _chain():
    return pd.DataFrame({"strike": [80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0]})


def test_strategy_leg_counts():
    params = StrategyParameters()
    assert len(short_straddle(_chain(), 100.0, params, 1, 100)) == 2
    assert len(short_strangle(_chain(), 100.0, params, 1, 100)) == 2
    assert len(iron_condor(_chain(), 100.0, params, 1, 100)) == 4
    assert len(bull_call_spread(_chain(), 100.0, params, 1, 100)) == 2
    assert len(bear_put_spread(_chain(), 100.0, params, 1, 100)) == 2
    assert len(covered_call(_chain(), 100.0, params, 1, 100)) == 2


def test_covered_call_buys_covered_share_quantity():
    legs = covered_call(_chain(), 100.0, StrategyParameters(), contracts=2, contract_multiplier=100)

    assert legs[0].asset_type == "underlying"
    assert legs[0].quantity == 200
    assert legs[1].side == "short"
