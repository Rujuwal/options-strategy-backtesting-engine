from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from options_backtester.models import Leg, StrategyParameters

StrategyBuilder = Callable[[pd.DataFrame, float, StrategyParameters, int, int], list[Leg]]


def available_strategies() -> dict[str, StrategyBuilder]:
    return {
        "short_straddle": short_straddle,
        "short_strangle": short_strangle,
        "iron_condor": iron_condor,
        "bull_call_spread": bull_call_spread,
        "bear_put_spread": bear_put_spread,
        "covered_call": covered_call,
    }


def short_straddle(
    chain: pd.DataFrame,
    spot: float,
    params: StrategyParameters,
    contracts: int,
    contract_multiplier: int,
) -> list[Leg]:
    strike = nearest_strike(chain, spot)
    return [
        Leg("option", "short", contracts, "call", strike),
        Leg("option", "short", contracts, "put", strike),
    ]


def short_strangle(
    chain: pd.DataFrame,
    spot: float,
    params: StrategyParameters,
    contracts: int,
    contract_multiplier: int,
) -> list[Leg]:
    put_strike = nearest_strike(chain, spot * (1.0 - params.otm_pct))
    call_strike = nearest_strike(chain, spot * (1.0 + params.otm_pct))
    return [
        Leg("option", "short", contracts, "put", put_strike),
        Leg("option", "short", contracts, "call", call_strike),
    ]


def iron_condor(
    chain: pd.DataFrame,
    spot: float,
    params: StrategyParameters,
    contracts: int,
    contract_multiplier: int,
) -> list[Leg]:
    short_put = nearest_strike(chain, spot * (1.0 - params.otm_pct))
    long_put = nearest_strike(chain, spot * (1.0 - params.otm_pct - params.wing_pct))
    short_call = nearest_strike(chain, spot * (1.0 + params.otm_pct))
    long_call = nearest_strike(chain, spot * (1.0 + params.otm_pct + params.wing_pct))
    return [
        Leg("option", "long", contracts, "put", long_put),
        Leg("option", "short", contracts, "put", short_put),
        Leg("option", "short", contracts, "call", short_call),
        Leg("option", "long", contracts, "call", long_call),
    ]


def bull_call_spread(
    chain: pd.DataFrame,
    spot: float,
    params: StrategyParameters,
    contracts: int,
    contract_multiplier: int,
) -> list[Leg]:
    long_call = nearest_strike(chain, spot)
    short_call = nearest_strike(chain, spot * (1.0 + params.wing_pct))
    return [
        Leg("option", "long", contracts, "call", long_call),
        Leg("option", "short", contracts, "call", short_call),
    ]


def bear_put_spread(
    chain: pd.DataFrame,
    spot: float,
    params: StrategyParameters,
    contracts: int,
    contract_multiplier: int,
) -> list[Leg]:
    long_put = nearest_strike(chain, spot)
    short_put = nearest_strike(chain, spot * (1.0 - params.wing_pct))
    return [
        Leg("option", "long", contracts, "put", long_put),
        Leg("option", "short", contracts, "put", short_put),
    ]


def covered_call(
    chain: pd.DataFrame,
    spot: float,
    params: StrategyParameters,
    contracts: int,
    contract_multiplier: int,
) -> list[Leg]:
    call_strike = nearest_strike(chain, spot * (1.0 + params.otm_pct))
    return [
        Leg("underlying", "long", contracts * contract_multiplier),
        Leg("option", "short", contracts, "call", call_strike),
    ]


def nearest_strike(chain: pd.DataFrame, target: float) -> float:
    strikes = chain["strike"].drop_duplicates().to_numpy(dtype=float)
    if len(strikes) == 0:
        raise ValueError("Cannot select strike from an empty option chain.")
    return float(strikes[abs(strikes - target).argmin()])
