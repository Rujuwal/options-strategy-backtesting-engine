from __future__ import annotations

from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "date",
    "expiry",
    "spot",
    "strike",
    "option_type",
    "bid",
    "ask",
    "mid",
    "iv",
    "dte",
    "iv_regime",
}


def load_option_chain(path: str | Path) -> pd.DataFrame:
    chain = pd.read_csv(path, parse_dates=["date", "expiry"])
    missing = REQUIRED_COLUMNS.difference(chain.columns)
    if missing:
        raise ValueError(f"Option chain is missing required columns: {sorted(missing)}")
    return normalize_option_chain(chain)


def normalize_option_chain(chain: pd.DataFrame) -> pd.DataFrame:
    out = chain.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["expiry"] = pd.to_datetime(out["expiry"]).dt.normalize()
    out["option_type"] = out["option_type"].str.lower()
    out["iv_regime"] = out["iv_regime"].str.lower()
    out["strike"] = out["strike"].astype(float)
    out["spot"] = out["spot"].astype(float)
    out["bid"] = out["bid"].clip(lower=0.0).astype(float)
    out["ask"] = out["ask"].clip(lower=0.0).astype(float)
    out["mid"] = out["mid"].clip(lower=0.0).astype(float)
    out["iv"] = out["iv"].clip(lower=0.01).astype(float)
    out["dte"] = (out["expiry"] - out["date"]).dt.days.astype(int)
    return out.sort_values(["date", "expiry", "strike", "option_type"]).reset_index(drop=True)


def generate_sample_option_chain(
    start: str = "2022-01-03",
    end: str = "2024-12-31",
    seed: int = 42,
    initial_spot: float = 100.0,
    strike_step: float = 5.0,
    max_dte: int = 45,
    risk_free_rate: float = 0.04,
) -> pd.DataFrame:
    """Create realistic synthetic option-chain snapshots for local demos.

    The generator uses a simple stochastic spot path and a Markov-style IV regime.
    It is not market data, but it is useful for testing the full engine without a
    paid options feed.
    """

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    if len(dates) < 40:
        raise ValueError("Sample range must contain at least 40 business days.")

    high_iv = _generate_iv_regimes(len(dates), rng)
    spot = np.empty(len(dates), dtype=float)
    spot[0] = initial_spot

    for i in range(1, len(dates)):
        regime_vol = 0.34 if high_iv[i - 1] else 0.16
        daily_vol = regime_vol / sqrt(252)
        drift = 0.00015
        shock = rng.normal(drift, daily_vol)
        spot[i] = max(10.0, spot[i - 1] * exp(shock))

    min_strike = np.floor(spot.min() * 0.65 / strike_step) * strike_step
    max_strike = np.ceil(spot.max() * 1.35 / strike_step) * strike_step
    strikes = np.arange(min_strike, max_strike + strike_step, strike_step)
    expiries = _weekly_expiries(dates[0], dates[-1] + pd.Timedelta(days=max_dte + 7))

    rows: list[dict[str, object]] = []
    for i, date in enumerate(dates):
        available_expiries = expiries[(expiries >= date) & (expiries <= date + pd.Timedelta(days=max_dte))]
        base_iv = 0.36 if high_iv[i] else 0.17
        regime = "high" if high_iv[i] else "normal"

        for expiry in available_expiries:
            dte = int((expiry - date).days)
            t = max(dte / 365.0, 0.0)
            term_adjustment = 0.02 * np.sqrt(max(dte, 1) / 30.0)

            for strike in strikes:
                moneyness = strike / spot[i] - 1.0
                smile = 0.45 * abs(moneyness) + (0.05 if moneyness < -0.08 else 0.0)
                iv = float(np.clip(base_iv + term_adjustment + smile + rng.normal(0, 0.006), 0.06, 0.85))

                for option_type in ("call", "put"):
                    mid = black_scholes_price(
                        spot=float(spot[i]),
                        strike=float(strike),
                        time_to_expiry=t,
                        rate=risk_free_rate,
                        volatility=iv,
                        option_type=option_type,
                    )
                    spread = max(0.05, mid * (0.035 + 0.02 * abs(moneyness)))
                    bid = max(0.0, mid - spread / 2)
                    ask = mid + spread / 2
                    rows.append(
                        {
                            "date": date,
                            "expiry": expiry,
                            "spot": round(float(spot[i]), 4),
                            "strike": round(float(strike), 2),
                            "option_type": option_type,
                            "bid": round(float(bid), 4),
                            "ask": round(float(ask), 4),
                            "mid": round(float(mid), 4),
                            "iv": round(iv, 4),
                            "dte": dte,
                            "iv_regime": regime,
                        }
                    )

    return normalize_option_chain(pd.DataFrame(rows))


def black_scholes_price(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    option_type: str,
) -> float:
    if time_to_expiry <= 0:
        if option_type == "call":
            return max(spot - strike, 0.0)
        return max(strike - spot, 0.0)

    sigma_sqrt_t = volatility * sqrt(time_to_expiry)
    if sigma_sqrt_t <= 0:
        discounted_strike = strike * exp(-rate * time_to_expiry)
        if option_type == "call":
            return max(spot - discounted_strike, 0.0)
        return max(discounted_strike - spot, 0.0)

    d1 = (log(spot / strike) + (rate + 0.5 * volatility**2) * time_to_expiry) / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t
    if option_type == "call":
        return spot * _norm_cdf(d1) - strike * exp(-rate * time_to_expiry) * _norm_cdf(d2)
    return strike * exp(-rate * time_to_expiry) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def _norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _generate_iv_regimes(size: int, rng: np.random.Generator) -> np.ndarray:
    regimes = np.zeros(size, dtype=bool)
    regimes[0] = False
    for i in range(1, size):
        if regimes[i - 1]:
            regimes[i] = rng.random() > 0.12
        else:
            regimes[i] = rng.random() < 0.05
    return regimes


def _weekly_expiries(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    first_friday = start + pd.offsets.Week(weekday=4)
    if first_friday < start:
        first_friday += pd.Timedelta(days=7)
    return pd.date_range(first_friday.normalize(), end.normalize(), freq="W-FRI")
