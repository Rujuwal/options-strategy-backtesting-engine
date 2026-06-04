from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

OptionType = Literal["call", "put"]
Side = Literal["long", "short"]
AssetType = Literal["option", "underlying"]


@dataclass(frozen=True)
class Leg:
    asset_type: AssetType
    side: Side
    quantity: int = 1
    option_type: OptionType | None = None
    strike: float | None = None

    @property
    def signed_quantity(self) -> int:
        return self.quantity if self.side == "long" else -self.quantity


@dataclass(frozen=True)
class StrategyParameters:
    otm_pct: float = 0.05
    wing_pct: float = 0.05


@dataclass
class Trade:
    strategy: str
    entry_date: str
    exit_date: str
    expiry: str
    exit_reason: str
    dte_at_entry: int
    entry_spot: float
    exit_spot: float
    entry_iv: float
    entry_iv_regime: str
    pnl: float
    return_on_capital: float
    return_on_risk: float
    gross_entry_cashflow: float
    brokerage_paid: float
    slippage_bps: float
    max_unrealized_profit: float
    max_unrealized_loss: float
    legs: str


@dataclass
class BacktestResult:
    strategy: str
    trades: object
    equity_curve: object
    initial_capital: float
