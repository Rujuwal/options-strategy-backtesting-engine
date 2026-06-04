from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from options_backtester.data import load_option_chain, normalize_option_chain
from options_backtester.models import BacktestResult, Leg, StrategyParameters, Trade
from options_backtester.strategies import StrategyBuilder, available_strategies


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 100_000.0
    contracts: int = 1
    contract_multiplier: int = 100
    target_dte: int = 30
    min_dte: int = 7
    stop_loss_pct: float | None = None
    brokerage_per_contract: float = 1.25
    slippage_bps: float = 5.0
    strategy_params: StrategyParameters = StrategyParameters()


class BacktestEngine:
    def __init__(self, option_chain: pd.DataFrame | str | Path, config: BacktestConfig | None = None) -> None:
        if isinstance(option_chain, (str, Path)):
            chain = load_option_chain(option_chain)
        else:
            chain = normalize_option_chain(option_chain)

        self.chain = chain
        self.config = config or BacktestConfig()
        self._indexed = self.chain.set_index(["date", "expiry", "option_type", "strike"]).sort_index()
        self._dates = pd.Index(sorted(self.chain["date"].unique()))
        self._expiries_by_date = {
            date: values[values >= date]
            for date, values in self.chain.groupby("date")["expiry"].unique().items()
        }
        self._spots = self.chain.groupby("date")["spot"].first().sort_index()

    def run(self, strategy_name: str) -> BacktestResult:
        strategies = available_strategies()
        if strategy_name not in strategies:
            raise ValueError(f"Unknown strategy '{strategy_name}'. Choose from {sorted(strategies)}.")
        return self._run_strategy(strategy_name, strategies[strategy_name])

    def run_many(self, strategy_names: list[str] | None = None) -> dict[str, BacktestResult]:
        names = strategy_names or list(available_strategies())
        return {name: self.run(name) for name in names}

    def _run_strategy(self, strategy_name: str, builder: StrategyBuilder) -> BacktestResult:
        trades: list[Trade] = []
        equity_rows: list[dict[str, object]] = []
        realized_pnl = 0.0
        date_position = 0

        while date_position < len(self._dates):
            entry_date = pd.Timestamp(self._dates[date_position])
            expiry = self._select_expiry(entry_date)
            if expiry is None:
                date_position += 1
                continue

            entry_chain = self._chain_slice(entry_date, expiry)
            if entry_chain.empty:
                date_position += 1
                continue

            entry_spot = float(entry_chain["spot"].iloc[0])
            legs = builder(
                entry_chain,
                entry_spot,
                self.config.strategy_params,
                self.config.contracts,
                self.config.contract_multiplier,
            )

            entry_cashflow, entry_brokerage = self._cashflow(entry_date, expiry, legs, is_entry=True)
            risk_base = max(abs(entry_cashflow), self._gross_option_premium(entry_date, expiry, legs), 1.0)
            entry_iv = float(entry_chain["iv"].mean())
            entry_regime = str(entry_chain["iv_regime"].mode().iloc[0])
            dte_at_entry = int((expiry - entry_date).days)

            trade_pnl = 0.0
            exit_reason = "expiry"
            exit_date = entry_date
            exit_spot = entry_spot
            exit_brokerage = 0.0
            max_unrealized_profit = float("-inf")
            max_unrealized_loss = float("inf")

            for current_date in self._dates[date_position:]:
                current_date = pd.Timestamp(current_date)
                if current_date > expiry:
                    break
                if self._chain_slice(current_date, expiry).empty:
                    continue

                exit_cashflow, exit_brokerage = self._cashflow(current_date, expiry, legs, is_entry=False)
                current_pnl = entry_cashflow + exit_cashflow - entry_brokerage - exit_brokerage
                max_unrealized_profit = max(max_unrealized_profit, current_pnl)
                max_unrealized_loss = min(max_unrealized_loss, current_pnl)
                exit_date = current_date
                exit_spot = float(self._spots.loc[current_date])
                trade_pnl = current_pnl

                equity_rows.append(
                    {
                        "date": current_date,
                        "strategy": strategy_name,
                        "equity": self.config.initial_capital + realized_pnl + current_pnl,
                        "unrealized_pnl": current_pnl,
                        "realized_pnl": realized_pnl,
                    }
                )

                if self.config.stop_loss_pct is not None and current_pnl <= -risk_base * self.config.stop_loss_pct:
                    exit_reason = "stop_loss"
                    break
                if current_date >= expiry:
                    exit_reason = "expiry"
                    break

            realized_pnl += trade_pnl
            trades.append(
                Trade(
                    strategy=strategy_name,
                    entry_date=entry_date.date().isoformat(),
                    exit_date=exit_date.date().isoformat(),
                    expiry=expiry.date().isoformat(),
                    exit_reason=exit_reason,
                    dte_at_entry=dte_at_entry,
                    entry_spot=round(entry_spot, 4),
                    exit_spot=round(exit_spot, 4),
                    entry_iv=round(entry_iv, 4),
                    entry_iv_regime=entry_regime,
                    pnl=round(trade_pnl, 2),
                    return_on_capital=trade_pnl / self.config.initial_capital,
                    return_on_risk=trade_pnl / risk_base,
                    gross_entry_cashflow=round(entry_cashflow, 2),
                    brokerage_paid=round(entry_brokerage + exit_brokerage, 2),
                    slippage_bps=self.config.slippage_bps,
                    max_unrealized_profit=round(max_unrealized_profit, 2),
                    max_unrealized_loss=round(max_unrealized_loss, 2),
                    legs=format_legs(legs),
                )
            )

            next_dates = self._dates[self._dates > exit_date]
            if len(next_dates) == 0:
                break
            date_position = int(self._dates.get_loc(next_dates[0]))

        trades_df = pd.DataFrame([asdict(trade) for trade in trades])
        equity_df = pd.DataFrame(equity_rows)
        if equity_df.empty:
            equity_df = pd.DataFrame(columns=["date", "strategy", "equity", "unrealized_pnl", "realized_pnl"])
        return BacktestResult(strategy_name, trades_df, equity_df, self.config.initial_capital)

    def _select_expiry(self, date: pd.Timestamp) -> pd.Timestamp | None:
        expiries = pd.to_datetime(self._expiries_by_date.get(date, []))
        if len(expiries) == 0:
            return None
        expiries = expiries[(expiries - date).days >= self.config.min_dte]
        if len(expiries) == 0:
            return None
        distances = abs((expiries - date).days - self.config.target_dte)
        return pd.Timestamp(expiries[distances.argmin()])

    def _chain_slice(self, date: pd.Timestamp, expiry: pd.Timestamp) -> pd.DataFrame:
        mask = (self.chain["date"] == date) & (self.chain["expiry"] == expiry)
        return self.chain.loc[mask]

    def _cashflow(self, date: pd.Timestamp, expiry: pd.Timestamp, legs: list[Leg], is_entry: bool) -> tuple[float, float]:
        total_cashflow = 0.0
        total_brokerage = 0.0
        for leg in legs:
            if leg.asset_type == "underlying":
                spot = float(self._spots.loc[date])
                fill = self._apply_underlying_slippage(spot, leg, is_entry)
                total_cashflow += self._leg_cashflow(leg, fill, multiplier=1, is_entry=is_entry)
                continue

            quote = self._quote(date, expiry, leg)
            fill = self._fill_price(quote, leg, is_entry)
            total_cashflow += self._leg_cashflow(
                leg,
                fill,
                multiplier=self.config.contract_multiplier,
                is_entry=is_entry,
            )
            total_brokerage += abs(leg.quantity) * self.config.brokerage_per_contract

        return total_cashflow, total_brokerage

    def _quote(self, date: pd.Timestamp, expiry: pd.Timestamp, leg: Leg) -> pd.Series:
        if leg.option_type is None or leg.strike is None:
            raise ValueError("Option legs require option_type and strike.")
        try:
            row = self._indexed.loc[(date, expiry, leg.option_type, leg.strike)]
        except KeyError as exc:
            raise KeyError(
                f"Missing quote for {leg.option_type} {leg.strike} on {date.date()} expiring {expiry.date()}."
            ) from exc
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        return row

    def _fill_price(self, quote: pd.Series, leg: Leg, is_entry: bool) -> float:
        bps = self.config.slippage_bps / 10_000.0
        if is_entry:
            if leg.side == "long":
                return float(quote["ask"]) * (1.0 + bps)
            return float(quote["bid"]) * (1.0 - bps)

        if leg.side == "long":
            return float(quote["bid"]) * (1.0 - bps)
        return float(quote["ask"]) * (1.0 + bps)

    def _apply_underlying_slippage(self, spot: float, leg: Leg, is_entry: bool) -> float:
        bps = self.config.slippage_bps / 10_000.0
        if is_entry:
            return spot * (1.0 + bps) if leg.side == "long" else spot * (1.0 - bps)
        return spot * (1.0 - bps) if leg.side == "long" else spot * (1.0 + bps)

    @staticmethod
    def _leg_cashflow(leg: Leg, fill: float, multiplier: int, is_entry: bool) -> float:
        signed_quantity = leg.signed_quantity
        if is_entry:
            return -signed_quantity * fill * multiplier
        return signed_quantity * fill * multiplier

    def _gross_option_premium(self, date: pd.Timestamp, expiry: pd.Timestamp, legs: list[Leg]) -> float:
        premium = 0.0
        for leg in legs:
            if leg.asset_type != "option":
                continue
            quote = self._quote(date, expiry, leg)
            premium += abs(leg.quantity) * float(quote["mid"]) * self.config.contract_multiplier
        return premium


def format_legs(legs: list[Leg]) -> str:
    formatted = []
    for leg in legs:
        if leg.asset_type == "underlying":
            formatted.append(f"{leg.side} {leg.quantity} shares")
        else:
            formatted.append(f"{leg.side} {leg.quantity} {leg.option_type} {leg.strike:g}")
    return "; ".join(formatted)
