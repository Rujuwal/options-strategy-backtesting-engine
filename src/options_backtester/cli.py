from __future__ import annotations

import argparse
from pathlib import Path

from options_backtester.data import generate_sample_option_chain, load_option_chain
from options_backtester.engine import BacktestConfig
from options_backtester.models import StrategyParameters
from options_backtester.report import run_research_suite
from options_backtester.strategies import available_strategies


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run options strategy backtests and generate research reports.")
    parser.add_argument("--input", type=Path, help="CSV option chain. If omitted, synthetic sample data is generated.")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Directory for generated reports.")
    parser.add_argument("--start", default="2022-01-03", help="Sample-data start date.")
    parser.add_argument("--end", default="2024-12-31", help="Sample-data end date.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for generated sample data.")
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--contracts", type=int, default=1)
    parser.add_argument("--target-dte", type=int, default=30)
    parser.add_argument("--min-dte", type=int, default=7)
    parser.add_argument("--stop-loss-pct", type=float, default=1.0, help="Stop loss as a multiple of entry premium/risk.")
    parser.add_argument("--brokerage", type=float, default=1.25, help="Brokerage per options contract per side.")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="Slippage in basis points.")
    parser.add_argument("--otm-pct", type=float, default=0.05, help="OTM strike distance for income strategies.")
    parser.add_argument("--wing-pct", type=float, default=0.05, help="Wing width for spreads.")
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=sorted(available_strategies()),
        default=sorted(available_strategies()),
        help="Strategies to run.",
    )
    parser.add_argument("--save-sample-data", action="store_true", help="Save generated chain to data/sample_option_chain.csv.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.input:
        chain = load_option_chain(args.input)
    else:
        chain = generate_sample_option_chain(start=args.start, end=args.end, seed=args.seed)
        if args.save_sample_data:
            data_dir = Path("data")
            data_dir.mkdir(exist_ok=True)
            chain.to_csv(data_dir / "sample_option_chain.csv", index=False)

    config = BacktestConfig(
        initial_capital=args.initial_capital,
        contracts=args.contracts,
        target_dte=args.target_dte,
        min_dte=args.min_dte,
        stop_loss_pct=args.stop_loss_pct,
        brokerage_per_contract=args.brokerage,
        slippage_bps=args.slippage_bps,
        strategy_params=StrategyParameters(otm_pct=args.otm_pct, wing_pct=args.wing_pct),
    )

    frames = run_research_suite(chain, config, args.output, args.strategies)
    metrics = frames["metrics"]
    base_metrics = metrics[metrics["scenario"] == "no_stop_with_costs"].sort_values("sharpe_ratio", ascending=False)

    print(f"Reports written to: {args.output.resolve()}")
    print("\nBase scenario ranked by Sharpe ratio:")
    print(base_metrics[["strategy", "total_return", "win_rate", "max_drawdown", "sharpe_ratio", "profit_factor"]].to_string(index=False))


if __name__ == "__main__":
    main()
