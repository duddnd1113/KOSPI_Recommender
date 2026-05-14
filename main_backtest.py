from __future__ import annotations

import argparse

import pandas as pd

from src.backtester import plot_equity_curve, run_backtest, save_backtest
from src.utils import load_config, parse_date


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=str, required=True)
    p.add_argument("--end", type=str, required=True)
    args = p.parse_args()

    config = load_config()
    start = parse_date(args.start)
    end = parse_date(args.end)

    weekly, picks = run_backtest(start, end, config)
    if weekly.empty:
        print("Backtest produced no results (check date range / data).")
        return 1

    weekly_path, picks_path = save_backtest(weekly, picks, start, end)
    fig_path = plot_equity_curve(weekly, start, end) if config["backtest"].get("plot_equity_curve", True) else None

    summary = weekly.attrs.get("summary", {})
    print("Summary:", summary)
    print(f"Saved: {weekly_path}")
    print(f"Saved: {picks_path}")
    if fig_path:
        print(f"Figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

