from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .data_loader import DataLoader
from .recommender import recommend_from_ohlcv_map
from .utils import (
    compute_mdd,
    ensure_dirs,
    first_weekday_after,
    get_project_root,
    next_trading_day,
    parse_date,
    prev_or_equal_trading_day,
    setup_logger,
)


logger = setup_logger()


def _week_thursday_dates(trading_days: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp, weekday: int) -> List[pd.Timestamp]:
    days = pd.DatetimeIndex(trading_days).normalize()
    days = days[(days >= start) & (days <= end)]
    return [pd.Timestamp(d).normalize() for d in days if pd.Timestamp(d).weekday() == weekday]


def _get_entry_exit_days(trading_days: pd.DatetimeIndex, asof: pd.Timestamp, config: dict) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    bcfg = config["backtest"]
    entry = next_trading_day(trading_days, asof)
    if entry is None:
        return None, None
    # exit: first trading day after entry with weekday==exit_weekday
    exit_day = first_weekday_after(trading_days, entry, int(bcfg["exit_weekday"]))
    return entry, exit_day


def run_backtest(start: str | dt.date, end: str | dt.date, config: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Weekly backtest:
    - rebalance on Thursday close (as-of)
    - buy next trading day open
    - sell next week's Thursday close (first trading day matching weekday after entry)
    - top_k equal weight

    Returns:
    - weekly_result: one row per week
    - picks_result: per-pick detail
    """
    dl = DataLoader(config)
    start_ts = parse_date(start)
    end_ts = parse_date(end)

    # trading calendar (pad for exit calculation)
    cal = dl.get_trading_days(start_ts - pd.Timedelta(days=30), end_ts + pd.Timedelta(days=30))
    start_td = prev_or_equal_trading_day(cal, start_ts) or start_ts
    end_td = prev_or_equal_trading_day(cal, end_ts) or end_ts

    reb_wd = int(config["backtest"]["rebalance_weekday"])  # Thu=3
    asof_days = _week_thursday_dates(cal, start_td, end_td, reb_wd)
    if not asof_days:
        raise RuntimeError("No rebalance(as-of) days found in the given range.")

    fee_bps = float(config["backtest"].get("fee_bps", 0.0))
    top_k = int(config["backtest"].get("top_k", 3))

    # --- preload listings and OHLCV once (critical for speed) ---
    listings = dl.get_kospi_listings()
    max_tickers = config.get("data", {}).get("max_tickers", None)
    if max_tickers:
        try:
            max_tickers = int(max_tickers)
            if "marcap" in listings.columns:
                listings = listings.sort_values("marcap", ascending=False).head(max_tickers).copy()
            else:
                listings = listings.head(max_tickers).copy()
            logger.info(f"[BT] Using max_tickers={max_tickers} for this backtest.")
        except Exception:
            pass

    buffer_days = int(config["data"].get("start_buffer_days", 90))
    dl_start = start_td - pd.Timedelta(days=buffer_days)
    dl_end = end_td

    ohlcv_map: Dict[str, pd.DataFrame] = {}
    failed = 0
    for code in listings["code"].astype(str).tolist():
        try:
            ohlcv_map[code] = dl.get_ohlcv(code, dl_start, dl_end)
        except Exception:
            failed += 1
            continue
    if failed:
        logger.info(f"[BT] OHLCV preload failed for {failed} tickers (excluded).")

    weekly_rows = []
    pick_rows = []
    equity = 1.0

    for i, asof in enumerate(asof_days):
        entry, exit_day = _get_entry_exit_days(cal, asof, config)
        if entry is None or exit_day is None:
            break
        if exit_day > end_td:
            break

        rec = recommend_from_ohlcv_map(asof, listings, ohlcv_map, config)
        if rec.empty:
            continue
        rec = rec.head(top_k)
        codes = rec["code"].astype(str).tolist()

        # fetch OHLCV for each code covering entry..exit
        indiv_rets = []
        for code in codes:
            try:
                df = ohlcv_map.get(code)
                if df is None or df.empty:
                    continue
                if entry not in df.index or exit_day not in df.index:
                    continue
                buy = float(df.loc[entry, "open"])
                sell = float(df.loc[exit_day, "close"])
                r = sell / buy - 1.0
                indiv_rets.append(r)
                pick_rows.append(
                    {
                        "asof": asof.date(),
                        "entry": entry.date(),
                        "exit": exit_day.date(),
                        "code": code,
                        "name": rec.set_index("code").loc[code, "name"] if code in rec["code"].values else "",
                        "return": r,
                        "total_score": float(rec.set_index("code").loc[code, "total_score"]),
                    }
                )
            except Exception:
                continue

        if not indiv_rets:
            continue

        port_ret = float(np.mean(indiv_rets))
        # simple fee model: apply fee_bps on entry+exit (round-trip)
        port_ret -= 2.0 * fee_bps / 10000.0

        equity *= (1.0 + port_ret)
        weekly_rows.append(
            {
                "asof": asof.date(),
                "entry": entry.date(),
                "exit": exit_day.date(),
                "n_picks": len(indiv_rets),
                "weekly_return": port_ret,
                "equity": equity,
            }
        )

        if (i + 1) % 10 == 0:
            logger.info(f"[BT] processed {i+1}/{len(asof_days)} weeks...")

    weekly = pd.DataFrame(weekly_rows)
    picks = pd.DataFrame(pick_rows)
    if weekly.empty:
        return weekly, picks

    weekly["equity_curve"] = weekly["equity"]
    weekly["cum_return"] = weekly["equity_curve"] - 1.0

    avg_weekly = float(weekly["weekly_return"].mean())
    win_rate = float((weekly["weekly_return"] > 0).mean())
    mdd = compute_mdd(weekly["equity_curve"])
    weekly.attrs["summary"] = {
        "cum_return": float(weekly["equity_curve"].iloc[-1] - 1.0),
        "avg_weekly_return": avg_weekly,
        "win_rate": win_rate,
        "mdd": mdd,
        "n_weeks": int(len(weekly)),
    }

    return weekly, picks


def save_backtest(weekly: pd.DataFrame, picks: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> Tuple[Path, Path]:
    root = get_project_root()
    out_dir = root / "outputs" / "backtests"
    ensure_dirs(out_dir)
    weekly_path = out_dir / f"backtest_weekly_{start.date()}_{end.date()}.csv"
    picks_path = out_dir / f"backtest_picks_{start.date()}_{end.date()}.csv"
    weekly.to_csv(weekly_path, index=False, encoding="utf-8-sig")
    picks.to_csv(picks_path, index=False, encoding="utf-8-sig")
    return weekly_path, picks_path


def plot_equity_curve(weekly: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> Optional[Path]:
    if weekly is None or weekly.empty:
        return None
    import matplotlib.pyplot as plt

    root = get_project_root()
    fig_dir = root / "outputs" / "figures"
    ensure_dirs(fig_dir)
    path = fig_dir / f"equity_curve_{start.date()}_{end.date()}.png"

    x = pd.to_datetime(weekly["exit"])
    y = weekly["equity_curve"]
    plt.figure(figsize=(10, 5))
    plt.plot(x, y, linewidth=2)
    plt.title("Equity Curve (Weekly, Top-3 Equal Weight)")
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path

