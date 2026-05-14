from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def filter_universe(
    listings: pd.DataFrame,
    ohlcv_map: Dict[str, pd.DataFrame],
    asof: pd.Timestamp,
    config: dict,
) -> pd.DataFrame:
    """
    Apply basic liquidity/price/data-availability filters.

    Returns listings subset with extra columns used in later stages:
    - last_close
    - avg_trading_value_lookback
    - missing_ratio_lookback
    """
    ucfg = config["universe"]
    lookback = int(ucfg["liquidity_lookback_days"])
    min_price = float(ucfg["min_price"])
    min_hist = int(ucfg["min_history_days"])
    max_missing = float(ucfg["max_missing_ratio"])
    bottom_pct = float(ucfg["exclude_bottom_pct_by_trading_value"])

    rows = []
    for _, r in listings.iterrows():
        code = str(r["code"]).zfill(6)
        df = ohlcv_map.get(code)
        if df is None or df.empty:
            continue
        df = df.loc[:asof]
        if len(df) < min_hist:
            continue
        tail = df.tail(lookback)
        missing_ratio = float(tail[["open", "high", "low", "close", "volume"]].isna().mean().mean())
        if missing_ratio > max_missing:
            continue

        last_close = float(tail["close"].dropna().iloc[-1]) if not tail["close"].dropna().empty else np.nan
        if not np.isfinite(last_close) or last_close < min_price:
            continue

        value = tail["value"]
        if value.isna().all():
            value = tail["close"] * tail["volume"]
        avg_val = float(value.dropna().mean()) if not value.dropna().empty else np.nan
        if not np.isfinite(avg_val):
            continue

        rows.append(
            {
                "code": code,
                "name": r.get("name", ""),
                "market": r.get("market", "KOSPI"),
                "last_close": last_close,
                "avg_trading_value_lookback": avg_val,
                "missing_ratio_lookback": missing_ratio,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # liquidity filter: drop bottom pct by avg trading value
    cutoff = out["avg_trading_value_lookback"].quantile(bottom_pct)
    out = out[out["avg_trading_value_lookback"] >= cutoff].copy()
    out = out.sort_values(["avg_trading_value_lookback", "code"], ascending=[False, True]).reset_index(drop=True)
    return out

