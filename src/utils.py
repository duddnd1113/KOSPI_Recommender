from __future__ import annotations

import datetime as dt
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import pandas as pd
import yaml


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    if config_path is None:
        config_path = get_project_root() / "config" / "strategy_config.yaml"
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(*paths: str | Path) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def setup_logger(name: str = "kospi_weekly", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def parse_date(s: str | dt.date | pd.Timestamp) -> pd.Timestamp:
    if isinstance(s, pd.Timestamp):
        return s.normalize()
    if isinstance(s, dt.date) and not isinstance(s, dt.datetime):
        return pd.Timestamp(s).normalize()
    return pd.Timestamp(s).normalize()


def to_yyyymmdd(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y%m%d")


def safe_pct_change(a: pd.Series, periods: int = 1) -> pd.Series:
    return a.pct_change(periods=periods)


def percentile_rank(s: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """
    Returns values in [0, 1]. Robust cross-sectional normalization.
    NaNs remain NaN.
    """
    if s.isna().all():
        return s
    ranks = s.rank(pct=True, method="average", na_option="keep")
    if higher_is_better:
        return ranks
    return 1.0 - ranks


def clip_by_percentile(s: pd.Series, low: float, high: float) -> pd.Series:
    if s.dropna().empty:
        return s
    lo = s.quantile(low)
    hi = s.quantile(high)
    return s.clip(lower=lo, upper=hi)


def compute_mdd(equity_curve: pd.Series) -> float:
    if equity_curve.dropna().empty:
        return float("nan")
    peak = equity_curve.cummax()
    dd = equity_curve / peak - 1.0
    return float(dd.min())


def next_trading_day(trading_days: Sequence[pd.Timestamp], day: pd.Timestamp) -> Optional[pd.Timestamp]:
    """
    trading_days must be sorted unique Timestamps (normalized).
    Returns first trading day strictly after `day`.
    """
    day = parse_date(day)
    idx = pd.Index(trading_days)
    pos = idx.searchsorted(day, side="right")
    if pos >= len(idx):
        return None
    return pd.Timestamp(idx[pos]).normalize()


def prev_or_equal_trading_day(trading_days: Sequence[pd.Timestamp], day: pd.Timestamp) -> Optional[pd.Timestamp]:
    """
    Returns last trading day <= `day`.
    """
    day = parse_date(day)
    idx = pd.Index(trading_days)
    pos = idx.searchsorted(day, side="right") - 1
    if pos < 0:
        return None
    return pd.Timestamp(idx[pos]).normalize()


def last_weekday_on_or_before(
    trading_days: Sequence[pd.Timestamp], day: pd.Timestamp, weekday: int
) -> Optional[pd.Timestamp]:
    """
    From trading_days <= day, find the latest date whose weekday matches.
    weekday: 0=Mon .. 6=Sun
    """
    d = prev_or_equal_trading_day(trading_days, day)
    if d is None:
        return None
    idx = pd.Index(trading_days)
    pos = idx.get_loc(d)
    for i in range(pos, -1, -1):
        t = pd.Timestamp(idx[i]).normalize()
        if t.weekday() == weekday:
            return t
    return None


def first_weekday_after(
    trading_days: Sequence[pd.Timestamp], day: pd.Timestamp, weekday: int
) -> Optional[pd.Timestamp]:
    """
    From trading_days > day, find the earliest date whose weekday matches.
    """
    idx = pd.Index(trading_days)
    pos = idx.searchsorted(parse_date(day), side="right")
    for i in range(pos, len(idx)):
        t = pd.Timestamp(idx[i]).normalize()
        if t.weekday() == weekday:
            return t
    return None

