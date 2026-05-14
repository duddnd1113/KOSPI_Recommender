from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from .utils import ensure_dirs, get_project_root, parse_date, setup_logger, to_yyyymmdd


logger = setup_logger()


@dataclass(frozen=True)
class ListingItem:
    code: str
    name: str


class DataLoader:
    """
    Data access layer with caching and source fallbacks.

    - Listing: KOSPI listings (code, name)
    - OHLCV: daily OHLCV with standardized columns:
    ['open','high','low','close','volume','value'] with DatetimeIndex (normalized)
    """

    def __init__(self, config: dict):
        self.config = config
        root = get_project_root()
        raw_dir = root / config["data"]["cache_dir_raw"]
        self.cache_raw = raw_dir
        ensure_dirs(self.cache_raw)

    @staticmethod
    def _normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
        alias_map = {
            "\uc2dc\uac00": "open",
            "Open": "open",
            "?쒓?": "open",
            "???": "open",
            "\uace0\uac00": "high",
            "High": "high",
            "怨좉?": "high",
            "?⑥쥒?": "high",
            "\uc800\uac00": "low",
            "Low": "low",
            "?媛": "low",
            "??揶쎛": "low",
            "\uc885\uac00": "close",
            "Close": "close",
            "醫낃?": "close",
            "?ル굛?": "close",
            "\uac70\ub798\ub7c9": "volume",
            "Volume": "volume",
            "嫄곕옒??": "volume",
            "椰꾧퀡???": "volume",
            "\uac70\ub798\ub300\uae08": "value",
            "Value": "value",
            "嫄곕옒?湲?": "value",
            "椰꾧퀡???疫?": "value",
        }
        return df.rename(columns={c: alias_map[c] for c in df.columns if c in alias_map})

    @staticmethod
    def _ensure_value_column(df: pd.DataFrame) -> pd.DataFrame:
        if "value" not in df.columns and {"close", "volume"}.issubset(df.columns):
            df["value"] = df["close"].astype(float) * df["volume"].astype(float)
        return df

    # ---------- listing ----------
    def get_kospi_listings(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Returns DataFrame columns: ['code','name','market'].
        Cached to data/raw/kospi_listings.parquet
        """
        cache_path = self.cache_raw / "kospi_listings.parquet"
        if cache_path.exists() and not force_refresh:
            return pd.read_parquet(cache_path)

        df = None
        try:
            import FinanceDataReader as fdr

            df = fdr.StockListing("KOSPI")
            cols = {c.lower(): c for c in df.columns}
            code_col = cols.get("code") or cols.get("symbol") or cols.get("\uc885\ubaa9\ucf54\ub4dc")
            name_col = cols.get("name") or cols.get("\uc885\ubaa9\uba85")
            if code_col is None or name_col is None:
                raise ValueError("Unexpected listing columns from FinanceDataReader")

            keep = [code_col, name_col]
            marcap_col = None
            for cand in ["Marcap", "MarketCap", "\uc2dc\uac00\ucd1d\uc561", "?쒓?珥앹븸"]:
                if cand in df.columns:
                    marcap_col = cand
                    break
            if marcap_col is not None:
                keep.append(marcap_col)

            df = df[keep].rename(columns={code_col: "code", name_col: "name"})
            if marcap_col is not None:
                df = df.rename(columns={marcap_col: "marcap"})
            df["code"] = df["code"].astype(str).str.zfill(6)
            df["market"] = "KOSPI"
        except Exception as e:
            logger.warning(f"Listing via FinanceDataReader failed. Falling back to pykrx. err={e}")

        if df is None:
            try:
                from pykrx import stock

                tickers = stock.get_market_ticker_list(market="KOSPI")
                names = {t: stock.get_market_ticker_name(t) for t in tickers}
                df = pd.DataFrame({"code": tickers, "name": [names[t] for t in tickers]})
                df["code"] = df["code"].astype(str).str.zfill(6)
                df["market"] = "KOSPI"
            except Exception as e:
                raise RuntimeError(f"Failed to fetch KOSPI listings via both sources. err={e}") from e

        df = df.dropna(subset=["code", "name"]).drop_duplicates("code").sort_values("code").reset_index(drop=True)
        df.to_parquet(cache_path, index=False)
        return df

    # ---------- trading calendar ----------
    def get_trading_days(self, start: str | dt.date, end: str | dt.date) -> pd.DatetimeIndex:
        """
        Returns trading days between [start, end] using a liquid proxy ticker (Samsung).
        Cached to data/raw/trading_days_{start}_{end}.parquet
        """
        start_ts = parse_date(start)
        end_ts = parse_date(end)
        cache_path = self.cache_raw / f"trading_days_{start_ts.date()}_{end_ts.date()}.parquet"
        if cache_path.exists():
            d = pd.read_parquet(cache_path)
            return pd.DatetimeIndex(pd.to_datetime(d["date"]).dt.normalize()).sort_values()

        proxy = "005930"
        df = self.get_ohlcv(proxy, start_ts, end_ts, force_refresh=False)
        days = pd.DatetimeIndex(df.index).normalize()
        out = pd.DataFrame({"date": days})
        out.to_parquet(cache_path, index=False)
        return days

    def get_market_ohlcv_panel(
        self,
        market: str,
        start: str | dt.date | pd.Timestamp,
        end: str | dt.date | pd.Timestamp,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Bulk OHLCV for all tickers in a market using pykrx day-by-day API.

        Returns DataFrame with columns:
        ['date','code','open','high','low','close','volume','value']
        Cached to data/raw/market_ohlcv_{market}_{start}_{end}.parquet
        """
        start_ts = parse_date(start)
        end_ts = parse_date(end)
        cache_path = self.cache_raw / f"market_ohlcv_{market}_{start_ts.date()}_{end_ts.date()}.parquet"
        if cache_path.exists() and not force_refresh:
            return pd.read_parquet(cache_path)

        try:
            from pykrx import stock
        except Exception as e:
            raise RuntimeError("pykrx is required for bulk market OHLCV panel.") from e

        days = self.get_trading_days(start_ts, end_ts)

        # Probe the most recent trading day first to detect API failures early.
        # If pykrx's get_market_ohlcv_by_ticker returns empty or raises for the
        # latest day, we can fail immediately instead of retrying all N days.
        PROBE_DAYS = 3
        probe_days = list(days[-PROBE_DAYS:]) if len(days) >= PROBE_DAYS else list(days)
        probe_ok = False
        probe_exc = None
        for pd_ in reversed(probe_days):
            try:
                t = to_yyyymmdd(pd.Timestamp(pd_))
                probe_df = stock.get_market_ohlcv_by_ticker(t, market=market)
                if probe_df is not None and not probe_df.empty:
                    tmp_cols = self._normalize_ohlcv_columns(probe_df).columns.tolist()
                    if all(c in tmp_cols for c in ["open", "high", "low", "close", "volume"]):
                        probe_ok = True
                        break
            except Exception as e:
                probe_exc = e
        if not probe_ok:
            raise RuntimeError(
                f"pykrx get_market_ohlcv_by_ticker returned no usable data for {market} "
                f"(probe date range: {probe_days[0] if probe_days else 'N/A'}). "
                f"KRX API may have changed. exc={probe_exc!r}"
            )

        rows = []
        fail_n = 0
        first_fail_day = None
        first_fail_exc = None
        total_days = len(days)

        for i, d in enumerate(days):
            print(f"\r      [bulk] 날짜별 다운로드 {i+1}/{total_days}: {pd.Timestamp(d).date()} ...", end="", flush=True)
            try:
                t = to_yyyymmdd(pd.Timestamp(d))
                day_df = stock.get_market_ohlcv_by_ticker(t, market=market)
                if day_df is None or day_df.empty:
                    continue

                day_df = self._normalize_ohlcv_columns(day_df)
                needed = ["open", "high", "low", "close", "volume"]
                if not all(c in day_df.columns for c in needed):
                    continue

                day_df = self._ensure_value_column(day_df)
                day_df = day_df[["open", "high", "low", "close", "volume", "value"]].astype(float)
                tmp = day_df.reset_index()
                code_col = tmp.columns[0]
                tmp = tmp.rename(columns={code_col: "code"})
                tmp["code"] = tmp["code"].astype(str).str.zfill(6)
                tmp["date"] = pd.Timestamp(d).normalize()
                rows.append(tmp[["date", "code", "open", "high", "low", "close", "volume", "value"]])
            except Exception as e:
                fail_n += 1
                if first_fail_day is None:
                    first_fail_day = d
                    first_fail_exc = repr(e)
                continue
        print(flush=True)  # newline after progress line

        if not rows:
            raise RuntimeError(
                f"Failed to build market OHLCV panel for {market} in [{start_ts.date()}, {end_ts.date()}]. "
                f"(fail_days={fail_n}, first_fail_day={first_fail_day}, first_fail_exc={first_fail_exc})"
            )

        panel = pd.concat(rows, ignore_index=True)
        panel.to_parquet(cache_path, index=False)
        return panel

    # ---------- ohlcv ----------
    def _ohlcv_cache_path(self, code: str, start: pd.Timestamp, end: pd.Timestamp) -> Path:
        fmt = self.config["project"].get("cache_format", "parquet").lower()
        safe = f"{code}_{start.date()}_{end.date()}"
        return self.cache_raw / f"ohlcv_{safe}.{'parquet' if fmt == 'parquet' else 'csv'}"

    def get_ohlcv(
        self,
        code: str,
        start: str | dt.date | pd.Timestamp,
        end: str | dt.date | pd.Timestamp,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Daily OHLCV up to end (inclusive). Returns standardized columns with DatetimeIndex.
        """
        code = str(code).zfill(6)
        start_ts = parse_date(start)
        end_ts = parse_date(end)
        cache_path = self._ohlcv_cache_path(code, start_ts, end_ts)

        if cache_path.exists() and not force_refresh:
            try:
                if cache_path.suffix == ".parquet":
                    df = pd.read_parquet(cache_path)
                else:
                    df = pd.read_csv(cache_path)
                df["date"] = pd.to_datetime(df["date"]).dt.normalize()
                df = df.set_index("date").sort_index()
                return df
            except Exception as e:
                logger.warning(f"Cache read failed. refetching {code}. err={e}")

        df = None
        for src in self.config["data"].get("price_source_priority", ["pykrx", "fdr"]):
            if src == "pykrx":
                df = self._fetch_ohlcv_pykrx(code, start_ts, end_ts)
            elif src == "fdr":
                df = self._fetch_ohlcv_fdr(code, start_ts, end_ts)
            else:
                continue
            if df is not None and not df.empty:
                break

        if df is None or df.empty:
            raise RuntimeError(f"Failed to fetch OHLCV for {code} in [{start_ts.date()}, {end_ts.date()}]")

        df = df.sort_index()
        out = df.reset_index()
        idx_col = out.columns[0]
        if idx_col != "date":
            out = out.rename(columns={idx_col: "date"})
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()

        if cache_path.suffix == ".parquet":
            out.to_parquet(cache_path, index=False)
        else:
            out.to_csv(cache_path, index=False, encoding="utf-8-sig")

        return out.set_index("date").sort_index()

    def _fetch_ohlcv_pykrx(self, code: str, start: pd.Timestamp, end: pd.Timestamp) -> Optional[pd.DataFrame]:
        try:
            from pykrx import stock

            df = stock.get_market_ohlcv_by_date(to_yyyymmdd(start), to_yyyymmdd(end), code)
            if df is None or df.empty:
                return None

            df = self._normalize_ohlcv_columns(df)
            needed = ["open", "high", "low", "close", "volume"]
            if not all(c in df.columns for c in needed):
                return None

            df = self._ensure_value_column(df)
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            df = df[["open", "high", "low", "close", "volume", "value"]].astype(float)
            return df
        except Exception as e:
            logger.debug(f"pykrx OHLCV failed for {code}. err={e}")
            return None

    def _fetch_ohlcv_fdr(self, code: str, start: pd.Timestamp, end: pd.Timestamp) -> Optional[pd.DataFrame]:
        try:
            import FinanceDataReader as fdr

            df = fdr.DataReader(code, start, end)
            if df is None or df.empty:
                return None

            col_map = {c.lower(): c for c in df.columns}
            o = col_map.get("open")
            h = col_map.get("high")
            l = col_map.get("low")
            c = col_map.get("close")
            v = col_map.get("volume")
            if any(x is None for x in [o, h, l, c, v]):
                return None

            out = df[[o, h, l, c, v]].rename(columns={o: "open", h: "high", l: "low", c: "close", v: "volume"})
            out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
            out = out.astype(float)
            out["value"] = out["close"] * out["volume"]
            out = out[["open", "high", "low", "close", "volume", "value"]]
            return out
        except Exception as e:
            logger.debug(f"FDR OHLCV failed for {code}. err={e}")
            return None
