from __future__ import annotations

import datetime as dt
import socket
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .data_loader import DataLoader
from .features import compute_feature_table
from .report import build_comment, methodology_markdown
from .scoring import score_features
from .utils import ensure_dirs, get_project_root, parse_date, prev_or_equal_trading_day, setup_logger


logger = setup_logger()

_WEEKDAY_KR = ["월", "화", "수", "목", "금", "토", "일"]


def _step(msg: str, t0: float) -> None:
    try:
        print(f"[{time.time()-t0:5.1f}s] {msg}", flush=True)
    except UnicodeEncodeError:
        # fallback for cp949 terminals: strip non-ascii
        safe = msg.encode("ascii", errors="replace").decode("ascii")
        print(f"[{time.time()-t0:5.1f}s] {safe}", flush=True)


def recommend_from_ohlcv_map(asof: pd.Timestamp, listings: pd.DataFrame, ohlcv_map: Dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    """
    Recommendation core that assumes OHLCV is already loaded in-memory (cached),
    so it can be reused efficiently (e.g., in backtests).
    """
    from .universe import filter_universe

    uni = filter_universe(listings, ohlcv_map, asof, config)
    if uni.empty:
        return pd.DataFrame()

    feat = compute_feature_table(uni, ohlcv_map, asof, config)
    scored = score_features(feat, config)
    if scored.empty:
        return scored

    top_k = int(config["recommendation"]["top_k"])
    out = scored.sort_values("total_score", ascending=False).head(top_k).copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    out.insert(1, "code", out.index.astype(str))
    out["comment"] = out.apply(build_comment, axis=1)
    out = out[
        [
            "rank",
            "code",
            "name",
            "total_score",
            "momentum_score",
            "flow_score",
            "breakout_score",
            "risk_score",
            "ret_3d",
            "ret_5d",
            "ret_10d",
            "avg_trading_value_5d",
            "avg_trading_value_20d",
            "comment",
        ]
    ]
    out.attrs["asof"] = str(asof.date())
    return out


def recommend(asof_date: str | dt.date | pd.Timestamp, config: dict) -> pd.DataFrame:
    """
    End-to-end recommendation for 금요일 시가 → 목요일 종가 전략.
    """
    t0 = time.time()

    _step("[START] 추천 시작", t0)

    dl = DataLoader(config)
    asof_in = parse_date(asof_date)

    # trading calendar
    _step("[1/6] 거래일 캘린더 로딩 중...", t0)
    cal = dl.get_trading_days(asof_in - pd.Timedelta(days=30), asof_in)
    asof = prev_or_equal_trading_day(cal, asof_in) if config["recommendation"].get("asof_prefer_recent_trading_day", True) else asof_in
    if asof is None:
        raise RuntimeError("No trading day found on/before given date.")
    _step(f"[1/6] 기준일: {asof.date()} ({_WEEKDAY_KR[asof.weekday()]}요일)", t0)

    # listings
    _step("[2/6] KOSPI 종목 리스트 로딩 중...", t0)
    listings = dl.get_kospi_listings()
    max_tickers = config.get("data", {}).get("max_tickers", None)
    if max_tickers:
        try:
            max_tickers = int(max_tickers)
            if "marcap" in listings.columns:
                listings = listings.sort_values("marcap", ascending=False).head(max_tickers).copy()
            else:
                listings = listings.head(max_tickers).copy()
        except Exception:
            pass
    _step(f"[2/6] 분석 대상: {len(listings)}개 종목", t0)

    # OHLCV
    buffer_days = int(config["data"].get("start_buffer_days", 90))
    start = asof - pd.Timedelta(days=buffer_days)
    end = asof

    ohlcv_map: Dict[str, pd.DataFrame] = {}
    uni = None
    try:
        _step("[3/6] 시장 전체 OHLCV 다운로드 중 (bulk)...", t0)
        panel = dl.get_market_ohlcv_panel(config["data"].get("market", "KOSPI"), start, end)
        panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
        panel = panel[panel["date"] <= asof].copy()
        _step(f"[3/6] OHLCV 로드 완료 ({len(panel):,}행, {panel['code'].nunique()}종목)", t0)

        # universe filter using panel
        _step("[4/6] 유니버스 필터링 중 (유동성/가격/데이터 품질)...", t0)
        ucfg = config["universe"]
        lookback = int(ucfg["liquidity_lookback_days"])
        min_price = float(ucfg["min_price"])
        min_hist = int(ucfg["min_history_days"])
        bottom_pct = float(ucfg["exclude_bottom_pct_by_trading_value"])
        max_missing = float(ucfg["max_missing_ratio"])

        panel = panel.sort_values(["code", "date"])
        g = panel.groupby("code", sort=False)
        hist_len = g["date"].count()
        eligible = hist_len[hist_len >= min_hist].index
        panel_e = panel[panel["code"].isin(eligible)].copy()
        if panel_e.empty:
            return pd.DataFrame()

        last = panel_e.groupby("code").tail(1).set_index("code")
        price_ok = last[last["close"] >= min_price].index
        panel_e = panel_e[panel_e["code"].isin(price_ok)].copy()
        if panel_e.empty:
            return pd.DataFrame()

        tail = panel_e.groupby("code").tail(lookback)
        missing_ratio = tail[["open", "high", "low", "close", "volume"]].isna().groupby(tail["code"]).mean().mean(axis=1)
        miss_ok = missing_ratio[missing_ratio <= max_missing].index
        tail = tail[tail["code"].isin(miss_ok)].copy()
        if tail.empty:
            return pd.DataFrame()

        avg_val = tail.groupby("code")["value"].mean()
        cutoff = avg_val.quantile(bottom_pct)
        uni_codes = sorted(set(avg_val[avg_val >= cutoff].index))

        uni = listings[listings["code"].isin(uni_codes)].copy()
        if uni.empty:
            uni = pd.DataFrame({"code": uni_codes, "name": "", "market": config["data"].get("market", "KOSPI")})

        for code, dfc in panel_e[panel_e["code"].isin(uni_codes)].groupby("code"):
            d = dfc.set_index("date")[["open", "high", "low", "close", "volume", "value"]].sort_index()
            ohlcv_map[str(code).zfill(6)] = d

        _step(f"[4/6] 유니버스 필터 완료: {len(uni_codes)}개 종목 통과", t0)

    except Exception as e:
        logger.warning(f"Bulk market panel 사용 불가; 종목별 다운로드로 전환. err={e}")
        from .universe import filter_universe

        def fetch_one(code: str): 
            return code, dl.get_ohlcv(code, start, end)

        codes = listings["code"].astype(str).tolist()
        max_workers = int(config.get("data", {}).get("max_workers", 8))
        per_ticker_timeout = int(config.get("data", {}).get("per_ticker_timeout_sec", 60))
        _step(f"[3/6] 종목별 OHLCV 다운로드 중 ({len(codes)}개, 병렬 {max_workers}스레드, 종목당 타임아웃 {per_ticker_timeout}s)...", t0)
        failed = 0
        timed_out = 0
        done = 0
        _prev_timeout = socket.getdefaulttimeout()
        socket.setdefaulttimeout(per_ticker_timeout)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(fetch_one, c): c for c in codes}
            for fut in as_completed(futs):
                c = futs[fut]
                try:
                    code, df = fut.result(timeout=per_ticker_timeout)
                    ohlcv_map[code] = df
                    done += 1
                    if done % 50 == 0:
                        _step(f"      {done}/{len(codes)}개 완료 (실패 {failed}, 타임아웃 {timed_out})...", t0)
                except TimeoutError:
                    timed_out += 1
                    print(f"      [TIMEOUT] 종목 {c} 응답 없음 ({per_ticker_timeout}s 초과) — 건너뜀", flush=True)
                    continue
                except Exception as exc:
                    failed += 1
                    logger.debug(f"      [FAIL] 종목 {c} 다운로드 실패: {exc}")
                    continue
        socket.setdefaulttimeout(_prev_timeout)
        _step(f"[3/6] 다운로드 완료: {done}개 성공, {failed}개 실패, {timed_out}개 타임아웃", t0)

        _step("[4/6] 유니버스 필터링 중...", t0)
        uni = filter_universe(listings, ohlcv_map, asof, config)
        if uni.empty:
            return pd.DataFrame()
        _step(f"[4/6] 유니버스 필터 완료: {len(uni)}개 종목 통과", t0)

    _step(f"[5/6] 피처 계산 중 (모멘텀/RSI/거래량급증 등, {len(uni)}개 종목)...", t0)
    feat = compute_feature_table(uni, ohlcv_map, asof, config)
    _step(f"[5/6] 피처 계산 완료: {len(feat)}개 종목, {len(feat.columns)}개 피처", t0)

    _step("[6/6] 스코어링 중 (모멘텀 45% / 플로우 35% / 브레이크아웃 15% / 리스크 5%)...", t0)
    scored = score_features(feat, config)
    if scored.empty:
        return scored

    top_k = int(config["recommendation"]["top_k"])
    out = scored.sort_values("total_score", ascending=False).head(top_k).copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    out.insert(1, "code", out.index.astype(str))
    out["comment"] = out.apply(build_comment, axis=1)
    out = out[
        [
            "rank",
            "code",
            "name",
            "total_score",
            "momentum_score",
            "flow_score",
            "breakout_score",
            "risk_score",
            "ret_3d",
            "ret_5d",
            "ret_10d",
            "avg_trading_value_5d",
            "avg_trading_value_20d",
            "comment",
        ]
    ]
    out.attrs["asof"] = str(asof.date())

    _step(f"[완료] 총 소요시간: {time.time()-t0:.1f}초", t0)
    print()
    return out


def save_recommendation(df: pd.DataFrame, asof: pd.Timestamp, config: dict) -> Tuple[Path, Optional[Path]]:
    root = get_project_root()
    out_dir = root / "outputs" / "recommendations"
    ensure_dirs(out_dir)
    csv_path = out_dir / f"recommendation_{asof.date()}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    meth_path = None
    md = methodology_markdown(config)
    meth_path = out_dir / f"methodology_{asof.date()}.md"
    meth_path.write_text(md, encoding="utf-8")
    return csv_path, meth_path
