from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def _true_range(df: pd.DataFrame) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr


def _rsi(close: pd.Series, window: int = 14) -> float:
    """RSI. 50~70 = 상승추세, >80 = 과매수, <30 = 과매도."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window, min_periods=window).mean()
    avg_loss = loss.rolling(window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return float(val) if np.isfinite(val) else np.nan


def compute_features_for_symbol(df: pd.DataFrame, asof: pd.Timestamp, config: dict) -> Dict[str, float]:
    """
    Compute features using data up to `asof` only (no look-ahead).

    금요일 시가 → 목요일 종가 (~4거래일 홀딩) 최적화:
    - 초단기 모멘텀(1~2일) 강조
    - 거래량 급증 (기관 매수 신호)
    - RSI (모멘텀 상태 파악)
    - 종가 위치 (당일 고가 대비 종가 비율 → 매수세 강도)
    """
    fcfg = config["features"]
    df = df.loc[:asof].copy()
    if df.empty:
        return {}

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)
    volume = df["volume"].astype(float)
    value = df["value"].astype(float) if "value" in df.columns else close * volume

    out: Dict[str, float] = {}

    # ── 수익률 (단기 강조) ──────────────────────────────────────────
    for w in fcfg["returns_windows"]:
        w = int(w)
        ret = close.pct_change(w).iloc[-1]
        out[f"ret_{w}d"] = float(ret) if np.isfinite(ret) else np.nan

    # ── RSI ─────────────────────────────────────────────────────────
    rsi_window = int(fcfg.get("rsi_window", 14))
    rsi_val = _rsi(close, rsi_window)
    out["rsi"] = rsi_val
    # RSI 점수: 50~75 구간이 이상적 (상승 추세, 과매수 아님)
    # 0~50: 하락/약세, 50~75: 상승, 75~100: 과매수 페널티
    if np.isfinite(rsi_val):
        if rsi_val <= 50:
            out["rsi_score"] = rsi_val / 50.0 * 0.5        # 0 ~ 0.5
        elif rsi_val <= 75:
            out["rsi_score"] = 0.5 + (rsi_val - 50) / 25.0 * 0.5  # 0.5 ~ 1.0
        else:
            # 과매수: 75 이상부터 감점
            out["rsi_score"] = max(0.0, 1.0 - (rsi_val - 75) / 25.0)
    else:
        out["rsi_score"] = np.nan

    # ── 종가 위치 (당일 고가 대비 종가) ────────────────────────────
    # close/high 비율: 1.0 = 고가 마감(매수세 압도), 0.5 = 중간
    # 강한 매수세 신호 → 다음 거래일 갭업/상승 지속 확률 높음
    if len(close) > 0 and len(high) > 0:
        last_close = float(close.iloc[-1])
        last_high = float(high.iloc[-1])
        last_low = float(low.iloc[-1])
        day_range = last_high - last_low
        out["close_vs_high"] = float(last_close / last_high) if (np.isfinite(last_high) and last_high != 0) else np.nan
        # 당일 범위 내 종가 위치 (0=저가마감, 1=고가마감)
        out["close_position"] = float((last_close - last_low) / day_range) if (np.isfinite(day_range) and day_range > 0) else np.nan
    else:
        out["close_vs_high"] = np.nan
        out["close_position"] = np.nan

    # ── 거래량 급증 ──────────────────────────────────────────────────
    # 오늘 거래량 / 20일 평균 거래량: 기관/외국인 매수 포착
    v_avg20 = volume.rolling(20).mean()
    v_today = float(volume.iloc[-1]) if len(volume) > 0 else np.nan
    v_avg20_val = float(v_avg20.iloc[-1]) if len(v_avg20) > 0 else np.nan
    out["volume_surge"] = float(v_today / v_avg20_val) if (np.isfinite(v_today) and np.isfinite(v_avg20_val) and v_avg20_val > 0) else np.nan

    # ── breakout / proximity ────────────────────────────────────────
    bw = int(fcfg["breakout_window"])
    rolling_high = high.rolling(bw).max()
    last_close_val = float(close.iloc[-1])
    last_rhigh = float(rolling_high.iloc[-1]) if np.isfinite(rolling_high.iloc[-1]) else np.nan
    out["high_20_breakout"] = float(last_close_val >= last_rhigh) if np.isfinite(last_rhigh) else np.nan
    out["high_20_proximity"] = float(last_close_val / last_rhigh) if (np.isfinite(last_rhigh) and last_rhigh != 0) else np.nan

    # 5일 신고가 근접 (단기 브레이크아웃)
    rolling_high5 = high.rolling(5).max()
    last_rhigh5 = float(rolling_high5.iloc[-1]) if len(rolling_high5) > 0 and np.isfinite(rolling_high5.iloc[-1]) else np.nan
    out["high_5_proximity"] = float(last_close_val / last_rhigh5) if (np.isfinite(last_rhigh5) and last_rhigh5 != 0) else np.nan

    # ── 이동평균 ─────────────────────────────────────────────────────
    ma_fast = int(fcfg["ma_fast"])
    ma_slow = int(fcfg["ma_slow"])
    ma5 = close.rolling(ma_fast).mean().iloc[-1]
    ma20 = close.rolling(ma_slow).mean().iloc[-1]
    out["ma5_over_ma20"] = float(ma5 > ma20) if (np.isfinite(ma5) and np.isfinite(ma20)) else np.nan
    out["ma_ratio_5_20"] = float(ma5 / ma20) if (np.isfinite(ma5) and np.isfinite(ma20) and ma20 != 0) else np.nan

    # ── flow / activity ──────────────────────────────────────────────
    v5 = volume.rolling(5).mean().iloc[-1]
    v20 = volume.rolling(20).mean().iloc[-1]
    out["volume_ratio_5_20"] = float(v5 / v20) if (np.isfinite(v5) and np.isfinite(v20) and v20 != 0) else np.nan

    val5 = value.rolling(5).mean().iloc[-1]
    val20 = value.rolling(20).mean().iloc[-1]
    out["avg_trading_value_5d"] = float(val5) if np.isfinite(val5) else np.nan
    out["avg_trading_value_20d"] = float(val20) if np.isfinite(val20) else np.nan
    out["value_ratio_5_20"] = float(val5 / val20) if (np.isfinite(val5) and np.isfinite(val20) and val20 != 0) else np.nan

    val_chg_1d = value.pct_change(1).iloc[-1]
    out["value_change_1d"] = float(val_chg_1d) if np.isfinite(val_chg_1d) else np.nan

    # ── 변동성 / ATR ─────────────────────────────────────────────────
    atr_w = int(fcfg["atr_window"])
    tr = _true_range(df)
    atr = tr.rolling(atr_w).mean().iloc[-1]
    out["atr_percent"] = float(atr / last_close_val) if (np.isfinite(atr) and np.isfinite(last_close_val) and last_close_val != 0) else np.nan

    vol_w = int(fcfg["volatility_window"])
    vol20 = close.pct_change().rolling(vol_w).std().iloc[-1]
    vol5 = close.pct_change().rolling(5).std().iloc[-1]
    out["volatility_20d"] = float(vol20) if np.isfinite(vol20) else np.nan
    out["vol_expand"] = float(vol5 / vol20) if (np.isfinite(vol5) and np.isfinite(vol20) and vol20 != 0) else np.nan

    # ── 스파이크 페널티 (직전 급등 후 되돌림 리스크) ───────────────
    ret_1d = close.pct_change(1).iloc[-1]
    ret_3d = close.pct_change(3).iloc[-1]
    out["ret_1d"] = float(ret_1d) if np.isfinite(ret_1d) else np.nan
    out["ret_3d"] = out.get("ret_3d", float(ret_3d) if np.isfinite(ret_3d) else np.nan)

    thr1 = float(fcfg["spike_ret_1d_threshold"])
    thr3 = float(fcfg["spike_ret_3d_threshold"])
    p1 = 0.0
    if np.isfinite(ret_1d) and ret_1d > thr1:
        p1 = min(1.0, (ret_1d - thr1) / max(1e-9, thr1))
    p3 = 0.0
    if np.isfinite(ret_3d) and ret_3d > thr3:
        p3 = min(1.0, (ret_3d - thr3) / max(1e-9, thr3))
    spike_penalty = min(1.0, 0.7 * p1 + 0.3 * p3)
    out["spike_penalty"] = float(spike_penalty)
    out["risk_score_raw"] = float(1.0 - spike_penalty)

    return out


def compute_feature_table(
    universe: pd.DataFrame,
    ohlcv_map: Dict[str, pd.DataFrame],
    asof: pd.Timestamp,
    config: dict,
) -> pd.DataFrame:
    rows = []
    for _, r in universe.iterrows():
        code = str(r["code"]).zfill(6)
        df = ohlcv_map.get(code)
        if df is None or df.empty:
            continue
        feats = compute_features_for_symbol(df, asof, config)
        if not feats:
            continue
        feats["code"] = code
        feats["name"] = r.get("name", "")
        rows.append(feats)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("code")
