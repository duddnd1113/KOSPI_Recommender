from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .utils import clip_by_percentile, percentile_rank


def _norm_series(s: pd.Series, config: dict, higher_is_better: bool = True) -> pd.Series:
    scfg = config["scoring"]
    low = float(scfg.get("clip_percentile_low", 0.01))
    high = float(scfg.get("clip_percentile_high", 0.99))
    s2 = clip_by_percentile(s.astype(float), low, high)
    method = scfg.get("normalization", "percentile")
    if method == "zscore":
        mu = s2.mean(skipna=True)
        sd = s2.std(skipna=True)
        z = (s2 - mu) / (sd if sd and np.isfinite(sd) and sd != 0 else 1.0)
        return percentile_rank(z, higher_is_better=higher_is_better)
    return percentile_rank(s2, higher_is_better=higher_is_better)


def score_features(feat: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Input: feature table indexed by code.
    Output: table with component scores and total_score.

    금요일 시가 → 목요일 종가 (4거래일 홀딩) 전략:
    - 모멘텀(초단기 1~2일 + RSI): 45%
    - 플로우(거래량 급증 + 거래대금): 35%
    - 브레이크아웃(5일/20일 신고가): 15%
    - 리스크(스파이크 페널티): 5%
    """
    if feat is None or feat.empty:
        return pd.DataFrame()

    scfg = config["scoring"]
    w = scfg["weights"]

    out = feat.copy()

    # ── 모멘텀 점수 ─────────────────────────────────────────────────
    # 금요일 시가→목요일 종가는 초단기 홀딩 → 1~2일 모멘텀이 핵심
    mc = scfg["momentum_components"]

    # 단기 수익률 (1일, 2일이 있으면 사용, 없으면 3일로 대체)
    s_ret1 = _norm_series(out["ret_1d"], config, True) if "ret_1d" in out.columns else pd.Series(0.5, index=out.index)
    s_ret2 = _norm_series(out.get("ret_2d", out["ret_3d"]), config, True)
    s_ret3 = _norm_series(out["ret_3d"], config, True)
    s_ret5 = _norm_series(out["ret_5d"], config, True)

    # RSI 기반 점수 (50~75 이상적, 과매수 페널티)
    s_rsi = _norm_series(out["rsi_score"], config, True) if "rsi_score" in out.columns else pd.Series(0.5, index=out.index)

    # 종가 위치 (당일 가격 범위 내 종가 위치 → 매수세 강도)
    s_close_pos = _norm_series(out["close_position"], config, True) if "close_position" in out.columns else pd.Series(0.5, index=out.index)

    s_prox = _norm_series(out["high_20_proximity"], config, True)
    s_ma = _norm_series(out["ma5_over_ma20"], config, True)

    out["momentum_score"] = (
        mc.get("ret_1d", 0.25) * s_ret1
        + mc.get("ret_2d", 0.20) * s_ret2
        + mc.get("ret_3d", 0.15) * s_ret3
        + mc.get("ret_5d", 0.15) * s_ret5
        + mc.get("rsi_score", 0.15) * s_rsi
        + mc.get("close_position", 0.10) * s_close_pos
    )

    # ── 플로우 점수 ─────────────────────────────────────────────────
    # 거래량/거래대금 급증 = 기관/외국인 매수 신호
    fc = scfg["flow_components"]

    # 거래량 급증 (오늘 거래량 / 20일 평균) → 핵심 신호
    s_vol_surge = _norm_series(out["volume_surge"], config, True) if "volume_surge" in out.columns else pd.Series(0.5, index=out.index)
    s_valratio = _norm_series(out["value_ratio_5_20"], config, True)
    s_volratio = _norm_series(out["volume_ratio_5_20"], config, True)
    s_valchg = _norm_series(out["value_change_1d"], config, True)

    out["flow_score"] = (
        fc.get("volume_surge", 0.40) * s_vol_surge
        + fc.get("value_ratio_5_20", 0.30) * s_valratio
        + fc.get("volume_ratio_5_20", 0.20) * s_volratio
        + fc.get("value_change_1d", 0.10) * s_valchg
    )

    # ── 브레이크아웃 점수 ────────────────────────────────────────────
    # 5일 신고가 + 20일 신고가 돌파 여부
    bc = scfg["breakout_components"]
    s_break = _norm_series(out["high_20_breakout"], config, True)
    s_prox5 = _norm_series(out["high_5_proximity"], config, True) if "high_5_proximity" in out.columns else s_prox
    s_atr = _norm_series(out["atr_percent"], config, True)
    s_volexp = _norm_series(out["vol_expand"], config, True)

    out["breakout_score"] = (
        bc.get("high_20_breakout", 0.30) * s_break
        + bc.get("high_5_proximity", 0.30) * s_prox5
        + bc.get("atr_percent", 0.20) * s_atr
        + bc.get("vol_expand", 0.20) * s_volexp
    )

    # ── 리스크 점수 ──────────────────────────────────────────────────
    # 직전 급등 후 되돌림 리스크만 체크 (contest는 수익 극대화가 목적)
    risk_raw = out["risk_score_raw"] if "risk_score_raw" in out.columns else 1.0 - out.get("spike_penalty", 0.0)
    out["risk_score"] = _norm_series(risk_raw, config, True)

    # ── 총점 ─────────────────────────────────────────────────────────
    out["total_score"] = (
        float(w["momentum"]) * out["momentum_score"]
        + float(w["flow"]) * out["flow_score"]
        + float(w["breakout"]) * out["breakout_score"]
        + float(w["risk"]) * out["risk_score"]
    )

    return out
