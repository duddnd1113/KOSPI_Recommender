from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def build_comment(row: pd.Series) -> str:
    parts: List[str] = []

    # 단기 모멘텀 (1일, 2일 우선)
    r1 = row.get("ret_1d", np.nan)
    r2 = row.get("ret_2d", np.nan)
    r5 = row.get("ret_5d", np.nan)
    if np.isfinite(r1):
        parts.append(f"1일 수익률 {r1*100:.1f}%")
    if np.isfinite(r2):
        parts.append(f"2일 수익률 {r2*100:.1f}%")
    elif np.isfinite(r5):
        parts.append(f"5일 수익률 {r5*100:.1f}%")

    # 거래량 급증
    vs = row.get("volume_surge", np.nan)
    if np.isfinite(vs) and vs > 1.2:
        parts.append(f"거래량급증 {vs:.1f}x")

    # Flow
    vr = row.get("value_ratio_5_20", np.nan)
    if np.isfinite(vr):
        parts.append(f"거래대금(5/20) {vr:.2f}x")

    # Breakout
    br = row.get("high_20_breakout", np.nan)
    if br == 1.0:
        parts.append("20일 고점 돌파")
    else:
        prox = row.get("high_20_proximity", np.nan)
        if np.isfinite(prox):
            parts.append(f"20일 고점 근접({prox*100:.1f}%)")

    # RSI
    rsi = row.get("rsi", np.nan)
    if np.isfinite(rsi):
        parts.append(f"RSI {rsi:.0f}")

    # Risk
    sp = row.get("spike_penalty", np.nan)
    if np.isfinite(sp) and sp > 0.0:
        parts.append("단기 급등 리스크(감점)")

    return " / ".join(parts[:5])  # 최대 5개


def methodology_markdown(config: dict) -> str:
    w = config["scoring"]["weights"]
    mc = config["scoring"]["momentum_components"]
    fc = config["scoring"]["flow_components"]
    bc = config["scoring"]["breakout_components"]
    return "\n".join(
        [
            "# 방법론 요약",
            "",
            "## 거래 가정 (금요일 시가 -> 목요일 종가 전략)",
            "- 선정: 목요일 장 마감(as-of) 기준",
            "- 매수: 다음 영업일(금요일) 시가",
            "- 매도: 다음 주 목요일 종가 (~4거래일 홀딩)",
            "",
            "## 유니버스",
            "- KOSPI 전체 종목에서 비유동/저가/데이터 부족 종목 제외",
            "- 최근 20일 평균 거래대금 하위 20% 제외",
            "",
            "## 점수 체계",
            f"- total = {w['momentum']:.2f}*momentum + {w['flow']:.2f}*flow + {w['breakout']:.2f}*breakout + {w['risk']:.2f}*risk",
            "- 모든 세부 지표는 percentile rank(0~1)로 정규화",
            "",
            "### Momentum (4거래일 홀딩 최적화)",
            f"- 1일 수익률 (가중치 {mc.get('ret_1d', 0.25):.0%}) — 직전 하루 모멘텀, 가장 중요",
            f"- 2일 수익률 (가중치 {mc.get('ret_2d', 0.20):.0%})",
            f"- 3일 수익률 (가중치 {mc.get('ret_3d', 0.15):.0%})",
            f"- 5일 수익률 (가중치 {mc.get('ret_5d', 0.15):.0%})",
            f"- RSI (가중치 {mc.get('rsi_score', 0.15):.0%}) — 50~75 이상적, >80 과매수 페널티",
            f"- 당일 종가 위치 (가중치 {mc.get('close_position', 0.10):.0%}) — 고가 마감일수록 매수세 강함",
            "",
            "### Flow / Activity (기관 매수 신호)",
            f"- 거래량 급증 (가중치 {fc.get('volume_surge', 0.40):.0%}) — 오늘 거래량 / 20일 평균",
            f"- 거래대금 5/20일 비율 (가중치 {fc.get('value_ratio_5_20', 0.30):.0%})",
            f"- 거래량 5/20일 비율 (가중치 {fc.get('volume_ratio_5_20', 0.20):.0%})",
            f"- 거래대금 1일 변화율 (가중치 {fc.get('value_change_1d', 0.10):.0%})",
            "",
            "### Breakout / Volatility",
            f"- 20일 고점 돌파 여부 (가중치 {bc.get('high_20_breakout', 0.30):.0%})",
            f"- 5일 신고가 근접도 (가중치 {bc.get('high_5_proximity', 0.30):.0%})",
            f"- ATR(변동폭) / 종가 (가중치 {bc.get('atr_percent', 0.20):.0%})",
            f"- 단기 변동성 확대 (가중치 {bc.get('vol_expand', 0.20):.0%})",
            "",
            "### Risk adjustment",
            "- 1일/3일 과도 급등 구간 penalty 감점 (contest 특성상 가중치 최소화)",
            "",
            "## 한계/주의",
            "- 뉴스/공시 이벤트 미반영",
            "- 수급(외국인/기관 실데이터) 미반영 — 거래량 급증으로 간접 추정",
            "- 단기 트레이딩 특성상 슬리피지/갭 리스크가 큼",
        ]
    )

