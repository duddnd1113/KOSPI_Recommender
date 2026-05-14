from __future__ import annotations

import argparse
import sys

import pandas as pd

# Windows 터미널 한글 깨짐 방지: stdout/stderr를 utf-8로 강제 설정
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

from src.recommender import recommend, save_recommendation
from src.utils import load_config, parse_date


def main() -> int:
    p = argparse.ArgumentParser(description="KOSPI 주간 추천 (금요일 시가 → 목요일 종가 전략)")
    p.add_argument("--date", type=str, required=False, help="기준일 (기본값: 오늘)")
    args = p.parse_args()

    print("=" * 60)
    print("  KOSPI 주간 추천 시스템")
    print("  전략: 금요일 시가 매수 -> 목요일 종가 매도")
    print("=" * 60)

    config = load_config()
    asof = parse_date(args.date) if args.date else pd.Timestamp.today().normalize()
    print(f"  분석 기준일: {asof.date()}")
    print(f"  추천 종목 수: {config['recommendation']['top_k']}개")
    print("=" * 60)
    print()

    df = recommend(asof, config)
    if df.empty:
        print("추천 종목 없음 (유니버스 공백 또는 데이터 수집 실패)")
        return 1

    asof_used = pd.Timestamp(df.attrs.get("asof", str(asof.date())))
    csv_path, meth_path = save_recommendation(df, asof_used, config)

    print("=" * 60)
    print("  최종 추천 종목")
    print("=" * 60)
    print(df[["rank", "code", "name", "total_score", "momentum_score", "flow_score", "ret_3d", "ret_5d", "comment"]].to_string(index=False))
    print()
    print(f"저장 경로: {csv_path}")
    if meth_path:
        print(f"방법론:   {meth_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
