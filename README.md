# KOSPI Weekly Recommender (Fri Open → Next Thu Close)

## 목적
- **KOSPI 전체 종목**을 대상으로, 매주 **목요일 장 마감 이후(as-of)** 기준으로 다음 1주일(금요일 시가 매수 ~ 다음 주 목요일 종가 매도) 단기 수익률이 높을 가능성이 있는 종목을 **자동 추천(Top 3)** 합니다.
- 전통 가치투자보다 **모멘텀/거래활력/돌파/변동성 중심의 단기 트레이딩** 아이디어를 구현합니다.

## 핵심 아이디어 (1차 버전)
- **목요일 장마감(as-of date)**까지의 데이터만 사용해 종목별 feature를 계산(look-ahead 방지)
- feature를 **percentile rank**로 정규화해 종목 간 비교 가능한 점수로 변환(극단값에 robust)
- 최종 점수:
  - `total_score = 0.40*momentum + 0.30*flow + 0.20*breakout + 0.10*risk`
- 추천은 `total_score` 상위 3종목을 출력하고, 점수 구성/주요 지표와 함께 한 줄 코멘트를 생성합니다.

## 데이터 소스
- 기본: `FinanceDataReader`, `pykrx`, `pandas`, `numpy`
- 1차 버전은 안정성을 위해 **OHLCV(일봉)** 기반으로 동작하며,
  - 외국인/기관 수급은 **추후 쉽게 붙일 수 있도록 모듈 구조만 확장 가능**하게 설계합니다.

## 설치
```bash
cd KOSPI_Weekly_Recommender
pip install -r requirements.txt
```

## 실행

### 1) 특정 날짜 기준 추천 (기본: 가장 최근 영업일로 보정)
```bash
python main_recommend.py --date 2026-03-19
```

### 2) 주간 백테스트
```bash
python main_backtest.py --start 2024-01-01 --end 2026-03-19
```

## 폴더 구조
```
KOSPI_Weekly_Recommender/
  config/strategy_config.yaml
  data/
    raw/          # 다운로드 캐시(종목별 OHLCV 등)
    processed/    # 피처/스코어 등 중간 산출물 캐시(옵션)
  outputs/
    recommendations/  # 추천 결과 CSV/TXT
    backtests/         # 백테스트 결과 CSV
    figures/           # 누적수익률 그래프 등
  src/
    data_loader.py
    universe.py
    features.py
    scoring.py
    recommender.py
    backtester.py
    utils.py
    report.py
  main_recommend.py
  main_backtest.py
  requirements.txt
  README.md
```

## 한계점 (1차 버전)
- 뉴스/공시/이벤트를 반영하지 않습니다(구조만 확장 가능).
- 수급(외국인/기관) 데이터는 환경에 따라 수집이 불안정할 수 있어 기본 점수는 거래활력(거래대금/거래량)으로 대체합니다.
- 과최적화 방지를 위해 간단한 rule 기반 점수화로 시작합니다.

## 향후 개선 방향
- **뉴스/공시 스코어** 추가(키워드/감성/이상반응 기반)
- **외국인/기관 수급** 정교화(순매수, 누적, 가속도)
- **머신러닝**(랭킹/분류) 도입: feature set 확장 후 walk-forward 검증

