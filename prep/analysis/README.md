# PPT 데이터분석 수치 검증 코드 (`analysis/`)

중간발표 PPT의 데이터분석 수치를 **원천 데이터에서 다시 계산해 증명**하는 스크립트 모음입니다.
각 스크립트는 실행하면 마지막에 `PPT | 계산 | 판정` 표를 출력합니다.

## 1. 준비

```
analysis/
├── README.md               ← 지금 이 문서
├── common.py               ← 공통 정의 (고장 병합·초발·10분 격자·fresh·테스트 분할)
├── 01_data_overview.py     ← p.9~10, p.14
├── 02_fault_events.py      ← p.5, p.18, p.23~24, 부록 p.51~52
├── 03_h3_fault_types.py    ← p.19, p.24
├── 04_h4_recurrence.py     ← p.20~22, p.5
├── 05_convert_raw.py       ← 원본 CSV → parquet 변환 (한 번만) + p.10 원천 행·중복·결측
├── 06_sensor_stats.py      ← p.10, p.11 스파이크, p.14 가설1, p.15 상관
├── 07_h2_precursor.py      ← p.16 6.13배·p=.120, p.18 Holm
├── 08_model_check.py       ← p.33, p.36, p.62 모델 성능 대조
├── METHODS.md              ← 추정 항목의 방법 결정 근거 · 발표 Q&A
├── results.txt             ← 최종 실행 결과 전체
└── data/
    ├── segments/           ← 세그먼트 parquet 20개 (M01_01.parquet ~ M02_10.parquet)
    ├── train_faults/       ← 고장 CSV 20개 (01_M01_train_fault_data.csv ~ ...)
    ├── raw/                ← 원본 CSV 20개 (01_M01_DC_train.csv ~ ...)  ※ 05에서만 사용
    ├── interim/            ← 05가 만드는 4초 원본 parquet (= 모델 입력 형식)
    └── preprocessors/      ← wafers_model_v1.zip 안의 preprocessors/*.json 3개 (07에서 사용)
```

**4초 원본이 20대 모두 `data/interim/`에 있으면 01~04도 자동으로 원본을 써서 근사(≈) 없이 계산합니다.**

데이터 위치가 다르면 환경변수로 지정합니다 (PowerShell):

```powershell
$env:WAFERS_SEG_DIR   = "D:\wafers\segments"
$env:WAFERS_FAULT_DIR = "D:\phm_data_challenge_2018\train\train_faults"
$env:WAFERS_RAW_DIR   = "D:\phm_data_challenge_2018\train"
$env:WAFERS_INTERIM_DIR = "D:\wafers\interim"      # 05의 출력 위치 (여유 공간 약 5GB 필요)
```

## 2. 실행 순서

```powershell
cd analysis
python 01_data_overview.py     # 첫 실행 때 analysis_cache/ 생성 (약 20초)
python 02_fault_events.py
python 03_h3_fault_types.py
python 04_h4_recurrence.py

# 원본 CSV가 있을 때
python 05_convert_raw.py       # 가장 오래 걸림. 끊겨도 다시 실행하면 이어서 진행
python 06_sensor_stats.py
python 07_h2_precursor.py
python 01_data_overview.py     # 원본으로 다시 계산 → ≈ 항목이 정확한 값으로 바뀜
```

`common.py` 정의를 고친 뒤에는 `analysis_cache/` 폴더를 지우고 다시 실행하세요.

필요 패키지: `pandas`, `numpy`, `scipy`, `pyarrow`

## 3. 공부 순서 추천

1. **`common.py`부터 읽기.** 모든 수치는 "고장을 어떻게 묶는가"와 "10분 판단 시점을 어떻게 만드는가"에서 출발합니다.
   - `merge_fault_records()`: 기록 1,211행 → 사건 966건이 되는 과정
   - `mark_onset()`: 초발 563 / 재발 403을 가르는 기준
   - `build_checkpoints()`: 1,261,702개 판단 시점과 fresh(최근 30분 내 식각) 판정
2. **`02_fault_events.py`**: 같은 고장 데이터인데 왜 1,091건(부록)과 966건(본문) 두 숫자가 있는지
3. **`04_h4_recurrence.py`**: 28.3%(p.20)와 66.5%(p.21)가 어떻게 다른 지표인지. Q&A에서 자주 나오는 질문입니다.
4. **`03_h3_fault_types.py`**: 고압을 경보 모델에서 분리한 근거

## 4. 최종 검증 결과 (2026-12-07, 4초 원본 20대 + 모델 zip)

전체 출력은 `results.txt`에 있습니다. **✅ 88개 · ❌ 1개 · ➖ 참고 13개**

| 슬라이드 | 항목 | PPT | 계산 | 판정 |
|---|---|---|---|---|
| p.9 | 18피처 = 고장 이력 8 + 센서·정비 10 | | 저장소 `config.py` D0_FEATURES와 동일 | ✅ |
| p.10 | 원천 82,189,440 → 중복 5,470 → 82,183,970 | | 동일 | ✅ |
| p.10 | 결측: 센서 16개 0 · 공정 단계 616 · 셔터 1,166 (0.0014%) | | 동일 | ✅ |
| p.10 | 공백 36,380회 · 최장 264.6h | | 동일 | ✅ |
| p.10 | 판단 시점 1,261,702 = 최신 724,823 + 공백 536,879 · 테스트 377,421 (최신 210,114) | | 동일 | ✅ |
| p.11 | 왜곡 배수 59.8 · 22.1 · 12.8 · 11.5 · 8.4 · 스파이크 14대 | | 동일 | ✅ |
| p.14 | 식각 61.0% · 가설 1 20/20대 · H 중앙값 8,585.8 · η² 0.175 (0.04~0.83) | | 동일 | ✅ |
| p.15 | Spearman 0.61~0.92 · 유량·PBN 0.64 · 카운터 0.45~0.47 | | 0.61~0.92 · 0.63 · 0.45~0.47 | ✅ |
| p.16 | 유량 이탈 6.13배 | 6.13 | **4.44** | ❌ 정의에 따라 4~8배 |
| p.16 | 결론: 행 기준 상승 · 장비 동일가중 미확정 (p=.120) | | 상승 · 미확정 (p=0.305) | ✅ |
| p.18 | 사건 966 = 초발 563 + 재발 403 · Holm 후 공통 분리 시작 없음 | | 동일 | ✅ |
| p.19·24 | 고압 36.4% (28/77) · 저압 95.2% · 누출 86.2% · 누출 90건 | | 동일 | ✅ |
| p.20 | 28.3% vs 3.3% (8.5배) | | 동일 | ✅ |
| p.21 | KM 945개 · 41.5% · 66.5% · 79.3% | | 동일 | ✅ |
| p.17·22 | 리셋 17회 · 관측 사건 422 · 발생률 6개 · 초기/후반 0.91 · 확정 불가 | | 동일 | ✅ |
| p.23 | 03M02 328 (34.0%) · 상위 5대 · 1,000h당 58.3 · 재발 59.1% | | 동일 | ✅ |
| p.51~52 | 장비 20대 × 유형별 고장 수 | | 60칸 동일 | ✅ |
| p.33 | F2 0.629 / 0.534 · 재현율 70.3% (123/175) · 미탐 52 · 헛경보 1.07 · PR-AUC 0.244 | | 동일 | ✅ |
| p.36·62 | 초발 미탐 48 · 경보 431 | | 동일 | ✅ |

### 숫자로 검증하지 않은 것 (저장소에 코드가 없음 → 방법만 추정)
- p.19 유형별 미탐률 · p.33 기준점 비교 · p.33·61 미탐 검정 · p.28 14차례 비교 · p.34·60 하이퍼파라미터 탐색
- 추정한 기법과 코드 구조는 `METHODS.md` 부록에 있습니다.
- p.19는 합계(157 + 18 = 175, 42 + 10 = 52)가 08 검증 결과와 맞는 것까지 확인했습니다.

정의를 어떻게 정했는지는 `METHODS.md`를 보세요.

## 5. 원본 CSV 스크립트 (05~07) 정의 확실성

| 슬라이드 | 수치 | 정의 확실성 |
|---|---|---|
| p.10 | 원천 행·중복·결측 | 확실 |
| p.11 | 왜곡 배수 · 스파이크 14대 | 확실 (역추적) |
| p.14 | 가설 1 | 확실 (구 노트북 코드·시드 그대로) |
| p.15 | Spearman | 근사 (표본 시드 미상, ±0.01) |
| p.16 | 6.13배 | **재현 안 됨** (정의에 따라 4~8배) |
| p.16 | 장비 동일가중 p | 추정 (결론만 일치) |
| p.18 | Holm · 정상 창 | 추정 (결론만 일치, 정상 창 337개 vs PPT 474) |

## 6. 모델 성능 (p.33~36, p.62) 확인 방법

`05`가 만든 `data/interim/` 폴더가 저장소 모델 입력(interim) 형식과 같습니다. 03M02로 시험했을 때 판단 시점이 65,745개로, `common.py` 결과와 정확히 같았습니다.

```powershell
cd wafers-core
$env:WAFERS_MODELS_DIR = "D:\wafers\wafers_model_v1"
$env:WAFERS_PREPROCESSORS_DIR = "D:\wafers\wafers_model_v1\preprocessors"
python ml/scripts/02_evaluate.py --interim-dir D:\wafers\interim --with-ci --out-json outputs/eval_summary.json
```
대조할 PPT 값: 통합 F2 0.629 (19대 0.534) · 재현율 70.3% (123/175) · 미탐 52건 · 헛경보 1.07회/주 · PR-AUC 0.244
