"""
검증_01_data_overview.py — PPT p.9~10 (데이터 파이프라인 · 전처리①) 수치 검증
=========================================================================

[검증하는 PPT 수치]
- p.9  : 장비 20대 · 4초 원천 기록 → 10분 판단 시점
- p.10 : 중복 제거 후 82,183,970행 / 식각(셔터=1) 61.0% / 30분 이상 공백 36,380회 · 최장 264.6h
         10분 판단 시점 1,261,702행 = 최신 기록 724,823행(57.4%) + 기록 공백 536,879행(42.6%)
         테스트 377,421행 중 최신 기록 210,114행

[이 스크립트로 검증할 수 없는 것 → 원본 CSV 필요]
- 원천 82,189,440행, 완전 중복 5,470행 (세그먼트는 이미 중복이 제거된 뒤 만들어짐)
- 결측: 공정 단계 616행 · 셔터 1,166행 (세그먼트를 만들 때 결측이 채워짐)

[실행]  analysis 폴더 안에서:  python 검증_01_data_overview.py
        (검증_05_convert_raw.py를 먼저 실행하면 세그먼트 파일 없이 4초 원본으로 정확히 계산)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

# ---------------------------------------------------------------------------
# 1. 4초 행 수 · 식각 비율 · 기록 공백
#    세그먼트 한 행에 n_rows개의 4초 행이 묶여 있으므로, 행 수는 n_rows의 합으로 센다.
# ---------------------------------------------------------------------------
total_rows = etch_rows = 0
gap_count = 0
max_gap_sec = 0.0
if c.raw_available():
    # 4초 원본(05가 만든 interim)이 있으면 행 간격으로 정확히 센다 → 세그먼트 파일이 없어도 됨
    gap_note = "4초 원본 행 간격"
    for tool in sorted(Path(p).stem for p in c.glob.glob(str(c.INTERIM_DIR / "[0-9][0-9]M0[12].parquet"))):
        t = c.load_raw_tool(tool, ["time"])["time"].to_numpy(float)
        total_rows += len(t)
        g = np.diff(t)
        # 기록 공백: 바로 앞 행과 30분 이상 떨어져 있으면 1회
        gap_count += int((g >= c.GAP_EVENT_MINUTES * 60).sum())
        max_gap_sec = max(max_gap_sec, float(g.max()))
else:
    # 세그먼트만 있을 때 (근사)
    # 세그먼트 한 행에 n_rows개의 4초 행이 묶여 있으므로, 행 수는 n_rows의 합으로 센다.
    gap_note = "근사: 구간 내부 공백 누락"
    for tool, path in c.list_segment_files().items():
        seg = c.load_segments(path)
        total_rows += int(seg["n_rows"].sum())
        # 식각 비율: 셔터=1 행 수 / 전체 행 수 → "실제 깎는 중"인 기록이 얼마나 되는가 (p.14 '61.0%')
        etch_rows += int(seg.loc[seg["shutter"] == 1, "n_rows"].sum())
        # 기록 공백: 앞 구간이 끝난 시각 → 다음 구간이 시작한 시각 사이가 30분 이상이면 1회
        # (주의) 구간 '안'에 숨어 있는 공백은 셀 수 없어서 실제보다 조금 적게 나온다.
        gaps = seg["time_start"].to_numpy()[1:] - seg["time_end"].to_numpy()[:-1]
        gap_count += int((gaps >= c.GAP_EVENT_MINUTES * 60).sum())
        max_gap_sec = max(max_gap_sec, float(gaps.max()))

# ---------------------------------------------------------------------------
# 2. 10분 판단 시점 (common.build_all이 data.py 정의대로 생성)
# ---------------------------------------------------------------------------
events, cps, info = c.build_all()
if c.raw_available():
    etch_rows = int(info["etch_rows"].sum())        # 원본 셔터 컬럼으로 센 정확한 식각 행 수
n_cp = len(cps)
n_fresh = int(cps["is_fresh"].sum())
test = cps[cps["is_test"]]

APPROX = "" if c.raw_available() else "근사"
rows = [
    ("p.10", "중복 제거 후 4초 행 수", 82_183_970, total_rows, 0, ""),
    ("p.14", "식각(셔터=1) 비율 %", 61.0, round(etch_rows / total_rows * 100, 1), 0.05, f"식각 {etch_rows:,}행 (노트북 기록 50,132,320행)"),
    ("p.10", "30분 이상 기록 공백 (회)", 36_380, gap_count, 0, gap_note),
    ("p.10", "최장 공백 (h)", 264.6, round(max_gap_sec / 3600, 1), 0.05, ""),
    ("p.10", "10분 판단 시점 (행)", 1_261_702, n_cp, 0, "격자 정의 = data.py"),
    ("p.10", "최신 기록(fresh) (행)", 724_823, n_fresh, 0, APPROX or "4초 원본"),
    ("p.10", "최신 기록 비율 %", 57.4, round(n_fresh / n_cp * 100, 1), 0.05, APPROX),
    ("p.10", "기록 공백(판단 보류) (행)", 536_879, n_cp - n_fresh, 0, APPROX),
    ("p.10", "테스트 판단 시점 (행)", 377_421, len(test), 0, "장비별 기간 70~100%"),
    ("p.10", "테스트 중 최신 기록 (행)", 210_114, int(test["is_fresh"].sum()), 0, APPROX),
]
c.report("01. 데이터 개요 · 전처리① (p.9~10, p.14)", rows)

print("""
[읽는 법]
- '근사' 표시 항목은 차이가 0.01% 수준이면 정의가 같다고 봐도 됩니다.
  세그먼트 안의 4초 행 시각을 고르게 펼쳐 복원했기 때문에 생기는 오차입니다.
- 원천 82,189,440행 · 중복 5,470행 · 결측 616/1,166행은 원본 CSV 스크립트에서 검증합니다.
""")
