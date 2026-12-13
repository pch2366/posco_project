"""
02_fault_events.py — 고장 기록·사건 수치 검증 (PPT p.5, p.18, p.23~24, 부록 p.51~52)
===================================================================================

[검증하는 PPT 수치]
- p.5   : 냉각 고장 966건 / 고장의 34%가 장비 1대에 집중
- p.18  : 사건 966건 = 초발 563 + 재발 403
- p.23  : 03M02 328건(34.0%) · 09M01 136 · 08M01 100 · 03M01 65 · 01M02 57 · 나머지 15대 280
          03M02 관측 1,000h당 58.3건 · 에피소드 내 재발 59.1%
- p.24  : 누출 소표본 90건
- 부록 p.51~52 : 장비별 저압·고압·누출 건수 (동일 유형 1시간 병합, 전체 1,091건)
- (구 EDA 노트북) 고장 기록 원본 1,236행 → 중복 제거 1,211행 → 1h 병합 1,091건

[핵심 개념: '기록'과 '사건'은 다르다]
고장 CSV의 한 줄은 '알람 기록'입니다. 장비가 멈춘 채로 같은 알람이 몇 분 간격으로 여러 번 찍히기도 합니다.
그래서 분석은 기록을 '사건'으로 묶어서 셉니다. 묶는 규칙이 두 가지라 숫자도 두 가지입니다.
  ① 부록 EDA 집계  : 같은 유형이 1시간 안에 이어지면 1건 → 1,091건
  ② 모델 사건 정제 : ① + 두 기록 사이 식각이 20분 미만이어도 1건 + 센서 기록 기간 안 → 966건

[실행]  python analysis/02_fault_events.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

records = c.load_fault_records()
dedup = records.drop_duplicates(["tool", "time", "fault_type"])

# ---------------------------------------------------------------------------
# 1. 부록 p.51~52 : 1시간 병합만 적용한 장비×유형 건수 (식각 조건 없음)
# ---------------------------------------------------------------------------
eda_counts = []
for tool, g in dedup.groupby("tool"):
    ev = c.merge_fault_records(g, etch_t=None)          # etch_t=None → 1h 규칙만
    cnt = ev["fault_type"].value_counts()
    eda_counts.append({"장비": tool, **{c.FAULT_KR[f]: int(cnt.get(f, 0)) for f in c.FAULT_TYPES}})
eda = pd.DataFrame(eda_counts)
eda["합계"] = eda[["저압", "고압", "누출"]].sum(axis=1)
eda = eda.sort_values("합계", ascending=False).reset_index(drop=True)

# PPT 부록 표 (p.51~52)를 그대로 옮겨 적어 한 줄씩 비교
PPT_APPENDIX = {
    "03M02": (298, 49, 6), "09M01": (125, 19, 2), "08M01": (67, 31, 12), "01M02": (42, 22, 15),
    "03M01": (37, 34, 0), "09M02": (7, 44, 0), "06M02": (21, 5, 20), "04M02": (19, 1, 15),
    "02M02": (5, 27, 0), "07M01": (13, 2, 17), "05M02": (5, 17, 3), "10M01": (12, 1, 11),
    "05M01": (9, 7, 6), "01M01": (12, 5, 1), "02M01": (8, 6, 1), "06M01": (9, 3, 2),
    "04M01": (7, 1, 1), "07M02": (3, 1, 0), "08M02": (0, 3, 0), "10M02": (2, 0, 0),
}
eda["PPT(저/고/누)"] = eda["장비"].map(lambda t: "/".join(map(str, PPT_APPENDIX[t])))
eda["계산(저/고/누)"] = eda[["저압", "고압", "누출"]].astype(str).agg("/".join, axis=1)
eda["판정"] = np.where(eda["PPT(저/고/누)"] == eda["계산(저/고/누)"], "✅", "❌")
print("\n[부록 p.51~52] 장비별 고장 분포 (동일 유형 1시간 병합)")
print(eda[["장비", "PPT(저/고/누)", "계산(저/고/누)", "합계", "판정"]].to_string(index=False))

# ---------------------------------------------------------------------------
# 2. 모델 사건 정제 (common.build_all = data.py 정의)
# ---------------------------------------------------------------------------
events, cps, info = c.build_all()
ev = events[events["in_sensor_period"]].copy()          # 센서 기간 내 사건만
by_tool = ev.groupby("tool").size().sort_values(ascending=False)
n_ev = len(ev)

# 03M02 상세: 관측 1,000시간당 사건 수
# '관측 시간' = 그 장비의 4초 기록 행 수 × 4초 (기록이 실제로 있었던 시간)
# → 기록 기간만 길어서 고장이 많아 보이는 것인지 확인하기 위한 정규화 (p.23 하단 문구)
info = info.set_index("tool")
obs_hours_03m02 = info.loc["03M02", "rows"] * c.ROW_SECONDS / c.SECONDS_PER_HOUR
e03 = ev[ev["tool"] == "03M02"]
rate_03m02 = len(e03) / obs_hours_03m02 * 1000
# 에피소드 내 재발 비율 = 03M02 사건 중 '초발이 아닌' 사건의 비율
recur_03m02 = (~e03["is_onset"]).mean() * 100

top5 = by_tool.head(5)
rows = [
    ("구 EDA", "고장 기록 원본 (행)", 1236, len(records), 0, ""),
    ("구 EDA", "중복 제거 후 (행)", 1211, len(dedup), 0, "같은 시각·같은 유형"),
    ("p.51~52", "1h 병합 사건 합계", 1091, int(eda["합계"].sum()), 0, ""),
    ("p.5·18", "모델 사건 (센서 기간 내)", 966, n_ev, 0, "1h + 식각 20분 규칙"),
    ("p.18", "  └ 초발", 563, int(ev["is_onset"].sum()), 0, "24h + 식각 6h 이상 떨어진 첫 고장"),
    ("p.18", "  └ 재발", 403, int((~ev["is_onset"]).sum()), 0, ""),
    ("p.23", "03M02 사건", 328, int(top5.get("03M02", 0)), 0, ""),
    ("p.23", "03M02 비율 %", 34.0, round(top5.get("03M02", 0) / n_ev * 100, 1), 0.05, ""),
    ("p.23", "09M01 사건", 136, int(by_tool.get("09M01", 0)), 0, ""),
    ("p.23", "08M01 사건", 100, int(by_tool.get("08M01", 0)), 0, ""),
    ("p.23", "03M01 사건", 65, int(by_tool.get("03M01", 0)), 0, ""),
    ("p.23", "01M02 사건", 57, int(by_tool.get("01M02", 0)), 0, ""),
    ("p.23", "나머지 15대 사건", 280, int(by_tool.iloc[5:].sum()), 0, ""),
    ("p.23", "03M02 관측 1,000h당 사건", 58.3, round(rate_03m02, 1), 0.05, f"관측 {obs_hours_03m02:,.0f}h"),
    ("p.23", "03M02 에피소드 내 재발 %", 59.1, round(recur_03m02, 1), 0.05, "초발이 아닌 사건 비율"),
    ("p.24", "누출 사건 (건)", 90, int((ev["fault_type"] == "leak").sum()), 0, "냉각손실로 통합한 이유"),
]
c.report("02. 고장 사건 (p.5, p.18, p.23~24)", rows)

print("\n[참고] 유형별 모델 사건 수:", ev["fault_type"].map(c.FAULT_KR).value_counts().to_dict())
