"""
08_model_check.py — 모델 성능 수치 대조 (PPT p.33, p.36, p.62)
============================================================

[먼저 실행] 저장소의 평가 스크립트를 05가 만든 interim으로 돌려 결과 JSON을 만든다.
  cd wafers-core
  $env:WAFERS_MODELS_DIR = "D:\\wafers\\wafers_model_v1"
  $env:WAFERS_PREPROCESSORS_DIR = "D:\\wafers\\wafers_model_v1\\preprocessors"
  python ml/scripts/02_evaluate.py --interim-dir D:\\wafers\\interim --with-ci --out-json outputs/eval_summary.json
  (이 스크립트는 ml/data/interim/faults.parquet 경로를 고정으로 읽으므로, interim 폴더를 그 위치에 두거나 복사하세요)

[이 스크립트] 위 JSON을 읽어 PPT 숫자와 대조만 한다 (모델을 다시 돌리지 않음).
  $env:WAFERS_EVAL_JSON = "D:\\...\\wafers-core\\outputs\\eval_summary.json"
  python analysis/08_model_check.py

[용어]  (저장소 evaluate.py 정의)
- 관측 가능 사건: 고장 전에 판단할 기록이 있었던 냉각손실 사건 (테스트 구간)
- 신규 경보(new) + 기존 경보 유지(active) = 탐지 / late = 너무 늦게 울림 / missed = 놓침
- PPT '미탐 52건' = late + missed
- F2: 재현율을 정밀도보다 2배 중시한 점수 (놓치는 비용 > 헛걸음 비용이라서)
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

path = Path(os.environ.get("WAFERS_EVAL_JSON", "outputs/eval_summary.json"))
if not path.exists():
    sys.exit(f"평가 결과 JSON이 없습니다: {path}  (위 '먼저 실행' 참고)")
df = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
row = lambda subset, track: df[(df["subset"] == subset) & (df["track"] == track)].iloc[0]  # noqa: E731

a = row("all_20_tools", "P1_OR_P2")     # 최종 운영안: 6h 긴급(P1) OR 24h 예방(P2)
x = row("excl_03M02", "P1_OR_P2")       # 03M02 제외 19대
xp2 = row("excl_03M02", "P2_24h")
detected = int(a["new_alarm"] + a["covered_by_active"])
onset_missed = int(a["onset_observable_matched"] - a["onset_new_alarm"] - a["onset_covered_by_active"])
ci = a["ci_95_tool_cluster"]

rows = [
    ("p.33", "통합 F2 (20대)", 0.629, round(a["f2"], 3), 0.0005, ""),
    ("p.33", "03M02 제외 F2 (19대)", 0.534, round(x["f2"], 3), 0.0005, "한 장비 편중 효과 확인용"),
    ("p.33", "재현율 %", 70.3, round(a["event_coverage_rate"] * 100, 1), 0.05, f"탐지 {detected} / 관측 가능 {int(a['observable_events'])}"),
    ("p.33", "탐지 (건)", 123, detected, 0, "신규 경보 + 기존 경보 유지"),
    ("p.33", "관측 가능 사건 (건)", 175, int(a["observable_events"]), 0, ""),
    ("p.33·36", "미탐 (건)", 52, int(a["late"] + a["missed"]), 0, f"늦음 {int(a['late'])} + 놓침 {int(a['missed'])}"),
    ("p.36", "미탐 중 첫 고장(초발) (건)", 48, onset_missed, 0, "관측 가능 초발 − 탐지된 초발"),
    ("p.33", "헛경보 (회/장비·주)", 1.07, round(a["fa_per_tool_week"], 2), 0.005, ""),
    ("p.33", "PR-AUC (19대, 24h 예방)", 0.244, round(xp2["pr_auc"], 3), 0.0005, ""),
    ("p.62", "경보 발령 (건)", 431, int(a["total_dispatches"]), 0, ""),
    ("p.62", "적중 경보 비율 %", None, round(a["dispatch_hit_rate"] * 100, 1), 0, ""),
    ("p.33", "F2 95% 구간 (장비 단위)", None, f"{ci['f2']['lo']:.3f}~{ci['f2']['hi']:.3f}", 0, "B=2,000"),
    ("p.33", "중앙 선행시간 (h)", None, a["median_lead_hours"], 0, "경보가 고장보다 몇 시간 먼저 울렸나"),
]
c.report("08. 모델 성능 (p.33, p.36, p.62)", rows)

print("""
[여기서 검증하지 않은 모델 수치 — 저장소에 코드가 없음]
- p.33 기준점 비교 (무작위 0.099 · 압력·유량 상하한 0.242 · LSTM 0.374) 와 McNemar p=.033/.110
- p.28 14차례 모델 비교, p.34·60 하이퍼파라미터 66가지/264회, p.57·61 OR 결합 대안
""")
