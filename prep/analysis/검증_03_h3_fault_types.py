"""
03_h3_fault_types.py — 가설 3: 고장 유형별 관측 패턴 차이 (PPT p.19, p.24)
==========================================================================

[검증하는 PPT 수치]
- p.19 : 고압은 정지·공백 중 36.4% 발생 → 별도 재가동 점검 규칙
- p.24 : 직전 관측률 저압 95.2% · 누출 86.2% (그래서 저압+누출을 '냉각손실'로 묶어 경보)

[이 가설이 묻는 것]
"고장 직전에 장비가 돌고 있었나?" 돌고 있지 않았다면(정지·기록 공백 중 고장) 센서로 미리 볼 방법이 없습니다.
유형마다 이 비율이 다르면, 같은 모델로 다 잡으려 하면 안 된다는 근거가 됩니다.

[관측 가능의 정의]  (구 hypothesis_testing.ipynb와 동일)
테스트 구간의 고장 사건마다, 고장 1h~W시간 전 사이에 '최신 기록(fresh)' 판단 시점이 하나라도 있으면 관측 가능.
- W = 24h (저압·누출: 예방 경보 지평), 6h (고압: 긴급 지평)
- 고장 직전 1h는 뺀다 → 고장 직전에야 보이는 신호로는 대응할 시간이 없기 때문

[검정]  Fisher 정확 검정 (2×2 표, 표본이 작아도 정확한 p값)
  귀무가설: 고압과 저압의 '관측 불가' 비율이 같다
  대립가설: 고압의 관측 불가 비율이 더 크다 (단측)

[실행]  python analysis/03_h3_fault_types.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

events, cps, info = c.build_all()
test = cps[cps["is_test"]]


def observability(frame: pd.DataFrame, ftype: str, win_h: float) -> pd.Series:
    """사건별 관측 가능 여부 (index = (장비, 고장시각)).

    판단 시점의 hours_to_{유형} = '다음 해당 유형 고장까지 남은 시간'.
    → 판단 시점 시각 + 남은 시간 = 그 판단 시점이 바라보는 고장 시각.
    같은 고장을 바라보는 판단 시점들을 묶고(groupby), 그중 조건을 만족하는 시점이 하나라도 있는지(any) 본다.
    """
    h = frame[f"hours_to_{ftype}"].to_numpy(float)
    in_win = np.isfinite(h) & (h < win_h)
    ev_time = np.round(frame["checkpoint_time"].to_numpy(float)[in_win] + h[in_win] * c.SECONDS_PER_HOUR)
    ok = frame["is_fresh"].to_numpy()[in_win] & (h[in_win] >= 1.0)
    return pd.DataFrame({"tool": frame["tool"].to_numpy()[in_win], "event_time": ev_time, "ok": ok}) \
             .groupby(["tool", "event_time"])["ok"].any()


obs = {
    "pressure_low": observability(test, "pressure_low", 24),
    "pressure_high": observability(test, "pressure_high", 6),
    "leak": observability(test, "leak", 24),
}
unobs = {k: int((~v).sum()) for k, v in obs.items()}
total = {k: len(v) for k, v in obs.items()}
rate = {k: unobs[k] / total[k] * 100 for k in obs}

table = [[unobs["pressure_high"], total["pressure_high"] - unobs["pressure_high"]],
         [unobs["pressure_low"], total["pressure_low"] - unobs["pressure_low"]]]
odds, p = stats.fisher_exact(table, alternative="greater")

rows = [
    ("p.19", "고압 관측불가 (건)", 28, unobs["pressure_high"], 0, f"분모 {total['pressure_high']}건 (노트북: 28/77)"),
    ("p.19·13", "고압 정지·공백 중 발생 %", 36.4, round(rate["pressure_high"], 1), 0.05, ""),
    ("p.24", "저압 직전 관측률 %", 95.2, round(100 - rate["pressure_low"], 1), 0.05, f"관측불가 {unobs['pressure_low']}/{total['pressure_low']}"),
    ("p.24", "누출 직전 관측률 %", 86.2, round(100 - rate["leak"], 1), 0.05, f"관측불가 {unobs['leak']}/{total['leak']}"),
    ("구 노트북", "Fisher 오즈비 (고압 vs 저압)", 11.36, round(odds, 2), 0.005, ""),
    ("구 노트북", "Fisher p값", None, f"{p:.2e}", 0, "노트북 기록 6.89e-10"),
]
c.report("03. 가설 3 고장 유형별 관측 패턴 (p.19, p.24)", rows)

print("""
[해석]
- 고압은 3건 중 1건 이상이 장비가 멈춰 있거나 기록이 끊긴 상태에서 발생 → 센서 전조로 잡기 어려움
- 그래서 고압은 경보 모델에서 빼고 '12h 이상 정지 후 재가동 2h 내' 같은 규칙으로 처리 (p.24)
- p.19의 '누출 미탐 10/18 vs 저압 42/157'은 모델 예측 결과라 여기서는 계산하지 않음
  → 저장소의 ml/scripts/02_evaluate.py 결과로 확인
""")
