"""
04_h4_recurrence.py — 가설 4: 재발 집중 · 추정 정비 효과 (PPT p.20~22, p.5)
==========================================================================

[검증하는 PPT 수치]
- p.20 : 최근 고장(≤72h) 시점의 향후 24h 고장률 28.3% vs 그 외 3.3% (약 8.5배)
- p.21 : Kaplan–Meier 945개 간격 · 고장 종료 후 24h 41.5% · 72h 66.5% · 7일 79.3%
         장비별 오차 범위(95% 구간) 45.8~78.3%
- p.5  : 고장 후 24시간 안에 또 고장 "약 41%"
- p.22 : 소스 카운터 리셋 후 경과시간별 발생률 · 관측 사건 422/966 · 초기/후반 비 0.91 (0.34~1.29)

[p.20과 p.21은 서로 다른 지표 — 발표 Q&A 단골 질문]
- p.20 (조건부 확률): "지금 이 순간 최근 72h 안에 고장이 있었다면, 앞으로 24h 안에 고장 날 확률"
        → 판단 시점 단위로 센다. 분모 = 판단 시점 수
- p.21 (누적 확률):   "고장이 끝난 뒤 시계를 0으로 놓고, 72h 안에 다음 고장이 올 확률"
        → 고장 간격 단위로 센다. 분모 = 간격 수(945)

[실행]  python analysis/04_h4_recurrence.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

events, cps, info = c.build_all()
ev = events[events["in_sensor_period"]].copy()
tmax = info.set_index("tool")["time_max"]

# ===========================================================================
# A. p.20 조건부 확률 28.3% vs 3.3%
# ===========================================================================
# ① 6시간 간격 표본: 10분 판단 시점을 36개마다 1개씩(=6시간) 뽑는다.
#    이유: 바로 옆 판단 시점끼리는 거의 같은 상태라(자기상관) 그대로 쓰면 표본 수가 부풀려지고
#          카이제곱 p값이 지나치게 작아진다.
# ② 최신 기록(fresh) 시점만: 장비가 실제로 가동 중일 때의 확률을 보기 위해
sub = cps.sort_values(["tool", "checkpoint_time"]).iloc[::36]
sub = sub[sub["is_fresh"]]
y = (sub["hours_to_fault"] < 24).to_numpy()                 # 향후 24h 안에 (유형 불문) 고장
recent = (sub["hours_since_fault_any"] <= 72).to_numpy()    # 최근 72h 안에 고장 있었음
other = (sub["hours_since_fault_any"] > 72).to_numpy()      # 72h 넘게 고장 없었음 (고장 이력 없는 시점 NaN은 양쪽 모두 제외)

p_recent = y[recent].mean() * 100
p_other = y[other].mean() * 100
chi2, p_chi, _, _ = stats.chi2_contingency([[y[recent].sum(), (~y[recent]).sum()],
                                            [y[other].sum(), (~y[other]).sum()]])

# ===========================================================================
# B. p.21 Kaplan–Meier 누적 재발 확률
# ===========================================================================
# 간격 정의 (PPT 945개와 정확히 일치하는 정의):
#   장비별로 사건을 시간순으로 줄 세운 뒤,
#   간격 = 다음 사건 시작 시각 − 이번 사건의 마지막 기록 시각   ("고장 기록 종료 후 경과")
#   - 간격이 0 이하(유형이 다른 고장이 겹친 경우)는 제외
#   - 장비의 마지막 사건은 다음 고장을 못 보고 기록이 끝남 → '중도절단(censored)'으로 포함
#     중도절단: "적어도 이만큼은 고장이 없었다"는 정보. 그냥 버리면 재발 확률이 과대평가된다.
def build_intervals(ev_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tool, g in ev_df.groupby("tool"):
        g = g.sort_values("event_time")
        et = g["event_time"].to_numpy(float)
        last = g["last_record_time"].to_numpy(float)
        ftype = g["fault_type"].to_numpy()
        for i in range(len(g)):
            if i + 1 < len(g):
                d = (et[i + 1] - last[i]) / c.SECONDS_PER_HOUR
                if d > 0:
                    rows.append((tool, ftype[i], d, True))
            else:
                rows.append((tool, ftype[i], (tmax[tool] - last[i]) / c.SECONDS_PER_HOUR, False))
    return pd.DataFrame(rows, columns=["tool", "prev_type", "hours", "observed"])


def kaplan_meier_cdf(hours: np.ndarray, observed: np.ndarray, at: list[float]) -> list[float]:
    """Kaplan–Meier로 'T시간 안에 다음 고장이 올 누적 확률'을 계산한다.

    생존확률 S(t) = Π (1 - 그 시각 고장 수 / 그 시각까지 살아남은 간격 수)
    - '살아남은 간격 수(at risk)'에는 아직 고장도, 중도절단도 안 된 간격이 들어간다.
    - 누적 재발 확률 = 1 - S(t)
    라이브러리(lifelines) 없이 직접 구현해 두면 원리를 이해하기 쉽습니다.
    """
    event_times = np.unique(hours[observed])
    s = 1.0
    surv_t, surv_s = [0.0], [1.0]
    for t in event_times:
        at_risk = (hours >= t).sum()
        d = ((hours == t) & observed).sum()
        s *= 1 - d / at_risk
        surv_t.append(t)
        surv_s.append(s)
    surv_t, surv_s = np.array(surv_t), np.array(surv_s)
    return [1 - surv_s[np.searchsorted(surv_t, T, "right") - 1] for T in at]


iv = build_intervals(ev)
h_arr, o_arr = iv["hours"].to_numpy(), iv["observed"].to_numpy()
km24, km72, km168 = (x * 100 for x in kaplan_meier_cdf(h_arr, o_arr, [24, 72, 168]))

# 장비별 오차 범위: 장비 단위 부트스트랩 (장비 20대를 복원추출해 KM 72h를 2,000번 다시 계산)
# 장비 단위로 뽑는 이유: 03M02처럼 간격이 몰린 장비가 결과를 좌우하는지 보려면 '장비'가 표본 단위여야 함
# (주의) PPT가 쓴 반복 수·시드를 몰라서 정확히 같은 값은 기대하지 않는다.
rng = np.random.default_rng(42)
tools = iv["tool"].unique()
groups = {t: iv[iv["tool"] == t] for t in tools}
boot = []
for _ in range(2000):
    pick = pd.concat([groups[t] for t in rng.choice(tools, len(tools), replace=True)])
    boot.append(kaplan_meier_cdf(pick["hours"].to_numpy(), pick["observed"].to_numpy(), [72])[0] * 100)
ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

rows = [
    ("p.20", "판단 시점 표본 수 (6h 간격·fresh)", 20078, len(sub), 0, "근사: fresh 판정 오차"),
    ("p.20", "최근 고장(≤72h) → 향후 24h 고장률 %", 28.3, round(p_recent, 1), 0.05, ""),
    ("p.20", "그 외 시점 → 향후 24h 고장률 %", 3.3, round(p_other, 1), 0.05, ""),
    ("p.20", "배수", 8.5, round(p_recent / p_other, 1), 0.05, ""),
    ("구 노트북", "카이제곱 통계량", 2269.7, round(chi2, 1), 5, f"p={p_chi:.1e}"),
    ("p.21", "Kaplan–Meier 간격 수", 945, len(iv), 0, f"관측 {o_arr.sum()} + 중도절단 {(~o_arr).sum()}"),
    ("p.21·5", "고장 종료 후 24h 누적 재발 %", 41.5, round(km24, 1), 0.05, ""),
    ("p.21", "72h 누적 재발 %", 66.5, round(km72, 1), 0.05, ""),
    ("p.21", "7일 누적 재발 %", 79.3, round(km168, 1), 0.05, ""),
    ("p.21", "장비별 95% 구간 하한 %", None, round(ci_lo, 1), 0, "PPT 45.8 · 반복 수/시드 미상이라 참고만"),
    ("p.21", "장비별 95% 구간 상한 %", None, round(ci_hi, 1), 0, "PPT 78.3 · 반복 수/시드 미상이라 참고만"),
]
c.report("04-A/B. 가설 4 재발 집중 (p.20~21)", rows)

print("\n[참고] 직전 고장 유형별 72h 누적 재발 % (p.21 그래프의 곡선들)")
for ft in c.FAULT_TYPES:
    s = iv[iv["prev_type"] == ft]
    print(f"  직전 {c.FAULT_KR[ft]}: {kaplan_meier_cdf(s['hours'].to_numpy(), s['observed'].to_numpy(), [72])[0] * 100:.1f}%  (간격 {len(s)}개)")

# ===========================================================================
# C. p.22 카운터 리셋(추정 정비) 후 경과시간별 발생률
# ===========================================================================
# [정의 — PPT 수치로 역추적해 확정한 것]
#  ① 리셋: 소스 사용량 카운터(ETCHSOURCEUSAGE)가 연속 행 사이에서 0.5 넘게 급감한 시점 = 부품 교체(정비) 추정
#     (p.17 '원시 연속행 규칙 <-0.5'. 세그먼트로도 01M01 17회로 PPT와 일치)
#  ② 관측 사건: 고장 직전 10분 안에 기록이 있는(=장비가 기록 중이던) 사건 중, 앞에 리셋이 있는 것 → 422건 (PPT 422/966)
#     기록이 끊긴 동안 난 고장은 '그때 장비 상태'를 알 수 없으므로 뺀다
#  ③ 관측시간(분모): 실제 기록된 행 수 × 4초 → p.23의 '관측 1,000h당'과 같은 정의
#  ④ 초기/후반 비 = (리셋 후 0~72h 발생률) ÷ (168h 이후 발생률) → PPT 0.91
#     '정비 직후 3일'과 '1주 이상 지난 뒤'를 비교하고, 그 사이(72~168h)는 과도기로 뺀다.
#     (4초 원본 기준으로 후보 정의를 비교했을 때 0.91이 나오는 정의. 0~24h ÷ 24h 이후는 0.94)
#  ⑤ 오차막대: 장비 단위 부트스트랩(장비 20대 복원추출 2,000회)
#     6개 구간을 동시에 보므로 Bonferroni 보정 → 1 - 0.05/6 = 99.17% 구간 (PPT 표기와 동일)
COL = "ETCHSOURCEUSAGE"
BINS = [0, 24, 72, 168, 336, 672, np.inf]
LABELS = ["0–24", "24–72", "72–168", "168–336", "336–672", "672+"]
PPT_RATE = [4.73, 4.38, 6.22, 4.03, 4.01, 5.68]
REC_GAP_SEC = 600            # 고장 직전 10분 안에 기록이 있어야 '관측 사건'


def tool_reset_stats(tool: str) -> tuple[np.ndarray, np.ndarray, int]:
    """장비 1대의 (구간별 사건 수, 구간별 관측시간 h, 리셋 횟수)."""
    if c.raw_available():
        raw = c.load_raw_tool(tool, ["time", COL])
        rows_t = raw["time"].to_numpy(float)
        v = raw[COL].to_numpy(float)
        ok = np.isfinite(v)
        tv, vv = rows_t[ok], v[ok]
        resets = tv[1:][np.diff(vv) < -0.5]                 # 연속 행 사이 급감 (원시 규칙 그대로)
    else:
        seg = c.load_segments(c.list_segment_files()[tool], [f"{COL}_min", f"{COL}_max"])
        rows_t = c.expand_row_times(seg)
        s = seg[np.isfinite(seg[f"{COL}_min"])]
        mn, mx = s[f"{COL}_min"].to_numpy(), s[f"{COL}_max"].to_numpy()
        flag = np.zeros(len(s), bool)
        flag[1:] |= (mn[1:] - mx[:-1]) < -0.5               # 구간 경계에서 급감
        flag |= (mx - mn) > 0.5                              # 구간 안에서 급감 (최대-최소가 큼)
        resets = s["time_start"].to_numpy(float)[flag]
    resets = np.sort(resets)
    et = ev.loc[ev["tool"] == tool, "event_time"].to_numpy(float)
    last_row = np.searchsorted(rows_t, et, "right") - 1
    age = np.where(last_row >= 0, et - rows_t[np.clip(last_row, 0, None)], np.inf)
    h_ev = c.hours_since_prev(et, resets)
    n_ev = np.histogram(h_ev[np.isfinite(h_ev) & (age <= REC_GAP_SEC)], BINS)[0].astype(float)
    h_rows = c.hours_since_prev(rows_t, resets)
    expo = np.histogram(h_rows[np.isfinite(h_rows)], BINS)[0] * c.ROW_SECONDS / c.SECONDS_PER_HOUR
    return n_ev, expo, len(resets)


per_tool = {t: tool_reset_stats(t) for t in sorted(ev["tool"].unique())}
cnt = sum(v[0] for v in per_tool.values())
expo = sum(v[1] for v in per_tool.values())
rate = cnt / expo * 1000


def early_late(n: np.ndarray, e: np.ndarray) -> float:
    return (n[:2].sum() / e[:2].sum()) / (n[3:].sum() / e[3:].sum())     # (0~72h) ÷ (168h 이후)


ratio = early_late(cnt, expo)
rng = np.random.default_rng(42)
names = list(per_tool)
boot_rate, boot_ratio = [], []
for _ in range(2000):
    pick = rng.choice(names, len(names), replace=True)
    n = sum(per_tool[t][0] for t in pick)
    e = sum(per_tool[t][1] for t in pick)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_rate.append(n / e * 1000)
        boot_ratio.append(early_late(n, e))
alpha = 0.05 / 6
lo_r, hi_r = np.nanpercentile(np.array(boot_rate), [alpha / 2 * 100, (1 - alpha / 2) * 100], axis=0)
ci_ratio = np.nanpercentile(boot_ratio, [2.5, 97.5])

print("\n[p.22] 리셋 후 경과시간별 발생률 (관측 1,000h당)")
print(pd.DataFrame({"리셋 후 경과(h)": LABELS, "PPT": PPT_RATE, "계산": rate.round(2),
                    "99.17% 하한": lo_r.round(2), "99.17% 상한": hi_r.round(2),
                    "사건": cnt.astype(int), "관측시간(h)": expo.round(0).astype(int)}).to_string(index=False))

rows = [("p.17", "01M01 소스 카운터 리셋 (회)", 17, per_tool["01M01"][2], 0, "연속 행 급감 < -0.5")]
rows += [("p.22", f"발생률 {lab}h", p, round(r, 2), 0.05, "근사" if not c.raw_available() else "")
         for lab, p, r in zip(LABELS, PPT_RATE, rate)]
rows += [
    ("p.22", "관측 사건 (건)", 422, int(cnt.sum()), 0, "직전 10분 내 기록 + 앞에 리셋 있음"),
    ("p.22", "초기/후반 발생률 비", 0.91, round(ratio, 2), 0.005, "0~72h ÷ 168h 이후"),
    ("p.22", "비의 95% 구간", None, f"{ci_ratio[0]:.2f}~{ci_ratio[1]:.2f}", 0, "PPT 0.34~1.29 (부트스트랩 시드 차이)"),
    ("p.22", "결론: 정비 직후 vs 오래 지난 뒤 차이", "확정 불가",
     "확정 불가" if ci_ratio[0] <= 1 <= ci_ratio[1] else "차이 있음", 0, "비의 95% 구간이 1을 포함하면 확정 불가"),
]
c.report("04-C. 리셋(추정 정비) 후 발생률 (p.17, p.22)", rows)
