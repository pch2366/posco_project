"""
검증_07_h2_precursor.py — 가설 2: 고장 전 유량 이탈 전조 (PPT p.16, p.18)
====================================================================

[먼저 실행]  검증_05_convert_raw.py  (4초 원본 parquet)
[추가 필요]  모델 zip의 정규화 기준 파일: preprocessors/preprocessor_fold*.json
             → 환경변수 WAFERS_PREPROC_DIR (기본 data/preprocessors)

[검증하는 PPT 수치]
- p.16 : 고장 전 유량 이탈 비율 = 평소의 6.13배 (행 기준)
         이 스크립트의 재검증 기준으로는 4.44배이며, 6.13배가 나오는 기준은
         유량이탈_6.13배_재현.ipynb에서 확인
         장비 동일가중 검정 p = .120 → 공통 전조 미확정
- p.18 : 고장 72h 전부터 10분 단위 비교, Holm 보정 후 3시간 연속 분리되는 공통 시작 시점 없음
         (사건 966 = 초발 563 + 재발 403, 정상 474창)

[정의 — 무엇이 확실하고 무엇이 추정인가]
✔ 확실 (저장소 코드·구 노트북과 동일)
  - 유량 정규화: 레시피×스텝 → 레시피 → 장비 순 중앙값·강건 표준편차 (features.py normalize_etching)
  - 이탈 지표: 최근 24h 식각 행 중 정규화 유량 < -3 인 비율 (FLOWCOOLFLOWRATE__frac_below_n3_24h)
  - 구간: 다음 냉각손실까지 0~6h / 6~12h / 12~24h / 평소(48h 이상 또는 없음), 최신 기록(fresh) 시점만
  - 6.13배 = (0~6h 구간 평균 이탈 비율) ÷ (평소 평균 이탈 비율)
✘ 추정 (PPT에 방법이 없음)
  - 정규화 기준 폴드: 기본 fold3(기간 0~55% 기준). WAFERS_PREPROC_FOLD=1/2/3 으로 바꿔 볼 수 있음
  - p=.120: 장비별 평균(0~6h vs 평소)을 짝지어 Wilcoxon 부호순위 검정 (장비 1대 = 1표 → '동일가중')
  - Holm: 정상 창 선택 규칙 · 10분 구간 검정 방법

[실행]  python 검증_07_h2_precursor.py
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

SH = c.SHUTTER_RAW
PREPROC_DIR = Path(os.environ.get("WAFERS_PREPROC_DIR", "data/preprocessors"))
FOLD = os.environ.get("WAFERS_PREPROC_FOLD", "3")
pp_files = glob.glob(str(PREPROC_DIR / f"preprocessor_fold{FOLD}_*.json"))
if not pp_files:
    sys.exit(f"정규화 기준 파일이 없습니다: {PREPROC_DIR}/preprocessor_fold{FOLD}_*.json")
PREPROC = json.loads(Path(pp_files[0]).read_text(encoding="utf-8"))
print(f"[정규화 기준] {Path(pp_files[0]).name}")

tools = sorted(Path(p).stem for p in glob.glob(str(c.INTERIM_DIR / "[0-9][0-9]M0[12].parquet")))
ALL20 = len(tools) == 20


def normalize(tool: str, etch: pd.DataFrame, channel: str) -> np.ndarray:
    """저장된 계층 기준으로 식각 행의 센서 하나를 z점수로 바꾼다 (features.py normalize_etching과 동일 순서).
    ① 장비 전체 기준으로 채우고 → ② 레시피 기준이 있으면 덮어쓰고 → ③ 레시피×스텝 기준이 있으면 다시 덮어쓴다.
    → 표본이 충분한 가장 세밀한 조건의 '정상 기준'이 적용된다 (p.11 하단 '정상 기준 적용 순서')."""
    st = PREPROC["tools"][tool]
    k = st["channels"].index(channel)
    vals = etch[channel].to_numpy(float)
    rec = etch["recipe"].to_numpy()
    step_key = rec.astype(np.int64) * 10_000 + etch["recipe_step"].fillna(-1).to_numpy(np.int64)
    med = np.full(len(etch), st["tool_med"][k])
    scale = np.full(len(etch), st["tool_scale"][k])
    for rid, s in st["recipe_stats"].items():
        m = rec == int(rid)
        med[m], scale[m] = s["med"][k], s["scale"][k]
    for sk, s in st["step_stats"].items():
        m = step_key == int(sk)
        med[m], scale[m] = s["med"][k], s["scale"][k]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (vals - med) / scale


def window_fraction(indicator: np.ndarray, row_t: np.ndarray, cp_t: np.ndarray, hours: float) -> np.ndarray:
    """각 판단 시점 직전 hours 시간 안 식각 행 중 indicator=True 비율 (features.py _time_window_fraction).
    누적합(prefix sum)을 쓰면 판단 시점 수십만 개도 반복문 없이 한 번에 계산된다:
      구간 합 = 누적합[끝] - 누적합[시작]"""
    end = np.searchsorted(row_t, cp_t, "right")
    start = np.searchsorted(row_t, cp_t - hours * c.SECONDS_PER_HOUR, "right")
    cs = np.r_[0.0, np.cumsum(indicator.astype(float))]
    cnt = (end - start).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = (cs[end] - cs[start]) / cnt
    return np.where(cnt >= 10, frac, np.nan)        # 식각 행 10개 미만이면 판단 불가 (MIN_ROWS_IN_WINDOW)


def bin_means(values: np.ndarray, row_t: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """시간 경계 edges 사이(10분 구간)마다 값의 평균. 행이 없으면 NaN."""
    idx = np.searchsorted(row_t, edges, "left")
    cs = np.r_[0.0, np.cumsum(np.nan_to_num(values))]
    cnt = np.diff(idx).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cnt > 0, np.diff(cs[idx]) / cnt, np.nan)


events, cps, info = c.build_all()
ev = events[events["in_sensor_period"]]
cps = cps.copy()
cps["hours_to_cooling_loss"] = np.fmin(cps["hours_to_pressure_low"], cps["hours_to_leak"])

N_BINS = 72 * 6                     # 72h × 10분
frac_parts, ev_windows, nm_windows = [], [], []
for tool in tools:
    d = c.load_raw_tool(tool, ["time", SH, "recipe", "recipe_step", "FLOWCOOLFLOWRATE", "FLOWCOOLPRESSURE"])
    etch = d[d[SH] == 1]
    t_e = etch["time"].to_numpy(float)
    z_flow = normalize(tool, etch, "FLOWCOOLFLOWRATE")
    z_pres = normalize(tool, etch, "FLOWCOOLPRESSURE")

    # ---- p.16 이탈 비율 ----
    cp = cps[cps["tool"] == tool].copy()
    cp["flow_frac_below_n3_24h"] = window_fraction(z_flow < -3, t_e, cp["checkpoint_time"].to_numpy(float), 24)
    frac_parts.append(cp)

    # ---- p.18 고장 전 72h 10분 구간 평균 ----
    tev = ev[ev["tool"] == tool]
    for _, e in tev.iterrows():
        edges = e["event_time"] - np.arange(N_BINS, -1, -1) * 600.0        # -72h ... 0h
        ev_windows.append({"tool": tool, "is_onset": e["is_onset"],
                           "pres": bin_means(z_pres, t_e, edges), "flow": bin_means(z_flow, t_e, edges)})
    # 정상 창 — '장비·기간을 맞춘 정상 창' (채택한 규칙, 근거는 METHODS.md)
    # ① 후보: 6시간 간격 시각 t 중, [t-72h, t+48h]에 어떤 고장도 없는 시각
    #    (앞 72h = 비교 창 길이, 뒤 48h = 저장소의 '평소' 기준 NORMAL_MIN_HOURS)
    # ② 사건마다 같은 장비에서 시간상 가장 가까운 후보 1개를 짝으로 고른다 → 장비·기간이 맞춰짐
    # ③ 여러 사건이 같은 후보를 고르면 1개로 친다 (사건이 몰린 03M02에서 정상 창이 중복되지 않게)
    all_ev_t = np.sort(events.loc[events["tool"] == tool, "event_time"].to_numpy(float))
    t_min, t_max = float(d["time"].iat[0]), float(d["time"].iat[-1])
    cand = np.arange(t_min + 72 * 3600, t_max - 48 * 3600, 6 * 3600)
    lo = np.searchsorted(all_ev_t, cand - 72 * 3600)
    hi = np.searchsorted(all_ev_t, cand + 48 * 3600)
    cand = cand[hi == lo]
    if len(cand) and len(tev):
        picks = {float(cand[np.argmin(np.abs(cand - et))]) for et in tev["event_time"].to_numpy(float)}
        for t in sorted(picks):
            edges = t - np.arange(N_BINS, -1, -1) * 600.0
            nm_windows.append({"tool": tool, "pres": bin_means(z_pres, t_e, edges), "flow": bin_means(z_flow, t_e, edges)})
    print(f"  계산 완료: {tool}")
    del d, etch

fr = pd.concat(frac_parts, ignore_index=True)
fr = fr[fr["is_fresh"] & fr["flow_frac_below_n3_24h"].notna()]
h = fr["hours_to_cooling_loss"].fillna(1e9)
period = np.select([h < 6, h < 12, h < 24, h >= 48], ["0-6h", "6-12h", "12-24h", "normal"], default="excluded")
fr["period"] = period
means = fr.groupby("period")["flow_frac_below_n3_24h"].mean() * 100
ratio = means["0-6h"] / means["normal"]

# 장비 동일가중 검정 (채택한 방법, 근거는 METHODS.md)
# '행 기준' 6.13배는 판단 시점이 많은 장비(특히 03M02)의 목소리가 크다.
# 장비 1대 = 1표로 만들려면 장비마다 (고장 직전 평균, 평소 평균) 한 쌍으로 줄이고 장비끼리 비교한다.
# - 짝지은 비교 + 정규분포 가정 불가 → Wilcoxon 부호순위 검정 (팀 구 노트북 가설2 ①과 같은 검정)
# - 포함 기준도 구 노트북과 동일: 고장 직전 시점 30개 이상, 평소 시점 100개 이상인 장비
# - 대립가설: 고장 직전 > 평소 (단측). 전조가 '있다'는 방향의 주장을 검정하므로
g = fr[fr["period"].isin(["0-6h", "normal"])].groupby(["tool", "period"])["flow_frac_below_n3_24h"]
cnt = g.size().unstack()
per_tool = g.mean().unstack()
per_tool = per_tool[(cnt["0-6h"] >= 30) & (cnt["normal"] >= 100)].dropna()
w = stats.wilcoxon(per_tool["0-6h"], per_tool["normal"], alternative="greater") if len(per_tool) >= 5 else None
n_up = int((per_tool["0-6h"] > per_tool["normal"]).sum())

print("\n[p.16] 구간별 평균 유량 이탈 비율 (%)")
print(means.reindex(["normal", "12-24h", "6-12h", "0-6h"]).round(2).to_string())
print("\n[p.16] 장비별 평균 (%)")
print((per_tool * 100).round(2).to_string())

# ---- p.18 Holm ----
def holm_first_separation(E: np.ndarray, Nm: np.ndarray) -> float | None:
    """10분 구간 432개마다 사건 창 vs 정상 창을 Mann-Whitney로 비교 → Holm 보정 →
    18칸(3h) 연속 유의가 처음 시작되는 시점(고장 몇 시간 전)을 반환. 없으면 None."""
    pvals = np.ones(N_BINS)
    for b in range(N_BINS):
        x, y = E[:, b][~np.isnan(E[:, b])], Nm[:, b][~np.isnan(Nm[:, b])]
        if len(x) >= 10 and len(y) >= 10:
            pvals[b] = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
    # Holm 보정: p값을 작은 순서로 정렬해 i번째(0부터)에 (m - i)를 곱하고, 앞 값보다 작아지지 않게 누적 최대.
    # 432번이나 검정하면 우연히 p<0.05가 20번쯤 나오므로, 그런 '우연한 유의'를 걸러내는 장치.
    order = np.argsort(pvals)
    adj = np.empty(N_BINS)
    adj[order] = np.minimum(1, np.maximum.accumulate(pvals[order] * (N_BINS - np.arange(N_BINS))))
    sig = adj < 0.05
    run = 0
    for b in range(N_BINS):                          # 왼쪽(-72h)부터 훑으며 연속 유의 칸 수를 센다
        run = run + 1 if sig[b] else 0
        if run == 18:                                # 18칸 × 10분 = 3시간 '지속' 분리 → 우연한 깜빡임 배제
            return (N_BINS - (b - 17)) / 6
    return None


holm_msg = "사건 또는 정상 창 부족"
if ev_windows and nm_windows:
    Nm = {ch: np.vstack([w_[ch] for w_ in nm_windows]) for ch in ("pres", "flow")}
    parts = []
    # 초발·재발을 따로 본다: 재발은 직전 고장의 여파가 섞여 있어 '전조'와 구분해야 하므로 (p.18 그래프도 둘을 분리)
    for label, sel in (("초발", True), ("재발", False)):
        grp = [w_ for w_ in ev_windows if bool(w_["is_onset"]) == sel]
        if len(grp) < 10:
            continue
        for ch, kr in (("pres", "압력"), ("flow", "유량")):
            v = holm_first_separation(np.vstack([w_[ch] for w_ in grp]), Nm[ch])
            parts.append(f"{label}·{kr} {'없음' if v is None else f'{v:.1f}h 전'}")
    holm_msg = ", ".join(parts)

rows = [
    ("p.16", "평소 이탈 비율 %", None, round(means["normal"], 2), 0, "구 노트북 1.87%"),
    ("p.16", "고장 직전 0~6h 이탈 비율 %", None, round(means["0-6h"], 2), 0, "구 노트북 11.45%"),
    ("p.16", "고장 전 / 평소 배수", 6.13 if ALL20 else None, round(ratio, 2), 0.005,
     f"fold{FOLD} · 정의에 따라 4.2~8.5배로 흔들림 (METHODS.md)"),
    ("p.16", "결론: 행 기준으로는 고장 전에 수 배 상승", "상승" if ALL20 else None,
     "상승" if ratio >= 2 else "상승 아님", 0, "평소 대비 2배 이상이면 '상승'"),
]
if w is not None:
    rows.append(("p.16", "장비 동일가중 검정 p", None, round(w.pvalue, 3), 0,
                 f"PPT .120 · 채택: 장비 {len(per_tool)}대 Wilcoxon (상승 {n_up}대)"))
    rows.append(("p.16", "결론 (p ≥ 0.05 → 공통 전조 미확정)", "미확정" if ALL20 else None,
                 "미확정" if w.pvalue >= 0.05 else "유의", 0, "숫자보다 결론 일치가 핵심"))
rows += [
    ("p.18", "사건 창 수", 966 if ALL20 else None, len(ev_windows), 0, ""),
    ("p.18", "  └ 초발 / 재발", None, f"{sum(bool(x['is_onset']) for x in ev_windows)} / {sum(not bool(x['is_onset']) for x in ev_windows)}", 0, "PPT 563 / 403"),
    ("p.18", "정상 창 수", None, len(nm_windows), 0, "PPT 474 · 채택 규칙: 사건별 최근접 정상 창"),
    ("p.18", "Holm 후 3h 연속 분리 시작 (상세)", None, holm_msg, 0, ""),
    ("p.18", "결론: 공통 분리 시작 시점", "없음" if ALL20 else None,
     "없음" if holm_msg.count("없음") == holm_msg.count("·") and "·" in holm_msg else "있음", 0, "초발·재발 × 압력·유량 모두 없음이어야 '없음'"),
]
c.report(f"07. 가설 2 유량 이탈 전조 (p.16, p.18){'' if ALL20 else ' — 장비 일부만, 테스트용'}", rows)
