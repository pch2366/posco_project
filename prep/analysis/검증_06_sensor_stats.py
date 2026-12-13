"""
06_sensor_stats.py — 원천 품질 · 스파이크 · 가설 1 · 센서 상관 (PPT p.10, p.11, p.14~15)
=====================================================================================

[먼저 실행]  python analysis/05_convert_raw.py   (4초 원본 → data/interim/*.parquet)

[검증하는 PPT 수치]
- p.10 : 원천 82,189,440 → 중복 5,470 제거 → 82,183,970 / 결측 센서 16개 0건 · 공정 단계 616 · 셔터 1,166 (0.0014%)
- p.11 : 냉각 압력 '일반 표준편차 ÷ 강건 IQR 척도' 배수  03M02 59.8 · 02M02 22.1 · 07M02 12.8 · 02M01 11.5 · 09M01 8.4
         압력 스파이크 14대 관측
- p.14 : 가설 1 — 식각 vs 비식각 Mann-Whitney 20/20대 p<0.001, 레시피·스텝별 Kruskal-Wallis 20/20대 p<0.001
         (구 노트북: H 중앙값 8,585.8 · η² 중앙값 0.175, 범위 0.04~0.83)
- p.15 : Spearman 빔·가스·진공 군집 0.61~0.92 · 냉각유량·PBN 0.64 (식각 중 20만 행 표본)

[장비가 20대 미만이면] 있는 장비만 계산하고, 20대 합계 비교는 건너뜁니다 (테스트용).

[실행]  python analysis/06_sensor_stats.py
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

SH = c.SHUTTER_RAW
tools = sorted(Path(p).stem for p in glob.glob(str(c.INTERIM_DIR / "[0-9][0-9]M0[12].parquet")))
if not tools:
    sys.exit("data/interim/*.parquet 이 없습니다. 먼저 05_convert_raw.py를 실행하세요.")
ALL20 = len(tools) == 20
print(f"대상 장비 {len(tools)}대: {', '.join(tools)}")

SENSORS = ["IONGAUGEPRESSURE", "ETCHBEAMVOLTAGE", "ETCHBEAMCURRENT", "ETCHSUPPRESSORVOLTAGE",
           "ETCHSUPPRESSORCURRENT", "FLOWCOOLFLOWRATE", "FLOWCOOLPRESSURE", "ETCHGASCHANNEL1READBACK",
           "ETCHPBNGASREADBACK", "FIXTURETILTANGLE", "ROTATIONSPEED", "ACTUALROTATIONANGLE",
           "ETCHSOURCEUSAGE", "ETCHAUXSOURCETIMER", "ETCHAUX2SOURCETIMER", "ACTUALSTEPDURATION"]

# 가설 1은 구 노트북과 똑같은 난수 흐름을 재현해야 같은 표본이 뽑힌다.
#  - 시드 42 (저장소 config.RANDOM_SEED)
#  - 장비를 정렬 순서대로 돌면서, 장비마다 [식각 표본 → 비식각 표본 → KW 표본] 순서로 난수를 소비
#  → 그래서 상관분석용 표본은 별도 난수 생성기(rng_corr)를 써서 이 흐름을 건드리지 않는다.
rng_h1 = np.random.default_rng(42)
rng_corr = np.random.default_rng(2024)

spike_rows, h1_rows, corr_samples = [], [], []
for tool in tools:
    d = c.load_raw_tool(tool, [SH, "recipe", "recipe_step"] + SENSORS)

    # ---------------- p.11 스파이크 왜곡 배수 ----------------
    # 식각 중(셔터=1) 냉각 압력에서
    #   일반 표준편차 ÷ 강건 척도(IQR/1.349)
    # 정규분포라면 IQR/1.349 = 표준편차라서 배수가 1.0. 극단 스파이크가 섞이면 표준편차만 부풀어 배수가 커진다.
    # → 배수가 크면 '평균±표준편차' 기준은 쓸모없고 중앙값·IQR 기준이 필요하다는 근거 (p.11)
    p_etch = d.loc[d[SH] == 1, "FLOWCOOLPRESSURE"].to_numpy(float)
    q25, med, q75 = np.percentile(p_etch, [25, 50, 75])
    robust_sd = (q75 - q25) / 1.3489795        # IQR → 표준편차 환산 (정규분포에서 IQR = 1.349σ)
    spike_rows.append({"tool": tool, "std": p_etch.std(ddof=1), "robust_sd": robust_sd,
                       "ratio": p_etch.std(ddof=1) / robust_sd, "max": p_etch.max(),
                       "rows_gt5": int((p_etch > 5).sum())})

    # ---------------- p.14 가설 1 (구 노트북 코드 그대로) ----------------
    h = d[[SH, "recipe", "recipe_step", "FLOWCOOLPRESSURE"]].dropna()
    pe = h.loc[h[SH] == 1, "FLOWCOOLPRESSURE"].to_numpy(float)
    pn = h.loc[h[SH] != 1, "FLOWCOOLPRESSURE"].to_numpy(float)
    # ① 식각 vs 비식각: 2집단 → Mann-Whitney U (분포가 치우쳐 있어 t검정 대신 순위 기반 검정)
    #    행이 수백만 개면 p값이 무조건 0이 되므로, 집단당 2만 개만 뽑아 검정한다
    se = rng_h1.choice(pe, min(len(pe), 20000), replace=False)
    sn = rng_h1.choice(pn, min(len(pn), 20000), replace=False)
    _, p_mw = stats.mannwhitneyu(se, sn, alternative="two-sided")
    # ② 레시피·스텝 조합별: 3집단 이상 → Kruskal-Wallis H (ANOVA의 순위 버전)
    de = h[h[SH] == 1].copy()
    if len(de) > 50000:
        de = de.iloc[rng_h1.choice(len(de), size=50000, replace=False)]
    de["cond"] = de["recipe"].astype(str) + "_" + de["recipe_step"].astype(str)
    vc = de["cond"].value_counts()
    groups = [g["FLOWCOOLPRESSURE"].to_numpy(float) for _, g in de[de["cond"].isin(vc[vc >= 100].index)].groupby("cond")]
    h_stat, p_kw = stats.kruskal(*groups)
    n_tot, k = sum(len(g) for g in groups), len(groups)
    # 효과 크기 η² = (H - k + 1) / (N - k): p값은 표본이 크면 무조건 작아지므로 '차이의 크기'를 따로 본다
    eta2 = max(0.0, (h_stat - k + 1) / (n_tot - k))
    h1_rows.append({"tool": tool, "med_etch": np.median(pe), "med_nonetch": np.median(pn),
                    "p_mw": p_mw, "H": h_stat, "p_kw": p_kw, "eta2": eta2, "n_cond": k})

    # ---------------- p.15 상관용 표본 ----------------
    # '20대 식각 중 20만 행 균등 표본' → 장비당 1만 행씩
    e = d.loc[d[SH] == 1, SENSORS]
    corr_samples.append(e.iloc[rng_corr.choice(len(e), min(len(e), 10000), replace=False)])
    print(f"  계산 완료: {tool}")
    del d

spk = pd.DataFrame(spike_rows).sort_values("ratio", ascending=False)
h1 = pd.DataFrame(h1_rows)
print("\n[p.11] 냉각 압력 왜곡 배수 (식각 중, 표준편차 ÷ IQR/1.349)")
print(spk.round(3).to_string(index=False))

# ---------------- 결과 대조 ----------------
rows = []
ppt_ratio = {"03M02": 59.8, "02M02": 22.1, "07M02": 12.8, "02M01": 11.5, "09M01": 8.4}
for t, v in ppt_ratio.items():
    if t in set(spk["tool"]):
        rows.append(("p.11", f"{t} 왜곡 배수", v, round(float(spk.set_index('tool').loc[t, 'ratio']), 1), 0.05, ""))
if ALL20:
    q = pd.read_csv(c.INTERIM_DIR / "raw_quality.csv")
    na_sensor_cols = [f"na_{s}" for s in SENSORS]
    shutter_na = int(q[f"na_{SH}"].sum())
    rows += [
        ("p.10", "원천 행 수", 82_189_440, int(q["raw_rows"].sum()), 0, ""),
        ("p.10", "완전 중복 제거 (행)", 5_470, int(q["dup_rows"].sum()), 0, ""),
        ("p.10", "중복 제거 후 (행)", 82_183_970, int(q["rows"].sum()), 0, ""),
        ("p.10", "센서 16개 결측 합계", 0, int(q[na_sensor_cols].sum().sum()), 0, ""),
        ("p.10", "공정 단계 결측 (행)", 616, int(q["na_recipe_step"].sum()), 0, "공정 단계 = recipe_step 컬럼"),
        ("p.10", "셔터 결측 (행)", 1_166, shutter_na, 0, ""),
        ("p.10", "셔터 결측률 %", 0.0014, round(shutter_na / q["raw_rows"].sum() * 100, 4), 0.00005, ""),
        # 스파이크 관측 장비: 그래프와 같은 지표(왜곡 배수)가 정상 기준 1.0배를 넘는 장비
        # = 극단값 때문에 표준편차가 강건 척도보다 부풀려진 장비. (압력 > 5 행이 있는 장비로 세면 15대)
        ("p.11", "압력 스파이크 관측 장비 (대)", 14, int((spk["ratio"] > 1.0).sum()), 0, "왜곡 배수 > 1.0배인 장비"),
        ("p.14", "Mann-Whitney p<0.001 장비", 20, int((h1["p_mw"] < 0.001).sum()), 0, ""),
        ("p.14", "Kruskal-Wallis p<0.001 장비", 20, int((h1["p_kw"] < 0.001).sum()), 0, ""),
        ("구 노트북", "KW H 중앙값", 8585.8, round(float(h1["H"].median()), 1), 0.05, ""),
        ("구 노트북", "η² 중앙값", 0.175, round(float(h1["eta2"].median()), 3), 0.0005, ""),
        ("구 노트북", "η² 최소", 0.04, round(float(h1["eta2"].min()), 2), 0.005, ""),
        ("구 노트북", "η² 최대", 0.83, round(float(h1["eta2"].max()), 2), 0.005, ""),
    ]
    # p.15 Spearman
    cs = pd.concat(corr_samples, ignore_index=True)
    rho = cs.corr(method="spearman")
    cluster = ["ETCHBEAMVOLTAGE", "ETCHBEAMCURRENT", "ETCHSUPPRESSORCURRENT", "ETCHGASCHANNEL1READBACK", "IONGAUGEPRESSURE"]
    vals = [abs(rho.loc[a, b]) for i, a in enumerate(cluster) for b in cluster[i + 1:]]
    rows += [
        ("p.15", "빔·가스·진공 군집 상관 최소", 0.61, round(min(vals), 2), 0.015, "근사: 표본 추출 시드 미상"),
        ("p.15", "빔·가스·진공 군집 상관 최대", 0.92, round(max(vals), 2), 0.015, "근사: 표본 추출 시드 미상"),
        ("p.15", "카운터 3종 상관 최소", 0.45, round(min(abs(rho.loc["ETCHAUXSOURCETIMER", "ETCHAUX2SOURCETIMER"]), abs(rho.loc["ETCHSOURCEUSAGE", "ETCHAUX2SOURCETIMER"])), 2), 0.015, "근사: 표본 추출 시드 미상"),
        ("p.15", "카운터 3종 상관 최대", 0.47, round(max(abs(rho.loc["ETCHAUXSOURCETIMER", "ETCHAUX2SOURCETIMER"]), abs(rho.loc["ETCHSOURCEUSAGE", "ETCHAUX2SOURCETIMER"])), 2), 0.015, "근사: 표본 추출 시드 미상"),
        ("p.15", "냉각유량·PBN 상관", 0.64, round(abs(rho.loc["FLOWCOOLFLOWRATE", "ETCHPBNGASREADBACK"]), 2), 0.015, "근사: 표본 추출 시드 미상"),
    ]
    print("\n[p.15] Spearman 상관행렬 (식각 중 20만 행 표본)")
    print(rho.round(2).to_string())
else:
    print("\n[안내] 장비가 20대가 아니라 p.10 합계·p.14 20/20대·p.15 상관 대조는 건너뜁니다.")
    print(h1.round(4).to_string(index=False))

if rows:
    c.report("06. 원천 품질 · 스파이크 · 가설 1 · 상관 (p.10, p.11, p.14~15)", rows)
