"""
05_convert_raw.py — 원본 4초 CSV → parquet 변환 + 원천 품질 집계 (PPT p.10)
=========================================================================

[무슨 일을 하나요?]
원본 CSV 20개(약 25~30GB)는 읽는 데 오래 걸립니다. 그래서 이 스크립트에서 **딱 한 번만** 읽고,
  ① 원천 행 수 · 완전 중복 행 수 · 컬럼별 결측 수를 세고        → raw_quality.csv
  ② 완전 중복을 지운 데이터를 장비별 parquet로 저장하고          → {장비}.parquet
  ③ 고장 기록 합본과 장비별 기록 범위를 저장합니다              → faults.parquet, manifest.json
06~08 분석 스크립트는 이 parquet만 읽으므로 빠르게 여러 번 돌릴 수 있습니다.

[덤: 출력 폴더 = 모델 입력 형식(interim)]
②③의 파일 이름·컬럼은 저장소 `ml/data/interim/`이 기대하는 형식과 같습니다.
그래서 이 폴더를 interim으로 지정하면 저장소의 `ml/scripts/02_evaluate.py`로 모델 성능(p.33)도 검증할 수 있습니다.

[검증하는 PPT 수치]
- p.9·10 : 원천 82,189,440행 → 완전 중복 5,470행 제거 → 82,183,970행
- p.10   : 결측 센서 16개 0건 · 공정 단계 616행 · 셔터 1,166행 · 셔터 결측률 0.0014%

[실행]  (노트북에서 오래 걸립니다. 켜 두고 다른 일을 하셔도 됩니다.)
  $env:WAFERS_RAW_DIR   = "D:\\phm_data_challenge_2018\\train"
  $env:WAFERS_FAULT_DIR = "D:\\phm_data_challenge_2018\\train\\train_faults"
  $env:WAFERS_INTERIM_DIR = "D:\\wafers\\interim"
  python analysis/05_convert_raw.py
이미 변환된 장비는 건너뜁니다 (중간에 끊겨도 다시 실행하면 이어서 진행).
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

RAW_DIR = Path(os.environ.get("WAFERS_RAW_DIR", "data/raw"))
OUT_DIR = c.INTERIM_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 원본 CSV 이름 예: 03_M02_DC_train.csv → 장비 ID 03M02
files = sorted(glob.glob(str(RAW_DIR / "*_DC_train.csv")))
if not files:
    sys.exit(f"원본 CSV가 없습니다: {RAW_DIR}  (WAFERS_RAW_DIR 환경변수를 확인하세요)")

quality_path = OUT_DIR / "raw_quality.csv"
manifest_path = OUT_DIR / "manifest.json"
quality = pd.read_csv(quality_path).to_dict("records") if quality_path.exists() else []
manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
done = {q["tool"] for q in quality}

for f in files:
    name = Path(f).name
    tool = name[:2] + name[3:6]                      # "03_M02_..." → "03M02"
    if tool in done and (OUT_DIR / f"{tool}.parquet").exists():
        print(f"건너뜀 (이미 변환): {tool}")
        continue
    t0 = time.time()
    # float64 그대로 읽는다: 모델이 학습한 값과 소수점까지 같아야 하고,
    # float32로 줄이면 원래 다른 행이 같은 값으로 뭉개져 중복 수가 달라질 수 있기 때문.
    df = pd.read_csv(f)
    n_raw = len(df)

    # 결측: 컬럼별 NaN 개수 (PPT는 센서 16개 0건, 공정 단계·셔터만 결측이 있다고 보고)
    na = df.isna().sum()

    # 완전 중복: 24개 컬럼 값이 모두 같은 행. 같은 시각인데 값이 다른 행은 지우지 않는다
    # (PPT p.10 "동시각 상이값 임의 평균 금지" → 어느 쪽이 맞는지 알 수 없으므로 둘 다 남김)
    dup_mask = df.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    n_same_time_diff = int(df.loc[~dup_mask].duplicated(["time"]).sum())
    df = df.loc[~dup_mask].sort_values("time", kind="stable").reset_index(drop=True)

    df.to_parquet(OUT_DIR / f"{tool}.parquet", index=False)

    rec = {"tool": tool, "raw_rows": n_raw, "dup_rows": n_dup, "rows": len(df),
           "same_time_diff_rows": n_same_time_diff}
    rec.update({f"na_{col}": int(v) for col, v in na.items()})
    quality = [q for q in quality if q["tool"] != tool] + [rec]
    manifest[tool] = {"raw_rows": n_raw, "dup_rows": n_dup, "rows": len(df),
                      "time_min": float(df["time"].iat[0]), "time_max": float(df["time"].iat[-1])}
    pd.DataFrame(quality).to_csv(quality_path, index=False)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"변환 완료: {tool}  원천 {n_raw:,}행 · 중복 {n_dup:,}행  ({time.time() - t0:.0f}초)")
    del df

# 고장 기록 합본 (저장소 형식: Tool, time, fault_type 컬럼)
faults = c.load_fault_records().rename(columns={"tool": "Tool"})
faults[["Tool", "time", "fault_type", "fault_name"]].to_parquet(OUT_DIR / "faults.parquet", index=False)
print(f"\n저장 위치: {OUT_DIR.resolve()}")
print("다음 단계: python analysis/06_sensor_stats.py")
