"""
common.py — 모든 분석 스크립트가 공유하는 데이터 로드·정의 모듈
=================================================================

[왜 이 파일이 필요한가?]
PPT 수치는 "어떻게 정의했느냐"에 따라 값이 달라집니다.
(예: 고장을 1시간 안에 이어지면 1건으로 볼지, 10분 판단 시점을 어디서부터 만들지)
그래서 정의를 한 곳에 모아 두고, 01~0N 스크립트가 모두 같은 정의를 쓰게 합니다.

[정의의 출처]
아래 상수와 함수는 팀 저장소 `ml/scripts/config.py`, `ml/scripts/data.py`,
`ml/scripts/features.py`의 정의를 그대로 옮긴 것입니다. (모델이 실제로 쓴 정의 = PPT 정의)
저장소 함수를 import하지 않고 직접 옮겨 적은 이유는, 공부할 때 한 파일 안에서
흐름을 끝까지 따라갈 수 있게 하기 위해서입니다.

[입력 데이터 2종]
1) 세그먼트 parquet 20개 (M01_01.parquet ~ M02_10.parquet)
   - 4초 원본 행을 "같은 운전 상태가 이어진 구간" 단위로 묶은 요약본
   - 한 행 = 한 구간: time_start, time_end, n_rows(묶인 4초 행 수), shutter, 센서 mean/min/max
   - 합계 n_rows = 82,183,970 = PPT의 "중복 제거 후 행 수"와 정확히 일치
2) 고장 기록 CSV 20개 (01_M01_train_fault_data.csv ~ 10_M02_...)
   - PHM 2018 원본 그대로: time, fault_name, Tool

[한계 — 꼭 기억할 것]
세그먼트 안의 4초 행 시각은 저장돼 있지 않습니다.
그래서 식각(셔터=1) 행 시각은 "time_start~time_end 사이에 n_rows개를 고르게 배치"해 복원합니다.
구간 안에 짧은 공백이 숨어 있으면 오차가 생기므로, 결과표에 '근사'로 표시합니다.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 0. 경로 설정
#    환경변수로 바꿀 수 있게 해 두면, 로컬(Windows)과 서버에서 코드 수정 없이 돌릴 수 있습니다.
#    PowerShell 예: $env:WAFERS_SEG_DIR = "D:\wafers\segments"
# ---------------------------------------------------------------------------
SEG_DIR = Path(os.environ.get("WAFERS_SEG_DIR", "data/segments"))
FAULT_DIR = Path(os.environ.get("WAFERS_FAULT_DIR", "data/train_faults"))
# 05_convert_raw.py가 만드는 4초 원본 parquet 폴더 (= 저장소 모델 입력 interim 형식)
INTERIM_DIR = Path(os.environ.get("WAFERS_INTERIM_DIR", "data/interim"))
SHUTTER_RAW = "FIXTURESHUTTERPOSITION"       # 원본 CSV의 셔터 컬럼명 (세그먼트에서는 'shutter')


def raw_available() -> bool:
    """4초 원본 parquet 20개가 모두 있으면 True → 근사(세그먼트) 대신 원본으로 정확히 계산한다."""
    return len(glob.glob(str(INTERIM_DIR / "[0-9][0-9]M0[12].parquet"))) == 20

# ---------------------------------------------------------------------------
# 1. 상수 (ml/scripts/config.py 와 동일한 값)
# ---------------------------------------------------------------------------
SECONDS_PER_HOUR = 3600
ROW_SECONDS = 4                    # PHM 원본 기록 주기 = 4초
CHECKPOINT_MINUTES = 10            # 판단 시점 간격 (p.9 "10분 판단 시점")
FRESH_WINDOW_MAX_MINUTES = 30.0    # 최근 30분 내 식각 기록이 있어야 "최신 기록" (p.10)
GAP_EVENT_MINUTES = 30.0           # 30분 이상 끊기면 "기록 공백" (p.10)
GAP_LOOKBACK_HOURS = 24.0          # 장비 기록 시작 후 24h는 이력이 부족해 판단 시점을 만들지 않음
LABEL_WINDOW_HOURS = 24.0          # 예방 경보 지평(24h). 기록 끝 24h 전까지만 판단 시점 생성
POST_FAULT_EXCLUDE_HOURS = 1.0     # 고장 직후 1h는 복구 구간이라 판단 시점에서 제외
FAULT_MERGE_HOURS = 1.0            # 같은 유형 고장이 1h 안에 이어지면 1건 (연타 병합)
FAULT_MIN_ETCHING_MINUTES = 20.0   # 두 기록 사이 식각이 20분 미만이어도 1건 (무가동 연타)
EPISODE_MIN_WALL_HOURS = 24.0      # 직전 고장과 24h 이상 + 식각 6h 이상 떨어져야 "독립 초발"
EPISODE_MIN_ETCHING_HOURS = 6.0
TEST_START_FRAC = 0.70             # 장비별 기간 70~100% = 테스트 구간 (p.30)

FAULT_TYPES = ("pressure_low", "pressure_high", "leak")
COOLING_LOSS_TYPES = ("pressure_low", "leak")      # 냉각손실 = 저압 + 누출 (p.6, p.24)
FAULT_KR = {"pressure_low": "저압", "pressure_high": "고압", "leak": "누출"}


# ---------------------------------------------------------------------------
# 2. 장비 이름 규칙
#    세그먼트 parquet은 "M01_09", 고장 CSV·PPT는 "09M01" 형식입니다.
#    PHM 원본 파일명이 "09_M01_..."이므로 → 번호(09) + 모듈(M01) 순서로 맞춥니다.
#    (부록 p.51의 09M01 고장 146건이 세그먼트 M01_09와 일치하는 것으로 검증함)
# ---------------------------------------------------------------------------
def seg_to_tool_id(seg_name: str) -> str:
    module, number = seg_name.split("_")          # "M01_09" -> ("M01", "09")
    return f"{number}{module}"                     # -> "09M01"


# ---------------------------------------------------------------------------
# 3. 고장 기록 로드
# ---------------------------------------------------------------------------
def fault_type_from_name(name: str) -> str | None:
    """원본 fault_name 문자열을 3가지 유형 코드로 변환한다.
    대소문자가 섞여 있고(FlowCool / Flowcool), 03M02에는 '[NoWaferID]' 꼬리표가 붙은 기록도 있어
    부분 문자열로 판정합니다."""
    s = name.lower()
    if "dropped below limit" in s:
        return "pressure_low"
    if "too high" in s:
        return "pressure_high"
    if "leak" in s:
        return "leak"
    return None


def load_fault_records(fault_dir: Path = FAULT_DIR) -> pd.DataFrame:
    """20개 고장 CSV를 하나로 합친다. 중복 제거는 하지 않는다(원본 건수 확인용)."""
    files = sorted(glob.glob(str(fault_dir / "*train_fault_data.csv")))
    if not files:
        raise FileNotFoundError(f"고장 CSV가 없습니다: {fault_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["fault_type"] = df["fault_name"].map(fault_type_from_name)
    return df.rename(columns={"Tool": "tool"})


# ---------------------------------------------------------------------------
# 4. 세그먼트 로드 + 식각 행 시각 복원
# ---------------------------------------------------------------------------
SEG_BASE_COLS = ["Tool", "time_start", "time_end", "duration_s", "n_rows", "shutter", "recipe", "recipe_step"]


def list_segment_files(seg_dir: Path = SEG_DIR) -> dict[str, str]:
    """{tool_id: 파일경로}. 파일명이 아니라 파일 안의 Tool 값으로 장비를 식별한다
    (업로드 과정에서 파일명 앞에 임의 접두어가 붙어도 안전하도록)."""
    out = {}
    for f in glob.glob(str(seg_dir / "*.parquet")):
        tool_raw = pd.read_parquet(f, columns=["Tool"]).iat[0, 0]
        out[seg_to_tool_id(tool_raw)] = f
    if len(out) != 20:
        print(f"[경고] 장비 parquet {len(out)}개 발견 (기대 20개): {seg_dir}")
    return dict(sorted(out.items()))


def load_segments(path: str, extra_cols: list[str] | None = None) -> pd.DataFrame:
    cols = SEG_BASE_COLS + (extra_cols or [])
    return pd.read_parquet(path, columns=cols).sort_values("time_start", kind="stable").reset_index(drop=True)


def expand_row_times(seg: pd.DataFrame) -> np.ndarray:
    """세그먼트를 4초 행 시각 배열로 복원한다 (근사).

    - 구간이 끊김 없이 이어졌다면 duration_s == (n_rows-1)*4 이고, linspace 결과가 원본과 정확히 같습니다.
    - 구간 안에 숨은 공백이 있으면(약 2~7% 구간) 행을 고르게 펼친 근사값이 됩니다.
    """
    starts = seg["time_start"].to_numpy(np.float64)
    ends = seg["time_end"].to_numpy(np.float64)
    n = seg["n_rows"].to_numpy(np.int64)
    # 각 구간 안에서 0, 1/(n-1), 2/(n-1), ... 1 위치에 행을 놓는다
    seg_idx = np.repeat(np.arange(len(seg)), n)
    pos = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)          # 구간 내 순번 0..n-1
    denom = np.maximum(np.repeat(n, n) - 1, 1)
    return starts[seg_idx] + (ends[seg_idx] - starts[seg_idx]) * pos / denom


def etching_times(seg: pd.DataFrame) -> np.ndarray:
    """식각 중(셔터=1) 4초 행 시각 배열. 모델 정의와 동일하게 shutter == 1만 '실제 깎는 중'으로 본다."""
    return expand_row_times(seg[seg["shutter"] == 1])


# ---------------------------------------------------------------------------
# 5. 고장 기록 → 고장 사건 정제  (ml/scripts/data.py merge_fault_records 와 동일)
# ---------------------------------------------------------------------------
def merge_fault_records(tool_faults: pd.DataFrame, etch_t: np.ndarray | None) -> pd.DataFrame:
    """같은 유형 기록을 '사건'으로 묶는다.

    새 사건으로 인정하는 조건 (둘 다 만족해야 함):
      ① 직전 기록과 1시간 넘게 떨어짐
      ② 두 기록 사이에 식각이 20분(=300행) 이상 있었음
    → 장비가 멈춘 채로 같은 알람이 반복 기록된 것(무가동 연타)을 1건으로 본다.
    etch_t=None 이면 ①만 적용 (부록 p.51 '동일 유형 1시간 병합' 집계용).
    """
    merge_sec = FAULT_MERGE_HOURS * SECONDS_PER_HOUR
    min_etch_rows = int(FAULT_MIN_ETCHING_MINUTES * 60 / ROW_SECONDS)
    frames = []
    for ftype, grp in tool_faults.groupby("fault_type"):
        t = np.sort(grp["time"].to_numpy(np.float64))
        is_new = np.ones(len(t), dtype=bool)
        if len(t) > 1:
            dt_ok = np.diff(t) > merge_sec
            if etch_t is not None and len(etch_t):
                # searchsorted 차이 = 두 시각 사이에 들어 있는 식각 행 수
                etch_between = np.searchsorted(etch_t, t[1:], "right") - np.searchsorted(etch_t, t[:-1], "right")
                is_new[1:] = dt_ok & (etch_between >= min_etch_rows)
            else:
                is_new[1:] = dt_ok
        ev = (pd.DataFrame({"time": t, "ev": np.cumsum(is_new)})
              .groupby("ev")["time"].agg(event_time="min", last_record_time="max", record_count="size")
              .reset_index(drop=True))
        ev.insert(0, "fault_type", ftype)
        frames.append(ev)
    if not frames:
        return pd.DataFrame(columns=["fault_type", "event_time", "last_record_time", "record_count"])
    return pd.concat(frames, ignore_index=True).sort_values("event_time", kind="stable").reset_index(drop=True)


def mark_onset(events: pd.DataFrame, etch_t: np.ndarray | None) -> pd.DataFrame:
    """독립 초발(is_onset) 표시  (data.py mark_fault_episodes 와 동일).
    같은 유형의 직전 사건과 24h 이상 + 식각 6h 이상 떨어져야 '첫 고장(초발)', 아니면 '재발'."""
    events = events.sort_values("event_time", kind="stable").reset_index(drop=True).copy()
    min_wall = EPISODE_MIN_WALL_HOURS * SECONDS_PER_HOUR
    min_etch = int(EPISODE_MIN_ETCHING_HOURS * SECONDS_PER_HOUR / ROW_SECONDS)
    is_onset = np.zeros(len(events), dtype=bool)
    for _, idx in events.groupby("fault_type").groups.items():
        idx = np.sort(np.asarray(idx))
        t = events.loc[idx, "event_time"].to_numpy(np.float64)
        last = events.loc[idx, "last_record_time"].to_numpy(np.float64)
        for k, row_i in enumerate(idx):
            if k == 0:
                is_onset[row_i] = True
                continue
            wall_ok = (t[k] - last[k - 1]) >= min_wall
            if etch_t is not None and len(etch_t):
                n_etch = np.searchsorted(etch_t, t[k], "right") - np.searchsorted(etch_t, last[k - 1], "right")
                is_onset[row_i] = wall_ok and n_etch >= min_etch
            else:
                is_onset[row_i] = wall_ok
    events["is_onset"] = is_onset
    return events


# ---------------------------------------------------------------------------
# 6. 10분 판단 시점(체크포인트) 격자  (data.py build_checkpoint_times + features.py window_age)
# ---------------------------------------------------------------------------
def build_checkpoints(t_min: float, t_max: float, event_times: np.ndarray, etch_t: np.ndarray) -> pd.DataFrame:
    """장비 하나의 10분 판단 시점표를 만든다.

    - 시작: 기록 시작 + 24h 이후 첫 10분 정각 (이력 피처를 만들 최소 기간)
    - 끝:   기록 끝 - 24h (24h 뒤 라벨을 확인할 수 있어야 하므로)
    - 제외: 고장 직후 1h (복구 작업 중이라 판단 대상이 아님)
    - window_age_minutes: 마지막 식각 행 이후 지난 분. 30분 이하면 '최신 기록(fresh)'
    """
    cp_sec = CHECKPOINT_MINUTES * 60.0
    first = np.ceil((t_min + GAP_LOOKBACK_HOURS * SECONDS_PER_HOUR) / cp_sec) * cp_sec
    cp = np.arange(first, t_max - LABEL_WINDOW_HOURS * SECONDS_PER_HOUR, cp_sec)

    ev = np.sort(event_times)
    prev = np.searchsorted(ev, cp, "right") - 1
    h_after = np.where(prev >= 0, (cp - ev[np.clip(prev, 0, None)]) / SECONDS_PER_HOUR, np.nan) if len(ev) else np.full(len(cp), np.nan)
    cp = cp[np.isnan(h_after) | (h_after >= POST_FAULT_EXCLUDE_HOURS)]

    last_etch = np.searchsorted(etch_t, cp, "right") - 1
    age = np.where(last_etch >= 0, (cp - etch_t[np.clip(last_etch, 0, None)]) / 60.0, np.nan) if len(etch_t) else np.full(len(cp), np.nan)

    is_test = cp >= t_min + TEST_START_FRAC * (t_max - t_min)
    return pd.DataFrame({
        "checkpoint_time": cp,
        "window_age_minutes": age,
        "is_fresh": np.isfinite(age) & (age <= FRESH_WINDOW_MAX_MINUTES),
        "is_test": is_test,
    })


def hours_to_next(query: np.ndarray, events: np.ndarray) -> np.ndarray:
    """각 시점 이후(시점 미포함) 첫 사건까지 남은 시간(h). 없으면 NaN."""
    events = np.sort(events)
    if len(events) == 0:
        return np.full(len(query), np.nan)
    i = np.searchsorted(events, query, "right")
    ok = i < len(events)
    out = np.full(len(query), np.nan)
    out[ok] = (events[i[ok]] - query[ok]) / SECONDS_PER_HOUR
    return out


def hours_since_prev(query: np.ndarray, events: np.ndarray) -> np.ndarray:
    """각 시점 이전(시점 포함) 마지막 사건 이후 경과 시간(h). 없으면 NaN."""
    events = np.sort(events)
    if len(events) == 0:
        return np.full(len(query), np.nan)
    i = np.searchsorted(events, query, "right") - 1
    ok = i >= 0
    out = np.full(len(query), np.nan)
    out[ok] = (query[ok] - events[i[ok]]) / SECONDS_PER_HOUR
    return out


# ---------------------------------------------------------------------------
# 7. 전체 장비 일괄 준비 (여러 스크립트가 같은 결과를 쓰므로 캐시 저장)
# ---------------------------------------------------------------------------
CACHE_DIR = Path(os.environ.get("WAFERS_CACHE_DIR", "analysis_cache"))


def load_raw_tool(tool: str, columns: list[str] | None = None) -> pd.DataFrame:
    """05_convert_raw.py가 저장한 4초 원본(중복 제거됨) 1대를 읽는다."""
    return pd.read_parquet(INTERIM_DIR / f"{tool}.parquet", columns=columns)


def build_all(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """반환: (events, checkpoints, tool_info)
    - events: 정제된 고장 사건 (모델 정의) + 장비·초발 표시
    - checkpoints: 20대 10분 판단 시점 + 라벨(hours_to_*, hours_since_fault_any)
    - tool_info: 장비별 기록 시작/끝, 4초 행 수, 식각 행 수
    처음 실행 시 수 분 걸리고, 이후에는 analysis_cache/에서 바로 읽는다.
    """
    use_raw = raw_available()
    cache = CACHE_DIR / ("raw" if use_raw else "segments")   # 원본/세그먼트 결과를 섞지 않도록 폴더 분리
    cache.mkdir(parents=True, exist_ok=True)
    paths = [cache / n for n in ("events.parquet", "checkpoints.parquet", "tool_info.parquet")]
    print(f"[데이터 원천] {'4초 원본 (정확)' if use_raw else '세그먼트 요약 (근사)'}")
    if not force and all(p.exists() for p in paths):
        return tuple(pd.read_parquet(p) for p in paths)  # type: ignore[return-value]

    records = load_fault_records()
    # 같은 시각·같은 유형이 두 줄 기록된 완전 중복은 먼저 제거 (data.py drop_duplicates와 동일)
    records = records.drop_duplicates(["tool", "time", "fault_type"])
    ev_all, cp_all, info = [], [], []
    tools = (sorted(Path(p).stem for p in glob.glob(str(INTERIM_DIR / "[0-9][0-9]M0[12].parquet")))
             if use_raw else list(list_segment_files().items()))
    for item in tools:
        if use_raw:
            tool = item
            raw = load_raw_tool(tool, ["time", SHUTTER_RAW])
            etch_t = raw.loc[raw[SHUTTER_RAW] == 1, "time"].to_numpy(np.float64)
            t_min, t_max, n_rows = float(raw["time"].iat[0]), float(raw["time"].iat[-1]), len(raw)
        else:
            tool, path = item
            seg = load_segments(path)
            etch_t = etching_times(seg)
            t_min, t_max = float(seg["time_start"].iat[0]), float(seg["time_end"].iat[-1])
            n_rows = int(seg["n_rows"].sum())

        events = mark_onset(merge_fault_records(records[records["tool"] == tool], etch_t), etch_t)
        events.insert(0, "tool", tool)
        # PPT p.23 "센서 기간 내 고장 사건": 센서 기록 범위 밖(기록 시작 전·끝난 뒤)에 찍힌 고장은
        # 센서로 볼 수 없으므로 집계에서 뺀다. 단, 판단 시점 제외(고장 직후 1h)에는 모든 사건을 쓴다.
        events["in_sensor_period"] = (events["event_time"] >= t_min) & (events["event_time"] <= t_max)
        ev_all.append(events)

        cp = build_checkpoints(t_min, t_max, events["event_time"].to_numpy(np.float64), etch_t)
        cpt = cp["checkpoint_time"].to_numpy()
        cp["hours_to_fault"] = hours_to_next(cpt, events["event_time"].to_numpy(np.float64))
        for ft in FAULT_TYPES:
            cp[f"hours_to_{ft}"] = hours_to_next(cpt, events.loc[events.fault_type == ft, "event_time"].to_numpy(np.float64))
        cp["hours_since_fault_any"] = hours_since_prev(cpt, events["event_time"].to_numpy(np.float64))
        cp.insert(0, "tool", tool)
        cp_all.append(cp)

        info.append({"tool": tool, "time_min": t_min, "time_max": t_max,
                     "rows": n_rows, "etch_rows": int(len(etch_t))})
        print(f"  준비 완료: {tool} (사건 {len(events)}건, 판단 시점 {len(cp):,}개)")

    out = (pd.concat(ev_all, ignore_index=True), pd.concat(cp_all, ignore_index=True), pd.DataFrame(info))
    for df, p in zip(out, paths):
        df.to_parquet(p, index=False)
    return out


# ---------------------------------------------------------------------------
# 8. PPT 값 vs 계산값 대조표 출력
# ---------------------------------------------------------------------------
def _fmt(v) -> str:
    """표 출력용: 정수는 천 단위 쉼표, 소수는 유효숫자 그대로, 없으면 '-'."""
    if v is None:
        return "-"
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer() and abs(v) >= 100):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):g}"
    return str(v)


def report(title: str, rows: list[tuple]) -> pd.DataFrame:
    """rows: (슬라이드, 항목, PPT값, 계산값, 허용오차, 비고)
    판정 기호:
      ✅ 허용오차 안 (PPT는 소수 첫째 자리 반올림이라 0.05 정도의 오차는 같은 값)
      ≈  비고가 '근사'로 시작하고 상대오차 0.5% 이내 → 세그먼트 복원 오차로 설명되는 차이
      ❌ 그 밖의 차이 → 정의가 다르거나 PPT 수치에 문제가 있을 수 있음
      ➖ PPT값 없음 (참고용)
    PPT값이 문자열이면(예: "미확정") 결론이 같은지만 본다 → 같으면 ✅, 다르면 ❌.
    정의를 추정한 항목은 숫자보다 '결론이 같은가'가 검증의 핵심이기 때문."""
    out = []
    for slide, item, ppt, calc, tol, note in rows:
        if ppt is None:
            mark = "➖"
        elif isinstance(ppt, str):
            mark = "✅" if str(calc) == ppt else "❌"
        elif abs(float(calc) - float(ppt)) <= tol:
            mark = "✅"
        elif note.startswith("근사") and abs(float(calc) - float(ppt)) <= abs(float(ppt)) * 0.005:
            mark = "≈"
        else:
            mark = "❌"
        out.append({"슬라이드": slide, "항목": item, "PPT": _fmt(ppt), "계산": _fmt(calc), "판정": mark, "비고": note})
    df = pd.DataFrame(out)
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")
    print(df.to_string(index=False))
    return df
