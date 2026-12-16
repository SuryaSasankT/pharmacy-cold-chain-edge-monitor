"""Real sensor behaviour from the Intel Berkeley Research Lab deployment (54 motes, Feb-Apr 2004).

The lab data is not fridge data. It is used for what it shows about cheap wireless temperature sensors:
  noise      minute-to-minute measurement noise of healthy sensors
  faults     what readings look like when a sensor fails (battery voltage sags -> impossible values)
  dropouts   how long readings go missing

These three "banks" are sampled by the fridge simulator so the simulated readings carry real sensor
imperfections. Output: data/stage/sensor_bank.npz and results/tables/intel_profile.json.
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd

from coldchain import config

COLS = ["date", "time", "epoch", "moteid", "temperature", "humidity", "light", "voltage"]


def download() -> None:
    config.RAW.mkdir(parents=True, exist_ok=True)
    for url in (config.INTEL_URL, config.INTEL_LOCS_URL):
        dest = config.RAW / url.rsplit("/", 1)[1]
        if not dest.exists():
            urllib.request.urlretrieve(url, dest)
            print(f"saved {dest}")


def load() -> pd.DataFrame:
    df = pd.read_csv(config.RAW / "data.txt.gz", sep=r"\s+", header=None, names=COLS, on_bad_lines="skip")
    df = df.dropna(subset=["moteid", "temperature"])
    df = df[df.moteid.between(1, 58)].copy()          # a handful of rows carry corrupt mote ids
    df["moteid"] = df.moteid.astype(int)
    df["ts"] = pd.to_datetime(df.date + " " + df.time, format="mixed", errors="coerce")
    return df.dropna(subset=["ts"]).sort_values(["moteid", "ts"]).reset_index(drop=True)


def per_minute(df: pd.DataFrame) -> pd.DataFrame:
    """One row per mote per minute (mean of readings); minutes with no reading stay missing."""
    out = []
    for mote, g in df.groupby("moteid"):
        s = g.set_index("ts")[["temperature", "voltage"]].resample("1min").mean()
        s["moteid"] = mote
        out.append(s)
    return pd.concat(out).reset_index()


def noise_bank(minute: pd.DataFrame, length: int = 120, max_chunks: int = 4000, seed: int = 11) -> np.ndarray:
    """Chunks of healthy-sensor residuals: reading minus a centred 31-minute rolling median.
    Readings go missing often, so gaps of up to 3 minutes are filled by linear interpolation
    and a chunk is kept when at least 90% of its minutes had a real reading."""
    rng = np.random.default_rng(seed)
    lo, hi = config.PLAUSIBLE_ROOM_C
    chunks = []
    for _, g in minute.groupby("moteid"):
        healthy = g.temperature.where(g.voltage.ge(config.HEALTHY_MIN_VOLTAGE) & g.temperature.between(lo, hi))
        resid = healthy - healthy.rolling(31, center=True, min_periods=15).median()
        filled = resid.interpolate(limit=3, limit_area="inside").to_numpy()
        real = resid.notna().to_numpy()
        for start in range(0, len(filled) - length, length):
            seg = filled[start:start + length]
            if not np.isnan(seg).any() and real[start:start + length].mean() >= 0.9:
                chunks.append(seg)
    chunks = np.array(chunks, dtype=np.float32)
    if len(chunks) > max_chunks:
        chunks = chunks[rng.choice(len(chunks), max_chunks, replace=False)]
    return chunks


def fault_bank(minute: pd.DataFrame, after: int = 180, quiet: int = 60) -> np.ndarray:
    """Real failure episodes: the first `after` minutes of readings once a mote starts reporting
    impossible values (above 50 C) after at least `quiet` minutes without any. Failing sensors
    flicker between plausible and impossible values, so only the first entry counts as an onset.
    Gaps inside an episode are filled by carrying the last reading forward."""
    episodes = []
    for _, g in minute.groupby("moteid"):
        t = g.temperature.to_numpy()
        bad = np.nan_to_num(t, nan=0.0) > 50
        recent_bad = pd.Series(bad).rolling(quiet, min_periods=1).max().shift(1, fill_value=0).to_numpy() > 0
        onsets = np.flatnonzero(bad & ~recent_bad)
        for o in onsets:
            seg = pd.Series(t[o:o + after]).ffill().to_numpy()
            if len(seg) == after and not np.isnan(seg).any() and (seg > 50).mean() > 0.5:
                episodes.append(seg)
    return np.array(episodes, dtype=np.float32)


def gap_bank(minute: pd.DataFrame) -> np.ndarray:
    """Lengths (minutes) of runs of missing minutes between readings, healthy period only."""
    gaps = []
    for _, g in minute.groupby("moteid"):
        ok = g.voltage.ge(config.HEALTHY_MIN_VOLTAGE)
        miss = g.temperature.isna().to_numpy()
        first, last = np.flatnonzero(ok.to_numpy())[[0, -1]] if ok.any() else (0, -1)
        miss = miss[first:last + 1]
        if not len(miss):
            continue
        edges = np.diff(np.r_[0, miss.astype(int), 0])
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        gaps.extend((ends - starts).tolist())
    return np.array(gaps, dtype=np.int32)


def profile(df: pd.DataFrame, minute: pd.DataFrame, noise: np.ndarray, faults: np.ndarray,
            gaps: np.ndarray) -> dict:
    bands = pd.cut(df.voltage, [0, 2.2, 2.3, 2.4, 2.5, 3.5])
    by_band = df.groupby(bands, observed=True)["temperature"].agg(
        readings="size", share_above_50c=lambda s: (s > 50).mean())
    covered = minute.temperature.notna().mean()
    return {
        "readings": int(len(df)), "motes": int(df.moteid.nunique()),
        "first": str(df.ts.min()), "last": str(df.ts.max()),
        "share_readings_above_50c": round(float((df.temperature > 50).mean()), 4),
        "share_missing_voltage": round(float(df.voltage.isna().mean()), 4),
        "by_voltage_band": {str(k): {"readings": int(v.readings), "share_above_50c": round(float(v.share_above_50c), 4)}
                            for k, v in by_band.iterrows()},
        "minutes_with_a_reading": round(float(covered), 4),
        "noise_chunks": int(len(noise)), "noise_std_c": round(float(np.std(noise)), 4),
        "noise_p99_abs_c": round(float(np.quantile(np.abs(noise), 0.99)), 4),
        "fault_episodes": int(len(faults)),
        "gap_runs": int(len(gaps)), "gap_median_min": float(np.median(gaps)),
        "gap_p95_min": float(np.quantile(gaps, 0.95)), "gap_max_min": int(gaps.max()),
    }


def build() -> dict:
    df = load()
    minute = per_minute(df)
    noise, faults, gaps = noise_bank(minute), fault_bank(minute), gap_bank(minute)
    config.STAGE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.STAGE / "sensor_bank.npz", noise=noise, faults=faults, gaps=gaps)
    prof = profile(df, minute, noise, faults, gaps)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    (config.TABLES / "intel_profile.json").write_text(json.dumps(prof, indent=2))
    return prof


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
