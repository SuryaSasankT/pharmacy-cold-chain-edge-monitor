"""Tables for the Power BI report, built from the held-out test fleet.

fridge_minute      every minute of every test fridge: reading, air and product temperature, label,
                   model probabilities (one row per minute)
incidents          each incident with its breach time and when each method first alarmed
alarms             every alarm each method raised, marked justified or false, with what was happening
method_summary     headline comparison (from results/tables/alarm_evaluation.csv)
method_by_incident detection and warning time by incident type
edge_benchmark     model size, speed and agreement after export
fridges            one row per test fridge (links the minute, incident and alarm tables)
methods            the three alarm methods in display order (links the alarm and comparison tables)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from coldchain import config

METHOD_NAMES = {"logger": "Logger rule", "gbm": "Gradient boosting", "cnn": "1-D CNN"}


def _label(kind: str) -> str:
    return kind.replace("_", " ").capitalize() if kind else kind


def _short(method: str) -> str:
    return next(n for n in METHOD_NAMES.values() if method.startswith(n))


def run() -> dict[str, int]:
    te = pd.read_parquet(config.STAGE / "test_minutes.parquet")
    ev = pd.read_parquet(config.STAGE / "test_events.parquet")
    probs = pd.read_parquet(config.STAGE / "test_probabilities.parquet")
    onsets = pd.read_pickle(config.STAGE / "test_alarm_onsets.pkl")
    out = config.EXPORT_DIR
    out.mkdir(parents=True, exist_ok=True)

    te = te.copy()
    te["minute"] = te.groupby("fridge_id").cumcount()
    fm = te.merge(probs[["fridge_id", "minute", "gbm_excursion", "gbm_sensor_fault", "cnn_excursion"]],
                  on=["fridge_id", "minute"], how="left")
    fm["date"] = fm.ts.dt.date
    fm.drop(columns=["door_open"]).to_parquet(out / "fridge_minute.parquet", index=False)

    start_ts = te.groupby("fridge_id").ts.min()
    inc = ev.copy()
    inc["incident_id"] = inc.fridge_id + "-" + inc.start.astype(str)
    for key, name in METHOD_NAMES.items():
        first = []
        for e in inc.itertuples():
            o = np.asarray(onsets[key].get(e.fridge_id, []), dtype=int)
            hit = o[(o >= e.start) & (o <= e.recovered + 30)]
            first.append(int(hit.min()) if len(hit) else np.nan)
        inc[f"{key}_alarm_minute"] = first
        inc[f"{key}_minutes_from_start"] = inc[f"{key}_alarm_minute"] - inc.start
        inc[f"{key}_lead_minutes"] = inc.breach - inc[f"{key}_alarm_minute"]
    inc["start_ts"] = [start_ts[f] + pd.Timedelta(minutes=int(s)) for f, s in zip(inc.fridge_id, inc.start)]
    inc["breach_ts"] = [start_ts[f] + pd.Timedelta(minutes=int(b)) if b == b and b is not None else pd.NaT
                        for f, b in zip(inc.fridge_id, inc.breach)]
    inc["duration_hours"] = ((inc.recovered - inc.start) / 60).round(2)
    inc["incident_type"] = inc.kind.map(_label)
    inc.to_parquet(out / "incidents.parquet", index=False)

    rows = []
    label = te.set_index(["fridge_id", "minute"])
    for key, name in METHOD_NAMES.items():
        for fid, mins in onsets[key].items():
            e = ev[ev.fridge_id == fid]
            for m in np.asarray(mins, dtype=int):
                match = e[(e.start <= m) & (m <= e.recovered + 30)]
                kind = match.kind.iloc[0] if len(match) else ""
                justified = bool(len(match)) and kind != "sensor_fault"
                row = label.loc[(fid, m)]
                context = (_label(kind) if len(match) else
                           ("Air above 8 C (door or defrost)" if row.air_temp_c > config.SAFE_HIGH_C else "Normal operation"))
                rows.append({"method": name, "fridge_id": fid, "minute": int(m), "ts": row.ts,
                             "justified": int(justified), "context": context,
                             "reading_c": row.reading_c, "product_temp_c": row.product_temp_c})
    pd.DataFrame(rows).to_parquet(out / "alarms.parquet", index=False)

    for src, dst in [("alarm_evaluation.csv", "method_summary"), ("alarm_evaluation_by_incident.csv", "method_by_incident"),
                     ("edge_benchmark.csv", "edge_benchmark")]:
        df = pd.read_csv(config.TABLES / src)
        if "method" in df:
            df["method_short"] = df.method.map(_short)
        if "incident_type" in df:
            df["incident_type"] = df.incident_type.map(_label)
        df.to_parquet(out / f"{dst}.parquet", index=False)

    fr = te.groupby("fridge_id").agg(minutes=("ts", "size"), first_ts=("ts", "min")).reset_index()
    fr["incidents"] = fr.fridge_id.map(ev[ev.kind != "sensor_fault"].groupby("fridge_id").size()).fillna(0).astype(int)
    fr["sensor_faults"] = fr.fridge_id.map(ev[ev.kind == "sensor_fault"].groupby("fridge_id").size()).fillna(0).astype(int)
    fr.to_parquet(out / "fridges.parquet", index=False)
    pd.DataFrame({"method": list(METHOD_NAMES.values()), "method_order": range(1, 4)}).to_parquet(
        out / "methods.parquet", index=False)
    return {p.stem: len(pd.read_parquet(p)) for p in sorted(out.glob("*.parquet"))}


if __name__ == "__main__":
    for k, v in run().items():
        print(f"  {k:<20} {v:>9,} rows")
