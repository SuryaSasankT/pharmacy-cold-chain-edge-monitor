"""Alarm logic shared by the evaluation and the device.

Model alarms: an alarm opens when the class probability stays at or above `threshold` for
`k_on` consecutive minutes, and closes after `k_off` consecutive minutes below `threshold / 2`.
Separate alarms run for "excursion" (stock at risk) and "sensor_fault" (check the probe).

Baseline: the rule many standalone data loggers use, an alarm when the reading stays above 8 C for
`minutes` consecutive readings. A missing reading does not count as above the limit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AlarmState:
    threshold: float
    k_on: int = 3
    k_off: int = 10
    active: bool = False
    _above: int = 0
    _below: int = 0

    def update(self, p: float) -> str | None:
        """Feed one probability; return 'open' or 'close' when the alarm changes state."""
        if np.isnan(p):
            return None
        if not self.active:
            self._above = self._above + 1 if p >= self.threshold else 0
            if self._above >= self.k_on:
                self.active, self._below = True, 0
                return "open"
        else:
            self._below = self._below + 1 if p < self.threshold / 2 else 0
            if self._below >= self.k_off:
                self.active, self._above = False, 0
                return "close"
        return None


def alarm_onsets(prob: np.ndarray, threshold: float, k_on: int = 3, k_off: int = 10) -> np.ndarray:
    """Minute indices where a model alarm opens, for one fridge's probability series."""
    state, out = AlarmState(threshold, k_on, k_off), []
    for i, p in enumerate(prob):
        if state.update(float(p)) == "open":
            out.append(i)
    return np.array(out, dtype=int)


def threshold_onsets(readings: np.ndarray, limit: float = 8.0, minutes: int = 10, rearm: int = 30) -> np.ndarray:
    """Minute indices where the 'above limit for N readings' baseline alarm fires. After firing it
    re-arms once readings have been back at or below the limit for `rearm` minutes."""
    out, run, calm, armed = [], 0, 0, True
    for i, r in enumerate(readings):
        above = (not np.isnan(r)) and r > limit
        run = run + 1 if above else 0
        calm = 0 if above else calm + 1
        if armed and run >= minutes:
            out.append(i)
            armed = False
        if not armed and calm >= rearm:
            armed = True
    return np.array(out, dtype=int)


@dataclass
class Outcome:
    method: str
    incidents: int = 0
    detected: int = 0
    breaches: int = 0
    caught_before_breach: int = 0
    lead_minutes: list = field(default_factory=list)       # breach time minus alarm time
    minutes_from_start: list = field(default_factory=list)
    false_alarms: int = 0
    false_alarms_during_sensor_fault: int = 0
    sensor_faults: int = 0
    sensor_faults_flagged: int = 0
    fridge_weeks: float = 0.0
    by_kind: dict = field(default_factory=dict)            # incident type -> [incidents, detected, breaches, before, leads]

    def kind_rows(self) -> list[dict]:
        rows = []
        for kind, (n, det, br, before, leads) in sorted(self.by_kind.items()):
            rows.append({"method": self.method, "incident_type": kind, "incidents": n,
                         "detected_share": round(det / max(n, 1), 3), "breaches": br,
                         "alarm_before_breach_share": round(before / max(br, 1), 3) if br else None,
                         "median_lead_minutes": round(float(np.median(leads)), 1) if leads else None})
        return rows

    def summary(self) -> dict:
        lead = np.array(self.lead_minutes, float)
        return {
            "method": self.method,
            "incidents": self.incidents,
            "detected_share": round(self.detected / max(self.incidents, 1), 3),
            "breaches": self.breaches,
            "alarm_before_breach_share": round(self.caught_before_breach / max(self.breaches, 1), 3),
            "median_lead_minutes": round(float(np.median(lead)), 1) if len(lead) else None,
            "median_minutes_from_start": round(float(np.median(self.minutes_from_start)), 1)
            if self.minutes_from_start else None,
            "false_alarms_per_fridge_week": round(self.false_alarms / max(self.fridge_weeks, 1e-9), 3),
            "false_alarms_from_sensor_faults": self.false_alarms_during_sensor_fault,
            "sensor_faults": self.sensor_faults,
            "sensor_faults_flagged_share": round(self.sensor_faults_flagged / max(self.sensor_faults, 1), 3)
            if self.sensor_faults else None,
        }


def score(method: str, onsets_by_fridge: dict, events, minutes_by_fridge: dict,
          sensor_onsets_by_fridge: dict | None = None, grace: int = 30) -> Outcome:
    """Match alarm onsets to incidents. `events` is a DataFrame from simulate.simulate_fleet."""
    out = Outcome(method)
    for fid, n in minutes_by_fridge.items():
        out.fridge_weeks += n / (7 * 1440)
        ev = events[events.fridge_id == fid]
        onsets = np.asarray(onsets_by_fridge.get(fid, []), dtype=int)
        used = np.zeros(len(onsets), bool)
        for e in ev.itertuples():
            window = (onsets >= e.start) & (onsets <= e.recovered + grace)
            if e.kind == "sensor_fault":
                out.sensor_faults += 1
                out.false_alarms_during_sensor_fault += int(window.sum())
                if sensor_onsets_by_fridge is not None:
                    so = np.asarray(sensor_onsets_by_fridge.get(fid, []), dtype=int)
                    out.sensor_faults_flagged += int(((so >= e.start) & (so <= e.recovered)).any())
                continue
            out.incidents += 1
            k = out.by_kind.setdefault(e.kind, [0, 0, 0, 0, []])
            k[0] += 1
            used |= window
            hits = onsets[window]
            has_breach = e.breach is not None and e.breach == e.breach      # not None, not NaN
            if len(hits):
                out.detected += 1
                k[1] += 1
                first = int(hits.min())
                out.minutes_from_start.append(first - e.start)
                if has_breach:
                    out.lead_minutes.append(int(e.breach) - first)
                    k[4].append(int(e.breach) - first)
            if has_breach:
                out.breaches += 1
                k[2] += 1
                if len(hits) and hits.min() <= e.breach:
                    out.caught_before_breach += 1
                    k[3] += 1
        out.false_alarms += int((~used).sum())        # includes alarms raised by sensor faults
    return out
