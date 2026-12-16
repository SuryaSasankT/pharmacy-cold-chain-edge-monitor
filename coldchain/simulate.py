"""Pharmacy fridge simulator with real sensor imperfections.

Each fridge is a small thermal model stepped once a minute. The air temperature follows:

    dT = (T_ambient - T) / tau_leak                   heat leaking in through the walls
         - cooling_rate              (compressor on)  thermostat: on above setpoint + band, off below
         + door_k * (T_ambient - T)  (door open)      openings during pharmacy hours
         + defrost_rate              (defrost)        every 6-8 h the compressor pauses and a heater runs

The probe reads the air (with a short lag). The stock itself has thermal mass, so the product
temperature follows the air with a 30-60 minute lag. Door openings and defrost cycles push the AIR
above 8 C for a few minutes without warming the product much; this is the main source of nuisance
alarms for simple loggers. Excursions and the 8 C breach are defined on the PRODUCT temperature.

Incidents that put stock at risk ("excursion"):
    compressor_failure   compressor never restarts until repaired (6-20 h)
    power_outage         compressor and controls off for 1-6 h
    door_ajar            door left partly open for 1-5 h; the compressor runs but cannot keep up

Any other period with the product above 8 C for 10+ minutes (for example very heavy door traffic) is
also labelled an excursion ("door_traffic"): what matters for stock is the temperature, not the cause.

Sensor faults ("sensor_fault") replace the readings with a real failure episode from the Intel Lab
motes while the true temperature stays normal. Missing readings use real dropout lengths.

Every minute carries the air and product temperatures, the reading the device sees (NaN when missing)
and a label.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from coldchain import config


@dataclass
class FridgeParams:
    setpoint: float
    band: float
    tau_leak: float        # minutes
    cooling_rate: float    # C per minute while the compressor runs
    door_rate: float       # openings per hour during opening hours
    door_k: float          # fraction of the inside-outside gap closed per minute of open door
    defrost_every: int     # minutes
    defrost_rate: float    # C per minute added during defrost
    ambient: float
    sensor_lag: float      # air probe time constant (minutes)
    tau_product: float     # product thermal time constant (minutes): vials and boxes lag the air

    @staticmethod
    def sample(rng: np.random.Generator) -> "FridgeParams":
        return FridgeParams(
            setpoint=rng.uniform(4.3, 5.5), band=rng.uniform(0.7, 1.1), tau_leak=rng.uniform(220, 420),
            cooling_rate=rng.uniform(0.18, 0.32), door_rate=rng.uniform(2, 6), door_k=rng.uniform(0.03, 0.06),
            defrost_every=int(rng.integers(360, 480)), defrost_rate=rng.uniform(0.04, 0.07),
            ambient=rng.uniform(20, 25), sensor_lag=rng.uniform(1.5, 4.0), tau_product=rng.uniform(30, 60))


@dataclass
class Bank:
    noise: np.ndarray
    faults: np.ndarray
    gaps: np.ndarray

    @staticmethod
    def load() -> "Bank":
        b = np.load(config.STAGE / "sensor_bank.npz")
        return Bank(b["noise"], b["faults"], np.clip(b["gaps"], 1, 120))


INCIDENTS = ("compressor_failure", "power_outage", "door_ajar")


def plan_incidents(days: int, rng: np.random.Generator, rate_per_day: float) -> list[dict]:
    """Non-overlapping incidents and sensor faults scattered over the simulated period."""
    minutes = days * 1440
    events, busy = [], np.zeros(minutes, bool)
    n = rng.poisson(rate_per_day * days)
    for _ in range(n):
        kind = rng.choice(INCIDENTS + ("sensor_fault",), p=[0.3, 0.25, 0.25, 0.2])
        length = {"compressor_failure": rng.integers(360, 1200), "power_outage": rng.integers(60, 360),
                  "door_ajar": rng.integers(60, 300), "sensor_fault": 180}[kind]
        start = int(rng.integers(720, minutes - length - 720))   # keep the first and last 12 h clean
        span = slice(max(0, start - 360), min(minutes, start + length + 720))
        if busy[span].any():
            continue
        busy[span] = True
        events.append({"kind": str(kind), "start": start, "end": start + int(length),
                       "severity": float(rng.uniform(0.35, 1.0))})
    return sorted(events, key=lambda e: e["start"])


def simulate_fridge(fridge_id: str, days: int, seed: int, bank: Bank, rate_per_day: float = 0.35,
                    missing_rate: float = 0.03, start: str = "2026-01-05") -> tuple[pd.DataFrame, list[dict]]:
    rng = np.random.default_rng(seed)
    p = FridgeParams.sample(rng)
    events = plan_incidents(days, rng, rate_per_day)
    n = days * 1440
    times = pd.date_range(start, periods=n, freq="1min")
    hour = times.hour.to_numpy()
    weekday = times.weekday.to_numpy()
    open_hours = (hour >= 8) & (hour < 20) & (weekday < 6)
    door_open = np.zeros(n)
    p_open = p.door_rate / 60.0
    for i in np.flatnonzero(open_hours & (rng.random(n) < p_open)):
        door_open[i] = min(1.0, door_open[i] + rng.uniform(0.15, 1.0))   # fraction of the minute open

    state = np.array(["normal"] * n, dtype=object)
    kind_of = np.array([""] * n, dtype=object)
    compressor_dead = np.zeros(n, bool)
    door_leak = np.zeros(n)
    for e in events:
        s, t = e["start"], e["end"]
        kind_of[s:t] = e["kind"]
        if e["kind"] in ("compressor_failure", "power_outage"):
            compressor_dead[s:t] = True
        elif e["kind"] == "door_ajar":
            door_leak[s:t] = 0.004 + 0.012 * e["severity"]

    T = p.setpoint + rng.normal(0, 0.3)
    probe = product = T
    on = False
    air_t = np.empty(n)
    true_t = np.empty(n)        # product temperature: what matters for the stock
    probe_t = np.empty(n)
    next_defrost = int(rng.integers(0, p.defrost_every))
    defrost_left = 0
    for i in range(n):
        if i == next_defrost:
            defrost_left = int(rng.integers(18, 28))
            next_defrost += p.defrost_every
        dT = (p.ambient - T) / p.tau_leak
        dT += (p.door_k * door_open[i] + door_leak[i]) * (p.ambient - T)
        if defrost_left > 0:
            dT += p.defrost_rate
            defrost_left -= 1
            on = False
        elif compressor_dead[i]:
            on = False
        else:
            if T > p.setpoint + p.band:
                on = True
            elif T < p.setpoint - p.band:
                on = False
            if on:
                dT -= p.cooling_rate
        T += dT
        probe += (T - probe) / p.sensor_lag
        product += (T - product) / p.tau_product
        air_t[i] = T
        true_t[i] = product
        probe_t[i] = probe

    # label excursion minutes: from incident start until the true temperature is back inside range
    for e in events:
        if e["kind"] == "sensor_fault":
            continue
        s, t = e["start"], e["end"]
        back = t
        while back < n and true_t[back] > config.SAFE_HIGH_C - 0.5:
            back += 1
        state[s:back] = "excursion"
        breach = np.flatnonzero(true_t[s:back] > config.SAFE_HIGH_C)
        e["breach"] = int(s + breach[0]) if len(breach) else None
        e["recovered"] = int(back)
        e["peak_c"] = float(true_t[s:back].max())

    # an excursion is defined by product temperature, not cause: any other period with the product
    # above 8 C for 10+ minutes is an excursion too
    hot = (true_t > config.SAFE_HIGH_C) & (state == "normal")
    edges = np.diff(np.r_[0, hot.astype(int), 0])
    for s_, t_ in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if t_ - s_ < 10:
            continue
        back = t_
        while back < n and true_t[back] > config.SAFE_HIGH_C - 0.5:
            back += 1
        state[s_:back] = "excursion"
        kind_of[s_:back] = "door_traffic"
        events.append({"kind": "door_traffic", "start": int(s_), "end": int(t_), "severity": 0.0,
                       "breach": int(s_), "recovered": int(back), "peak_c": float(true_t[s_:back].max())})
    events.sort(key=lambda e: e["start"])

    # readings: probe temperature + real sensor noise, real faults, real dropout lengths
    reading = probe_t.copy()
    noise = np.concatenate(bank.noise[rng.integers(0, len(bank.noise), n // bank.noise.shape[1] + 1)])[:n]
    reading += noise
    for e in events:
        if e["kind"] == "sensor_fault":
            ep = bank.faults[rng.integers(0, len(bank.faults))]
            s = e["start"]
            reading[s:s + len(ep)] = ep[: min(len(ep), n - s)]
            state[s:s + len(ep)] = "sensor_fault"
            e["breach"], e["recovered"], e["peak_c"] = None, s + len(ep), float(true_t[s:s + len(ep)].max())
    i = 0
    while i < n:
        if rng.random() < missing_rate / 2.0:
            g = int(bank.gaps[rng.integers(0, len(bank.gaps))])
            reading[i:i + g] = np.nan
            i += g
        i += 1

    df = pd.DataFrame({"fridge_id": fridge_id, "ts": times, "air_temp_c": air_t.round(3),
                       "product_temp_c": true_t.round(3),
                       "reading_c": np.round(reading, 3), "label": state, "incident": kind_of,
                       "door_open": door_open.round(2)})
    for e in events:
        e["fridge_id"] = fridge_id
    return df, events


def simulate_fleet(n_fridges: int, days: int, seed: int, prefix: str, bank: Bank | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    bank = bank or Bank.load()
    frames, events = [], []
    for k in range(n_fridges):
        df, ev = simulate_fridge(f"{prefix}{k:03d}", days, seed * 1000 + k, bank)
        frames.append(df)
        events.extend(ev)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(events)


def summarize(df: pd.DataFrame, events: pd.DataFrame) -> dict:
    normal = df[df.label == "normal"]
    return {
        "fridges": int(df.fridge_id.nunique()), "minutes": int(len(df)),
        "normal_product_minutes_in_range": round(float(normal.product_temp_c.between(
            config.SAFE_LOW_C, config.SAFE_HIGH_C).mean()), 4),
        "normal_air_minutes_above_8c": round(float((normal.air_temp_c > config.SAFE_HIGH_C).mean()), 4),
        "missing_readings": round(float(df.reading_c.isna().mean()), 4),
        "incidents": events.kind.value_counts().to_dict() if len(events) else {},
        "incidents_breaching_8c": int(events.breach.notna().sum()) if len(events) else 0,
        "label_share": df.label.value_counts(normalize=True).round(4).to_dict(),
    }


if __name__ == "__main__":
    df, ev = simulate_fleet(3, 7, seed=1, prefix="demo")
    print(summarize(df, ev))
    print(ev)
