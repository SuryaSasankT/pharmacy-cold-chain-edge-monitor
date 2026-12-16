"""Cold-chain monitor for a small edge device (for example a Raspberry Pi with a DS18B20 probe).

Once a minute it reads the probe, keeps two hours of readings, runs the model and raises two kinds
of alert: TEMPERATURE (stock at risk) and SENSOR (the probe itself looks faulty). Everything is
logged to a CSV file. Optionally each alert is posted as JSON to a webhook URL.

    # replay a recorded or simulated file as fast as possible (no hardware needed)
    python edge/monitor.py --source replay --file edge/sample_fridge.csv --model gbm

    # real probe, one reading per minute
    python edge/monitor.py --source ds18b20 --model gbm --log /home/pi/coldchain_log.csv

Environment variable COLDCHAIN_WEBHOOK_URL (optional): URL that receives alert JSON.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
import urllib.request
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coldchain import config, features as F, runtime                  # noqa: E402
from coldchain.alerts import AlarmState                               # noqa: E402



def thresholds() -> dict:
    """Alarm thresholds chosen on the validation fleet, written by coldchain/train.py."""
    card = config.MODELS / "model_card.json"
    return json.loads(card.read_text())["thresholds"] if card.exists() else {"gbm": 0.98, "cnn": 0.99}


def read_ds18b20() -> float:
    """Read a DS18B20 1-wire probe through the Linux w1 interface; NaN if the read fails."""
    try:
        dev = glob.glob("/sys/bus/w1/devices/28-*/w1_slave")[0]
        lines = Path(dev).read_text().strip().splitlines()
        if not lines[0].endswith("YES"):
            return float("nan")
        return int(lines[1].split("t=")[1]) / 1000.0
    except (IndexError, OSError, ValueError):
        return float("nan")


def replay_source(path: Path):
    """Yield (timestamp, reading) from a CSV with columns ts, reading_c (blank = missing)."""
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            value = row.get("reading_c", "")
            yield row["ts"], float(value) if value not in ("", "nan", "NaN") else float("nan")


def live_source(interval: float = config.SAMPLE_SECONDS):
    next_t = time.monotonic()
    while True:
        yield datetime.now(timezone.utc).isoformat(timespec="seconds"), read_ds18b20()
        next_t += interval
        time.sleep(max(0.0, next_t - time.monotonic()))


def post(url: str, payload: dict) -> None:
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5)
    except OSError as exc:                       # never let a network problem stop the monitor
        print(f"webhook failed: {exc}", file=sys.stderr)


class Monitor:
    def __init__(self, model: str, threshold: float | None = None):
        if model == "gbm":
            self.model = runtime.GbmModel(config.MODELS / "coldchain_gbm.onnx")
        else:
            self.model = runtime.CnnModel(config.MODELS / f"coldchain_cnn_{model.split('-')[1]}.tflite"
                                          if "-" in model else config.MODELS / "coldchain_cnn_int8.tflite")
        thr = threshold if threshold is not None else thresholds()["gbm" if model == "gbm" else "cnn"]
        self.temperature = AlarmState(thr)
        self.sensor = AlarmState(0.5)
        self.buffer: deque = deque([np.nan] * F.HISTORY, maxlen=F.HISTORY)
        self.minutes = 0

    def step(self, reading: float) -> tuple[np.ndarray, list[str]]:
        self.buffer.append(reading)
        self.minutes += 1
        if self.minutes < F.HISTORY:             # warming up: wait for two hours of readings
            return np.full(len(config.CLASSES), np.nan, np.float32), []
        probs = self.model.predict(np.array(self.buffer, dtype=np.float32))
        events = []
        for name, state, p in (("TEMPERATURE", self.temperature, probs[1]), ("SENSOR", self.sensor, probs[2])):
            change = state.update(float(p))
            if change:
                events.append(f"{name} {change}")
        return probs, events


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=["replay", "ds18b20"], default="replay")
    ap.add_argument("--file", type=Path, default=ROOT / "edge" / "sample_fridge.csv")
    ap.add_argument("--model", choices=["gbm", "cnn-int8", "cnn-fp32"], default="gbm")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--log", type=Path, default=ROOT / "edge" / "monitor_log.csv")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    mon = Monitor(args.model, args.threshold)
    webhook = os.getenv("COLDCHAIN_WEBHOOK_URL")
    source = replay_source(args.file) if args.source == "replay" else live_source()
    n_alerts = 0
    with open(args.log, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["ts", "reading_c", "p_normal", "p_excursion", "p_sensor_fault", "event"])
        for ts, reading in source:
            probs, events = mon.step(reading)
            out.writerow([ts, "" if np.isnan(reading) else round(reading, 3),
                          *["" if np.isnan(p) else round(float(p), 4) for p in probs], ";".join(events)])
            for e in events:
                n_alerts += 1
                if not args.quiet:
                    print(f"{ts}  {e}  reading={reading:.2f} C  p_excursion={probs[1]:.3f}  p_sensor={probs[2]:.3f}")
                if webhook:
                    post(webhook, {"ts": ts, "event": e, "reading_c": reading,
                                   "p_excursion": float(probs[1]), "p_sensor_fault": float(probs[2])})
            if args.source == "ds18b20":
                f.flush()
    print(f"processed {mon.minutes} minutes, {n_alerts} alert changes, log: {args.log}")


if __name__ == "__main__":
    main()
