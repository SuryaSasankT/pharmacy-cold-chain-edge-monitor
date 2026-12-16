"""The device script must raise exactly the alarms the batch evaluation would, and the exported
models must agree with each other."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from coldchain import alerts, config, features as F, runtime

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "edge" / "sample_fridge.csv"
pytestmark = pytest.mark.skipif(not (config.MODELS / "coldchain_gbm.onnx").exists(), reason="no exported models")
sys.path.insert(0, str(ROOT / "edge"))


def _batch_onsets(readings: np.ndarray, threshold: float):
    idx = np.arange(F.HISTORY - 1, len(readings))
    feats = F.fridge_series(F.compute(F.sliding(readings, idx)))
    probs = runtime.GbmModel(config.MODELS / "coldchain_gbm.onnx").predict_batch(feats)
    p_exc = np.full(len(readings), np.nan, np.float32)
    p_sen = np.full(len(readings), np.nan, np.float32)
    p_exc[idx], p_sen[idx] = probs[:, 1], probs[:, 2]
    return alerts.alarm_onsets(p_exc, threshold), alerts.alarm_onsets(p_sen, 0.5)


def test_device_replay_matches_batch_evaluation():
    import monitor
    df = pd.read_csv(SAMPLE)
    readings = df.reading_c.to_numpy(np.float32)
    mon = monitor.Monitor("gbm")
    temp_open, sensor_open = [], []
    for i, r in enumerate(readings):
        _, events = mon.step(float(r))
        temp_open += [i] * ("TEMPERATURE open" in events)
        sensor_open += [i] * ("SENSOR open" in events)
    exp_temp, exp_sensor = _batch_onsets(readings, mon.temperature.threshold)
    assert temp_open == exp_temp.tolist() and len(temp_open) >= 1
    assert sensor_open == exp_sensor.tolist() and len(sensor_open) >= 1


def test_tflite_fp32_and_int8_mostly_agree():
    df = pd.read_csv(SAMPLE)
    r = df.reading_c.to_numpy(np.float32)
    x = F.cnn_input(F.sliding(r, np.arange(F.HISTORY - 1, len(r), 7)))
    p32 = runtime.CnnModel(config.MODELS / "coldchain_cnn_fp32.tflite").predict_batch(x, batch=64)
    p8 = runtime.CnnModel(config.MODELS / "coldchain_cnn_int8.tflite").predict_batch(x, batch=64)
    assert (p32.argmax(1) == p8.argmax(1)).mean() > 0.9
