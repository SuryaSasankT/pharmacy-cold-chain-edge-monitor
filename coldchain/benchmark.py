"""Size, speed and accuracy of the device models after export.

For each runtime: file size, time per one-minute inference (single thread; for the trees this
includes computing the window and personal features), and agreement with the training framework
on test windows.
Speeds are measured on the machine that runs this script, not on a Raspberry Pi.
"""
from __future__ import annotations

import json
import platform
import time

import numpy as np
import pandas as pd

from coldchain import config, features as F, runtime, train

N_TIMED = 2000


def _time_per_call(fn, calls: int) -> float:
    for _ in range(50):                      # warm-up
        fn()
    t0 = time.perf_counter()
    for _ in range(calls):
        fn()
    return (time.perf_counter() - t0) / calls * 1e3      # milliseconds


def run() -> pd.DataFrame:
    te = pd.read_parquet(config.STAGE / "test_minutes.parquet")
    probs = pd.read_parquet(config.STAGE / "test_probabilities.parquet")
    W, X, y, keys = train.windows(te, normal_share=0.05, seed=5)
    ref = keys.merge(probs, on=["fridge_id", "minute"], how="left")
    rows = []

    gbm = runtime.GbmModel(config.MODELS / "coldchain_gbm.onnx")
    p_onnx = gbm.predict_batch(X)
    p_skl = ref[[f"gbm_{c}" for c in config.CLASSES]].to_numpy()
    one = W[len(W) // 2]
    rows.append({"model": "Gradient boosting", "runtime": "ONNX Runtime", "format": "ONNX",
                 "size_kb": round((config.MODELS / "coldchain_gbm.onnx").stat().st_size / 1024, 1),
                 "ms_per_minute": round(_time_per_call(lambda: gbm.predict(one), N_TIMED), 3),
                 "agreement_with_training_model": round(float((p_onnx.argmax(1) == p_skl.argmax(1)).mean()), 4),
                 "max_probability_difference": float(np.abs(p_onnx - p_skl).max()),
                 "accuracy_on_windows": round(float((p_onnx.argmax(1) == y).mean()), 4)})

    xc = F.cnn_input(W)
    p_keras = ref[[f"cnn_{c}" for c in config.CLASSES]].to_numpy()
    for fmt in ("fp32", "int8"):
        path = config.MODELS / f"coldchain_cnn_{fmt}.tflite"
        cnn = runtime.CnnModel(path)
        p = cnn.predict_batch(xc, batch=256)
        cnn1 = runtime.CnnModel(path)
        rows.append({"model": "1-D CNN", "runtime": "LiteRT", "format": f"TFLite {fmt}",
                     "size_kb": round(path.stat().st_size / 1024, 1),
                     "ms_per_minute": round(_time_per_call(lambda: cnn1.predict(one), N_TIMED), 3),
                     "agreement_with_training_model": round(float((p.argmax(1) == p_keras.argmax(1)).mean()), 4),
                     "max_probability_difference": float(np.abs(p - p_keras).max()),
                     "accuracy_on_windows": round(float((p.argmax(1) == y).mean()), 4)})

    t_feat = _time_per_call(lambda: F.compute(one[None, :]), N_TIMED)
    out = pd.DataFrame(rows)
    # the trees need the 19 window features each minute; the CNN reads the raw window instead
    out["of_which_window_features_ms"] = [round(t_feat, 3), None, None]
    out["windows_compared"] = len(W)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.TABLES / "edge_benchmark.csv", index=False)
    (config.TABLES / "benchmark_machine.json").write_text(json.dumps(
        {"machine": platform.machine(), "python": platform.python_version(), "processor": platform.processor(),
         "note": "single-thread timings on this machine; not measured on a Raspberry Pi"}, indent=2))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(run().to_string(index=False))
