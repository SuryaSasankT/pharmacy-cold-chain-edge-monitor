"""Simulate fleets, train the device models, export them for the edge and evaluate on a held-out fleet.

Fleets (different random seeds, so test fridges and incidents are never seen in training):
    train       60 fridges x 14 days
    validation  15 fridges x 14 days   (alarm threshold chosen here)
    test        25 fridges x 14 days   (all reported results)

Models (both predict normal / excursion / sensor_fault from the last readings):
    gbm   gradient-boosted trees on 21 features (19 window + 2 personal)   -> ONNX
    cnn   small 1-D convolutional network on 60 minutes     -> TensorFlow Lite (float32 and int8)
"""
from __future__ import annotations

import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report

from coldchain import alerts, config, features as F, simulate

LABEL_ID = {c: i for i, c in enumerate(config.CLASSES)}
FLEETS = {"train": (60, 10), "validation": (15, 20), "test": (25, 30)}
DAYS = 14


def make_fleets(days: int = DAYS) -> dict:
    bank = simulate.Bank.load()
    out = {}
    config.STAGE.mkdir(parents=True, exist_ok=True)
    for name, (n, seed) in FLEETS.items():
        df, ev = simulate.simulate_fleet(n, days, seed, prefix=f"{name[:2]}-", bank=bank)
        df.to_parquet(config.STAGE / f"{name}_minutes.parquet", index=False)
        ev.to_parquet(config.STAGE / f"{name}_events.parquet", index=False)
        out[name] = (df, ev)
    return out


def windows(df: pd.DataFrame, normal_share: float | None, seed: int = 0):
    """For each fridge: features for every minute with full history (the personal features need the
    whole series in order), then optionally subsample normal minutes.
    Returns raw windows (for the CNN), full features (for the GBM), labels and keys."""
    rng = np.random.default_rng(seed)
    W, X, y, keys = [], [], [], []
    for fid, g in df.groupby("fridge_id", sort=True):
        r = g.reading_c.to_numpy(np.float32)
        lab = g.label.map(LABEL_ID).to_numpy()
        idx = np.arange(F.HISTORY - 1, len(r))
        win = F.sliding(r, idx)
        feats = F.fridge_series(F.compute(win))
        keep = np.ones(len(idx), bool)
        if normal_share is not None:
            keep = (lab[idx] != 0) | (rng.random(len(idx)) < normal_share)
        W.append(win[keep])
        X.append(feats[keep])
        y.append(lab[idx][keep])
        keys.append(pd.DataFrame({"fridge_id": fid, "minute": idx[keep]}))
    return np.concatenate(W), np.concatenate(X), np.concatenate(y), pd.concat(keys, ignore_index=True)


def fit_gbm(X: np.ndarray, y: np.ndarray, seed: int = 7) -> HistGradientBoostingClassifier:
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=40,
                                       l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                       random_state=seed)
    return m.fit(X, y)


def build_cnn():
    import tensorflow as tf
    inp = tf.keras.Input(shape=(F.CNN_WINDOW, 2), name="window")
    x = tf.keras.layers.Conv1D(12, 5, activation="relu")(inp)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(16, 5, activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    out = tf.keras.layers.Dense(len(config.CLASSES), activation="softmax", name="probs")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def fit_cnn(Xc: np.ndarray, y: np.ndarray, Xv: np.ndarray, yv: np.ndarray, seed: int = 7):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    model = build_cnn()
    stop = tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True, monitor="val_loss")
    model.fit(Xc, y, validation_data=(Xv, yv), epochs=12, batch_size=512, callbacks=[stop], verbose=0)
    return model


def export_onnx(model, n_features: int, path) -> None:
    from skl2onnx import to_onnx
    sample = np.zeros((1, n_features), np.float32)
    onx = to_onnx(model, sample, options={id(model): {"zipmap": False}}, target_opset=17)
    path.write_bytes(onx.SerializeToString())


def export_tflite(model, calib: np.ndarray, fp32_path, int8_path) -> None:
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    fp32_path.write_bytes(conv.convert())
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([calib[i:i + 1]] for i in range(min(len(calib), 500)))
    int8_path.write_bytes(conv.convert())          # int8 weights and activations, float32 input/output


def predict_fleet(df: pd.DataFrame, gbm, cnn) -> pd.DataFrame:
    """Probabilities for every minute of every fridge (minutes without full history get NaN)."""
    W, X, _, keys = windows(df, normal_share=None)
    pg = gbm.predict_proba(X)
    pc = cnn.predict(F.cnn_input(W), batch_size=4096, verbose=0)
    out = keys.copy()
    for i, c in enumerate(config.CLASSES):
        out[f"gbm_{c}"] = pg[:, i].astype(np.float32)
        out[f"cnn_{c}"] = pc[:, i].astype(np.float32)
    return out


def evaluate(df: pd.DataFrame, ev: pd.DataFrame, probs: pd.DataFrame, thresholds: dict
             ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns overall results, results by incident type, and alarm onsets per method and fridge."""
    minutes = df.groupby("fridge_id").size().to_dict()
    rows, kinds, onsets = [], [], {}
    base = {fid: alerts.threshold_onsets(g.reading_c.to_numpy()) for fid, g in df.groupby("fridge_id")}
    o = alerts.score("Logger rule: above 8 C for 10 min", base, ev, minutes)
    rows.append(o.summary())
    kinds += o.kind_rows()
    onsets["logger"] = base
    for model in ("gbm", "cnn"):
        thr = thresholds[model]
        exc, sen = {}, {}
        for fid, g in probs.groupby("fridge_id"):
            n = minutes[fid]
            p_exc = np.full(n, np.nan, np.float32)
            p_sen = np.full(n, np.nan, np.float32)
            p_exc[g.minute.to_numpy()] = g[f"{model}_excursion"].to_numpy()
            p_sen[g.minute.to_numpy()] = g[f"{model}_sensor_fault"].to_numpy()
            exc[fid] = alerts.alarm_onsets(p_exc, thr)
            sen[fid] = alerts.alarm_onsets(p_sen, 0.5)
        label = {"gbm": "Gradient boosting (ONNX)", "cnn": "1-D CNN (TFLite)"}[model]
        o = alerts.score(f"{label}, threshold {thr}", exc, ev, minutes, sen)
        rows.append(o.summary())
        kinds += o.kind_rows()
        onsets[model], onsets[f"{model}_sensor"] = exc, sen
    return pd.DataFrame(rows), pd.DataFrame(kinds), onsets


def choose_threshold(df, ev, probs, model: str, max_false_per_week: float = 0.05) -> float:
    """Lowest threshold (earliest alarms) whose false alarm rate on validation stays under the cap."""
    minutes = df.groupby("fridge_id").size().to_dict()
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99):
        exc = {}
        for fid, g in probs.groupby("fridge_id"):
            p = np.full(minutes[fid], np.nan, np.float32)
            p[g.minute.to_numpy()] = g[f"{model}_excursion"].to_numpy()
            exc[fid] = alerts.alarm_onsets(p, thr)
        s = alerts.score(model, exc, ev, minutes).summary()
        if s["false_alarms_per_fridge_week"] <= max_false_per_week:
            return thr
    return 0.99


def run() -> dict:
    t0 = time.time()
    fleets = make_fleets()
    (tr, tr_ev), (va, va_ev), (te, te_ev) = fleets["train"], fleets["validation"], fleets["test"]
    print("fleets:", {k: simulate.summarize(*v)["incidents"] for k, v in fleets.items()})

    Wt, Xt, yt, _ = windows(tr, normal_share=0.12, seed=1)
    Wv, Xv, yv, _ = windows(va, normal_share=0.12, seed=2)
    print(f"training windows: {len(yt):,}  validation windows: {len(yv):,}")
    gbm = fit_gbm(Xt, yt)
    cnn = fit_cnn(F.cnn_input(Wt), yt, F.cnn_input(Wv), yv)

    config.MODELS.mkdir(parents=True, exist_ok=True)
    export_onnx(gbm, len(F.FEATURE_NAMES), config.MODELS / "coldchain_gbm.onnx")
    export_tflite(cnn, F.cnn_input(Wt[np.random.default_rng(0).choice(len(Wt), 2000, replace=False)]),
                  config.MODELS / "coldchain_cnn_fp32.tflite", config.MODELS / "coldchain_cnn_int8.tflite")

    pv = predict_fleet(va, gbm, cnn)
    thresholds = {m: choose_threshold(va, va_ev, pv, m) for m in ("gbm", "cnn")}
    config.TABLES.mkdir(parents=True, exist_ok=True)
    pt = predict_fleet(te, gbm, cnn)
    pt.to_parquet(config.STAGE / "test_probabilities.parquet", index=False)
    results, by_kind, onsets = evaluate(te, te_ev, pt, thresholds)
    by_kind.to_csv(config.TABLES / "alarm_evaluation_by_incident.csv", index=False)
    pd.to_pickle(onsets, config.STAGE / "test_alarm_onsets.pkl")

    lab = te.groupby("fridge_id").label.apply(lambda s: s.map(LABEL_ID).to_numpy())
    y_true = np.concatenate([lab[f][g.minute.to_numpy()] for f, g in pt.groupby("fridge_id")])
    reports = {}
    for m in ("gbm", "cnn"):
        y_pred = pt[[f"{m}_{c}" for c in config.CLASSES]].to_numpy().argmax(axis=1)
        reports[m] = classification_report(y_true, y_pred, target_names=config.CLASSES, output_dict=True,
                                           zero_division=0)
    results.to_csv(config.TABLES / "alarm_evaluation.csv", index=False)
    meta = {"thresholds": thresholds, "minute_level": reports, "seconds": round(time.time() - t0, 1),
            "fleets": {k: simulate.summarize(*v) for k, v in fleets.items()},
            "gbm_iterations": int(gbm.n_iter_)}
    (config.TABLES / "training_summary.json").write_text(json.dumps(meta, indent=2, default=str))
    card = {"classes": config.CLASSES, "thresholds": thresholds, "history_minutes": F.HISTORY,
            "cnn_window_minutes": F.CNN_WINDOW, "gbm_features": F.FEATURE_NAMES,
            "alarm_rule": "open after 3 consecutive minutes at or above threshold; close after 10 below half",
            "sensor_fault_threshold": 0.5}
    (config.MODELS / "model_card.json").write_text(json.dumps(card, indent=2))
    return {"results": results, "by_kind": by_kind, "meta": meta}


if __name__ == "__main__":
    out = run()
    pd.set_option("display.width", 200)
    print(out["results"].to_string(index=False))
    print(out["by_kind"].to_string(index=False))
    print(json.dumps(out["meta"]["thresholds"]))
