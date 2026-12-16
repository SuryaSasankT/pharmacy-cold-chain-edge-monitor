"""Features computed from the last two hours of readings, plus two features that compare the
present with the same fridge's own previous day.

The same functions run in training (on many windows at once) and on the device (one window per
minute), so the model always sees identically computed inputs. A window is a 2-D array
(n_windows, HISTORY) of readings in C, oldest first, with NaN where a reading is missing.

Why the personal features: fridges differ. A well-insulated fridge with a weak compressor can spend
50 minutes warming slowly between compressor cycles, which looks exactly like the first hour of a
compressor failure in an average fridge. Comparing "minutes since the last cooling" and "current
warming rate" with this fridge's own typical values over the previous 22 hours separates the two.
"""
from __future__ import annotations

import numpy as np

HISTORY = 120            # minutes of readings kept in the device's ring buffer
CNN_WINDOW = 60          # minutes the small neural network sees
IMPOSSIBLE_HIGH = 45.0   # a fridge probe cannot read this; it means the sensor has failed
IMPOSSIBLE_LOW = -20.0

BASE_NAMES = [
    "last", "mean_10", "mean_60", "std_30", "min_60", "max_60", "slope_10", "slope_30",
    "min_slope5_60", "max_slope5_60", "frac_above_8_30", "frac_impossible_30", "max_step_10",
    "missing_frac_30", "last_minus_median_120", "mean10_minus_prev60", "cooling_runs_60",
    "minutes_since_cooling", "range_120",
]
CONTEXT_NAMES = ["since_cooling_vs_own_p90", "slope30_minus_own_p90"]
FEATURE_NAMES = BASE_NAMES + CONTEXT_NAMES

CONTEXT_MIN = 1440       # look back one day ...
CONTEXT_GAP = 120        # ... but skip the most recent two hours, so a developing incident does not
                         #     contaminate the fridge's "normal" reference
CONTEXT_MIN_PERIODS = 60
_SINCE = BASE_NAMES.index("minutes_since_cooling")
_SLOPE = BASE_NAMES.index("slope_30")


def ffill(w: np.ndarray) -> np.ndarray:
    """Carry the last reading forward along each row; leading gaps stay NaN."""
    w = np.asarray(w, dtype=np.float32)
    idx = np.where(~np.isnan(w), np.arange(w.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = w[np.arange(w.shape[0])[:, None], idx]
    out[:, 0] = w[:, 0]
    first_valid = (~np.isnan(w)).argmax(axis=1)
    lead = np.arange(w.shape[1])[None, :] < first_valid[:, None]
    out[lead] = np.nan
    return out


def _nanslope(y: np.ndarray) -> np.ndarray:
    """Least-squares slope (C per minute) along each row, ignoring missing readings."""
    x = np.arange(y.shape[1], dtype=np.float32)[None, :]
    m = ~np.isnan(y)
    cnt = m.sum(axis=1)
    xs = np.where(m, x, 0.0)
    ys = np.where(m, y, 0.0)
    xm = xs.sum(axis=1) / np.maximum(cnt, 1)
    ym = ys.sum(axis=1) / np.maximum(cnt, 1)
    dx = np.where(m, x - xm[:, None], 0.0)
    num = (dx * np.where(m, y - ym[:, None], 0.0)).sum(axis=1)
    den = (dx ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = num / den
    s[cnt < 3] = np.nan
    return s


def _nan_reduce(fn, a, axis=1):
    out = np.full(a.shape[0], np.nan, dtype=np.float32)
    ok = ~np.isnan(a).all(axis=axis)
    if ok.any():
        out[ok] = fn(a[ok], axis=axis)
    return out


def compute(windows: np.ndarray) -> np.ndarray:
    """(n, HISTORY) readings -> (n, len(BASE_NAMES)) float32 window features; NaN where undefined."""
    w = np.asarray(windows, dtype=np.float32)
    if w.ndim == 1:
        w = w[None, :]
    assert w.shape[1] == HISTORY, f"expected {HISTORY} minutes, got {w.shape[1]}"
    f = ffill(w)
    last60, last30, last10 = f[:, -60:], f[:, -30:], f[:, -10:]
    raw30 = w[:, -30:]

    step5 = (last60[:, 5:] - last60[:, :-5]) / 5.0
    dec = np.diff(last60, axis=1) < -0.02                     # falling more than 0.02 C per minute
    run3 = dec[:, :-2] & dec[:, 1:-1] & dec[:, 2:]            # three falling minutes in a row
    starts = run3 & ~np.concatenate([np.zeros((run3.shape[0], 1), bool), run3[:, :-1]], axis=1)
    any_run = run3.any(axis=1)
    last_run = np.where(any_run, run3.shape[1] - 1 - np.argmax(run3[:, ::-1], axis=1), -1)
    since = np.where(any_run, run3.shape[1] - 1 - last_run, 120).astype(np.float32)

    with np.errstate(invalid="ignore"):
        valid30 = ~np.isnan(raw30)
        impossible = valid30 & ((raw30 > IMPOSSIBLE_HIGH) | (raw30 < IMPOSSIBLE_LOW))
        above8 = valid30 & (raw30 > 8.0)
        nvalid = np.maximum(valid30.sum(axis=1), 1)
        feats = np.column_stack([
            f[:, -1],
            _nan_reduce(np.nanmean, last10),
            _nan_reduce(np.nanmean, last60),
            _nan_reduce(np.nanstd, last30),
            _nan_reduce(np.nanmin, last60),
            _nan_reduce(np.nanmax, last60),
            _nanslope(w[:, -10:]),
            _nanslope(w[:, -30:]),
            _nan_reduce(np.nanmin, step5),
            _nan_reduce(np.nanmax, step5),
            above8.sum(axis=1) / nvalid,
            impossible.sum(axis=1) / nvalid,
            _nan_reduce(np.nanmax, np.abs(np.diff(last10, axis=1))),
            1.0 - valid30.mean(axis=1),
            f[:, -1] - _nan_reduce(np.nanmedian, f),
            _nan_reduce(np.nanmean, last10) - _nan_reduce(np.nanmean, f[:, -70:-10]),
            starts.sum(axis=1),
            since,
            _nan_reduce(np.nanmax, f) - _nan_reduce(np.nanmin, f),
        ]).astype(np.float32)
    return feats


def combine(base: np.ndarray, own_p90_since: np.ndarray, own_p90_slope: np.ndarray) -> np.ndarray:
    """Append the two personal features to window features."""
    since = base[:, _SINCE] / np.maximum(own_p90_since, 5.0)
    slope = base[:, _SLOPE] - own_p90_slope
    return np.column_stack([base, since, slope]).astype(np.float32)


def fridge_series(base: np.ndarray) -> np.ndarray:
    """Training/evaluation path: full features for every minute of ONE fridge, in time order.
    base is (n_minutes, len(BASE_NAMES)) from compute(); rows are consecutive minutes."""
    import pandas as pd                                    # batch path only; the device uses ContextBuffer
    win = CONTEXT_MIN - CONTEXT_GAP
    roll = lambda col: (pd.Series(base[:, col]).rolling(win, min_periods=CONTEXT_MIN_PERIODS)
                        .quantile(0.9).shift(CONTEXT_GAP).to_numpy(np.float32))
    return combine(base, roll(_SINCE), roll(_SLOPE))


class ContextBuffer:
    """Device path: keeps one day of window features and returns the fridge's own 90th percentiles
    over minutes (t-1440, t-120], matching fridge_series()."""

    def __init__(self):
        self.since: list[float] = []
        self.slope: list[float] = []

    def push(self, base_row: np.ndarray) -> np.ndarray:
        self.since.append(float(base_row[_SINCE]))
        self.slope.append(float(base_row[_SLOPE]))
        if len(self.since) > CONTEXT_MIN + 5:
            del self.since[0], self.slope[0]
        n = len(self.since)                    # the current minute is index n - 1
        lo, hi = max(0, n - CONTEXT_MIN), n - CONTEXT_GAP     # minutes (t - 1440, t - 120]
        p_since = _p90(np.array(self.since[lo:hi], np.float64)) if hi > 0 else float("nan")
        p_slope = _p90(np.array(self.slope[lo:hi], np.float64)) if hi > 0 else float("nan")
        return combine(base_row[None, :], np.array([p_since]), np.array([p_slope]))[0]


def _p90(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(np.percentile(x, 90)) if len(x) >= CONTEXT_MIN_PERIODS else float("nan")


def cnn_input(windows: np.ndarray) -> np.ndarray:
    """(n, HISTORY) readings -> (n, CNN_WINDOW, 2): scaled reading and a 'was missing' flag."""
    w = np.asarray(windows, dtype=np.float32)
    if w.ndim == 1:
        w = w[None, :]
    last = w[:, -CNN_WINDOW:]
    f = ffill(last)
    f = np.where(np.isnan(f), 5.0, f)                 # a window with no reading at all: neutral value
    scaled = np.clip((f - 5.0) / 10.0, -1.5, 6.0)
    missing = np.isnan(last).astype(np.float32)
    return np.stack([scaled, missing], axis=-1).astype(np.float32)


def sliding(readings: np.ndarray, end_idx: np.ndarray) -> np.ndarray:
    """Windows ending at each index in end_idx (inclusive) from one fridge's reading series."""
    view = np.lib.stride_tricks.sliding_window_view(readings.astype(np.float32), HISTORY)
    return view[end_idx - HISTORY + 1]
