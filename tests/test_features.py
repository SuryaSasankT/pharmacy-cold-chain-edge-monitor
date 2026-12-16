"""Window features: missing-data handling, batch/device parity, personal context."""
import numpy as np

from coldchain import features as F


def test_ffill_keeps_leading_gaps():
    w = np.array([[np.nan, np.nan, 3.0, np.nan, 5.0]], np.float32)
    out = F.ffill(w)
    assert np.isnan(out[0, :2]).all()
    assert out[0, 2:].tolist() == [3.0, 3.0, 5.0]


def _sawtooth(n=F.HISTORY, period=30, lo=3.8, hi=6.0):
    t = np.arange(n)
    phase = (t % period) / period
    return np.where(phase < 0.7, lo + (hi - lo) * phase / 0.7, hi - (hi - lo) * (phase - 0.7) / 0.3).astype(np.float32)


def test_single_window_matches_batch():
    rng = np.random.default_rng(0)
    w = np.stack([_sawtooth() + rng.normal(0, 0.05, F.HISTORY) for _ in range(5)]).astype(np.float32)
    w[1, 50:60] = np.nan
    batch = F.compute(w)
    single = np.vstack([F.compute(w[i]) for i in range(5)])
    assert np.allclose(batch, single, equal_nan=True)
    assert batch.shape == (5, len(F.BASE_NAMES))


def test_compressor_cycles_and_failure_signal():
    normal = F.compute(_sawtooth())[0]
    failing = F.compute(np.linspace(5.0, 9.0, F.HISTORY).astype(np.float32))[0]
    i_runs, i_since = F.BASE_NAMES.index("cooling_runs_60"), F.BASE_NAMES.index("minutes_since_cooling")
    assert normal[i_runs] >= 1 and failing[i_runs] == 0
    assert failing[i_since] == 120 and normal[i_since] < 30


def test_impossible_readings_flagged():
    w = _sawtooth()
    w[-10:] = 122.15
    f = F.compute(w)[0]
    assert f[F.BASE_NAMES.index("frac_impossible_30")] > 0.3


def test_context_buffer_matches_batch():
    rng = np.random.default_rng(1)
    series = np.tile(_sawtooth(period=30, n=30), 120) + rng.normal(0, 0.05, 3600)
    idx = np.arange(F.HISTORY - 1, len(series))
    base = F.compute(F.sliding(series.astype(np.float32), idx))
    batch = F.fridge_series(base)
    buf = F.ContextBuffer()
    device = np.vstack([buf.push(b) for b in base])
    assert np.allclose(batch, device, equal_nan=True, atol=1e-5)
    assert np.isnan(batch[:F.CONTEXT_GAP, -2:]).all()            # no context during the first two hours


def test_cnn_input_shape_and_missing_flag():
    w = _sawtooth()
    w[-5:] = np.nan
    x = F.cnn_input(w)
    assert x.shape == (1, F.CNN_WINDOW, 2)
    assert x[0, -5:, 1].tolist() == [1.0] * 5 and x[0, -6, 1] == 0.0
