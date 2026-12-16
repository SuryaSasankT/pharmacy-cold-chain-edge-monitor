"""Simulator invariants (uses the sensor bank built by coldchain.intel)."""
import numpy as np
import pytest

from coldchain import config, simulate

pytestmark = pytest.mark.skipif(not (config.STAGE / "sensor_bank.npz").exists(),
                                reason="run python -m coldchain.intel first")


@pytest.fixture(scope="module")
def fleet():
    return simulate.simulate_fleet(6, 10, seed=99, prefix="t")


def test_reproducible():
    bank = simulate.Bank.load()
    a, _ = simulate.simulate_fridge("x", 2, 5, bank)
    b, _ = simulate.simulate_fridge("x", 2, 5, bank)
    assert a.equals(b)


def test_normal_operation_keeps_product_in_range(fleet):
    df, _ = fleet
    normal = df[df.label == "normal"]
    assert normal.product_temp_c.between(config.SAFE_LOW_C, config.SAFE_HIGH_C).mean() > 0.995


def test_equipment_failures_breach_and_sensor_faults_read_impossible(fleet):
    df, ev = fleet
    comp = ev[ev.kind == "compressor_failure"]
    assert len(comp) and comp.breach.notna().all()
    for e in ev[ev.kind == "sensor_fault"].itertuples():
        g = df[df.fridge_id == e.fridge_id].reset_index(drop=True)
        seg = g.reading_c.iloc[e.start:e.recovered]
        assert (seg > 45).mean() > 0.5
        assert g.product_temp_c.iloc[e.start:e.recovered].max() < config.SAFE_HIGH_C


def test_missing_readings_present_but_rare(fleet):
    df, _ = fleet
    assert 0.005 < df.reading_c.isna().mean() < 0.08
