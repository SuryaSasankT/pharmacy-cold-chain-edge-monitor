"""Alarm state machine, logger baseline and incident matching."""
import numpy as np
import pandas as pd

from coldchain import alerts


def test_alarm_opens_after_k_on_and_closes_after_k_off():
    p = np.array([0.99, 0.99, 0.2, 0.99, 0.99, 0.99] + [0.1] * 10 + [0.99] * 3)
    assert alerts.alarm_onsets(p, 0.9, k_on=3, k_off=10).tolist() == [5, 18]


def test_alarm_ignores_missing_probabilities():
    p = np.array([0.99, np.nan, 0.99, 0.99])
    assert alerts.alarm_onsets(p, 0.9, k_on=3).tolist() == [3]


def test_logger_rule_needs_consecutive_readings_and_rearms():
    r = np.array([9.0] * 9 + [np.nan] + [9.0] * 10 + [5.0] * 30 + [9.0] * 10)
    assert alerts.threshold_onsets(r, minutes=10, rearm=30).tolist() == [19, 59]


def test_score_counts_lead_false_alarms_and_sensor_faults():
    events = pd.DataFrame([
        {"fridge_id": "f", "kind": "compressor_failure", "start": 100, "end": 400, "breach": 180, "recovered": 450},
        {"fridge_id": "f", "kind": "sensor_fault", "start": 1000, "end": 1180, "breach": None, "recovered": 1180},
    ])
    out = alerts.score("m", {"f": [150, 700, 1010]}, events, {"f": 10080}, {"f": [1005]})
    s = out.summary()
    assert s["detected_share"] == 1.0 and s["median_lead_minutes"] == 30.0
    assert s["false_alarms_per_fridge_week"] == 2.0          # 700 (nothing happening) and 1010 (sensor fault)
    assert s["false_alarms_from_sensor_faults"] == 1 and s["sensor_faults_flagged_share"] == 1.0
