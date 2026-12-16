"""Paths and settings shared by the pipeline."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
STAGE = ROOT / "data" / "stage"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
EXPORT_DIR = ROOT / "powerbi" / "data"

INTEL_URL = "https://db.csail.mit.edu/labdata/data.txt.gz"
INTEL_LOCS_URL = "https://db.csail.mit.edu/labdata/mote_locs.txt"

# Refrigerated storage range for vaccines and many medicines
SAFE_LOW_C = 2.0
SAFE_HIGH_C = 8.0

SAMPLE_SECONDS = 60       # one reading per minute
CLASSES = ["normal", "excursion", "sensor_fault"]

# Healthy-sensor filter for the Intel Lab data (below ~2.4 V the motes report impossible values)
HEALTHY_MIN_VOLTAGE = 2.4
PLAUSIBLE_ROOM_C = (5.0, 45.0)
