"""Run everything: real sensor banks, simulated fleets, training and export, benchmark, BI tables.

    python -m coldchain.pipeline              # about 2 minutes on a laptop CPU
"""
from __future__ import annotations

import time

import pandas as pd

from coldchain import benchmark, export, intel, train


def main() -> None:
    t0 = time.time()
    print("[1/4] real sensor behaviour from the Intel Lab data")
    intel.download()
    prof = intel.build()
    print(f"  {prof['noise_chunks']} noise chunks, {prof['fault_episodes']} fault episodes, {prof['gap_runs']:,} gaps")
    print("[2/4] simulate fleets, train, export to ONNX and TFLite, evaluate on the test fleet")
    out = train.run()
    pd.set_option("display.width", 200)
    print(out["results"].to_string(index=False))
    print("[3/4] edge benchmark")
    print(benchmark.run().to_string(index=False))
    print("[4/4] Power BI tables")
    for k, v in export.run().items():
        print(f"  {k:<20} {v:>9,} rows")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
