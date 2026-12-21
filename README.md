# Pharmacy Cold-Chain Edge Monitor

Early-warning temperature alarms for pharmacy fridges that run on a small device next to the fridge, such as a Raspberry Pi with a low-cost DS18B20 probe.

![Python](https://img.shields.io/badge/python-3-blue) ![ONNX](https://img.shields.io/badge/ONNX-runtime-lightgrey) ![TFLite](https://img.shields.io/badge/TFLite-int8-orange) ![Power BI](https://img.shields.io/badge/Power%20BI-PBIP-yellow) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

## The problem

Vaccines, insulin and many biologics must stay between 2 and 8 °C. A standard data logger alarms when its probe reads above 8 °C for 10 minutes. That rule fails in three ways:

- **It alarms too often.** The probe measures the air, which spikes past 8 °C whenever the door opens or the fridge defrosts. The stock, with its thermal mass, barely moves.
- **It alarms too late.** It waits for the air to cross the limit, so when a compressor really fails there is little time left to move the stock.
- **It can't tell a broken probe from a warm fridge.** A failing probe that reports 122 °C sets off a temperature emergency.

## What this project does

- Trains two small models that score the last 120 minutes of probe readings once a minute.
- Raises two kinds of alert:
  - **TEMPERATURE:** the stock is at risk, or soon will be.
  - **SENSOR:** the probe itself looks faulty.
- Exports both models for edge runtimes: gradient boosting to **ONNX**, a 1-D CNN to **TFLite** (fp32 and int8).
- Ships a device script (`edge/monitor.py`) that reads a DS18B20 probe on a Raspberry Pi, or replays a file.
- Compares both models with the logger rule on 25 fridges never seen in training.

## Results

The test fleet is 25 simulated fridges over 14 days. It has 66 equipment incidents, 51 of which push the product above 8 °C, and 20 sensor faults.

| Method | Incidents detected | Alarm before breach | Median warning | False alarms per fridge-week | Sensor faults flagged |
|---|---|---|---|---|---|
| Logger rule (above 8 °C for 10 min) | 81.8% | 94.1% | 26 min | 3.16 | 0% |
| **Gradient boosting** (ONNX, 1.4 MB) | **93.9%** | **94.1%** | **40 min** | **0.24** | **100%** |
| 1-D CNN (TFLite int8, 8.7 KB) | 83.3% | 70.6% | 13 min | 0.46 | 100% |

*Warning* is the time from the first alarm to the moment the product passes 8 °C.

- **Earlier warning on compressor failures:** a median of 50 minutes before the breach, against 28 for the logger.
- **13 times fewer false alarms.** 118 of the logger's 158 false alarms come from door openings and defrost cycles. Another 20 come from failing probes.
- **Faults get their own alert.** Both models flag all 20 test sensor faults as SENSOR, and none of them raises a temperature alarm.
- **Door left ajar:** gradient boosting catches 91% of these incidents, against 59% for the logger.
- **Exported models match training.**
  - ONNX agrees with the scikit-learn model on 100% of 57,509 test windows.
  - The fp32 TFLite model agrees with Keras on 100%, and the int8 model on 97.6%.
- **Speed:** 0.8 ms per reading for ONNX, features included, and 0.02 ms for the CNN. These are single-thread laptop timings; nothing was measured on a Pi.

![One test fridge: compressor failure, then a sensor fault](results/figures/example_fridge_timeline.png)

*Test fridge te-014.*
- **Compressor failure.** The gradient-boosting alarm (green) fires 7 minutes after the compressor fails, while the probe still reads 6.79 °C. The logger (red) fires at 48 minutes.
- **Sensor fault.** The logger raises a temperature alarm, while the model raises only a SENSOR alert, which isn't drawn on this chart.

![Warning time by method](results/figures/warning_time_by_method.png)

## How it works

```mermaid
flowchart LR
    A[Intel Lab sensor readings] --> B[Noise, fault and dropout banks]
    B --> C[Fridge thermal simulator<br/>air, product and probe per minute]
    C --> D[21 window features<br/>last 120 minutes]
    C --> E[Raw 60-minute window]
    D --> F[Gradient boosting] --> G[ONNX]
    E --> H[1-D CNN] --> I[TFLite fp32 / int8]
    G --> J[Alarm state machine<br/>3 minutes on, 10 off]
    I --> J
    J --> K[Evaluation vs logger rule<br/>notebooks, Power BI]
```

**Features that matter:**
- **The compressor's rhythm.** The minutes since the last cooling run, and the number of cooling runs in the last hour. A failed compressor stops cycling well before the air warms past 8 °C, which is where the extra warning time comes from.
- **Each fridge's own normal.** The fridge's own 90th percentile over the previous day, so a well-insulated fridge isn't judged by a leaky one's standards.
- **Impossible readings, sudden steps and missing data.** These separate a broken probe from a warm fridge.

**Thresholds:** each model uses the lowest threshold that keeps validation false alarms at or below 0.05 per fridge-week (gradient boosting 0.98, CNN 0.99). The alarm state machine then needs 3 minutes above the threshold to open an alarm and 10 below it to close one.

## Data

### Real sensor behaviour: Intel Berkeley Research Lab

2.3 million readings from 54 sensors, Feb 28 to Apr 5, 2004, published by MIT CSAIL ([Intel Lab Data](https://db.csail.mit.edu/labdata/labdata.html)). This is room data, so it isn't used for temperature levels, only for how cheap sensors behave:
- **Noise:** 3,951 two-hour chunks of healthy-sensor noise (standard deviation 0.094 °C).
- **Faults:** 295 real failure episodes, most locked at 122.15 °C. 96% of readings at or below 2.2 V are impossible, against essentially none at 2.4 V or above.
- **Dropouts:** real missing-reading run lengths.

### Simulated fridges

No public dataset has minute-level pharmacy fridge readings with labelled failures, so the fridges are simulated. None of the fridge temperatures are real measurements. `coldchain/simulate.py` models:
- a compressor cycling on a thermostat;
- door openings, more frequent during opening hours;
- defrost cycles;
- separate air and product temperatures (the product lags the air by 30 to 60 minutes);
- four incident types: compressor failure, power outage, door left ajar and sensor fault.

Each fridge gets its own insulation, set point and traffic. The training (60 fridges), validation (15) and test (25) fleets use different random seeds.

**Labels:** a minute counts as an excursion while an equipment incident is under way, or once the product has been above 8 °C for 10 minutes. It counts as a sensor fault while a real fault episode is being replayed.

## Repository layout

```
coldchain/                pipeline package
  intel.py                download and profile the Intel Lab data; build the sensor banks
  simulate.py             fridge thermal model, incidents, labels
  features.py             window features, shared by training, evaluation and the device
  alerts.py               alarm state machine, logger rule, scoring
  train.py                fleets, model training, ONNX and TFLite export, evaluation
  runtime.py              ONNX Runtime and LiteRT wrappers used on the device
  benchmark.py            size, speed and agreement of the exported models
  export.py               tables for Power BI
  pipeline.py             runs every step
edge/
  monitor.py              device script: replay a file or read a DS18B20 probe
  sample_fridge.csv       3.7 days from test fridge te-014 for a demo without hardware
models/                   exported models and model_card.json (thresholds, features, alarm rule)
notebooks/                01 sensor data; 02 simulation, models and alarm performance
powerbi/                  Power BI project: Fleet, Methods, Fridge Timeline, Edge Models pages
results/                  figures and tables
docs/raspberry_pi.md      wiring and running the monitor on a Pi
tests/                    features, alarm logic, simulator, device-vs-batch parity
requirements.txt          full install (training, notebooks, tests)
requirements-device.txt   minimal install for the device
```

## Run it

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m coldchain.pipeline         # downloads the Intel Lab data (34 MB); about 2 minutes on a laptop
pytest -q                            # 16 tests
python edge/monitor.py --source replay --model gbm
```

**Notebooks:** run `jupyter lab notebooks/`.

**Power BI:**
1. Run the pipeline.
2. Open `powerbi/ColdChain.pbip` in Power BI Desktop.
3. Under **Transform data > Edit parameters**, set **DataFolder** to the full path of your `powerbi\data` folder.
4. Select **Refresh**.

To build the project with your folder already filled in, run:

```bash
python powerbi/build_pbip.py --data-folder "D:\path\to\pharmacy-cold-chain-edge-monitor\powerbi\data"
```

**Raspberry Pi:** see [docs/raspberry_pi.md](docs/raspberry_pi.md) for wiring, install and running the monitor as a service.

## Limitations

- **The fridges are simulated.** The results show the approach works on realistic signals, not how it will perform in a given pharmacy. Collect a few weeks of real readings from each site and re-tune the thresholds before relying on the alarms.
- **Slow heat build-up from heavy door traffic is hard to catch early.** Gradient boosting detects 1 of the 2 test cases, but neither model alarms before the product passes 8 °C.
- **No timings on a Pi.** Speed was measured on a laptop CPU only. A Pi is slower, but 0.8 ms per reading leaves a wide margin when readings arrive once a minute.
- **Not a certified system.** It doesn't replace a calibrated, certified logger where regulations require one. It is meant as an earlier and quieter second opinion.

## License

Code: MIT, see [LICENSE](LICENSE). The Intel Lab data belongs to its authors and is used as published by MIT CSAIL.
