# Pharmacy Cold-Chain Edge Monitor

Early warning for pharmacy fridges that runs on a small device next to the fridge, such as a Raspberry Pi with a temperature probe.

Vaccines, insulin and many biologics must stay between 2 and 8 °C. The usual data logger alarms when the probe reads above 8 °C for 10 minutes. That rule has two problems:
- **It alarms too often.** The probe reads the air, and the air spikes past 8 °C every time the door opens or the fridge defrosts. The stock, with its thermal mass, barely moves.
- **It alarms too late.** It waits for the air to cross the limit, so warning time is short when a compressor actually fails.

This project trains small models that read the last two hours of probe readings once a minute. They raise two kinds of alert:
- **TEMPERATURE:** stock is at risk, or soon will be.
- **SENSOR:** the probe itself looks faulty.

The models are exported for edge runtimes (ONNX and TFLite) and checked against the logger rule on fridges never seen in training.

## Results on the held-out test fleet

25 simulated fridges over 14 days, with 66 incidents (51 of which push the product above 8 °C) and 20 sensor faults.

| Method | Incidents detected | Alarm before breach | Median warning | False alarms per fridge-week | Sensor faults flagged |
|---|---|---|---|---|---|
| Logger rule (above 8 °C for 10 min) | 81.8% | 94.1% | 26 min | 3.16 | 0% |
| Gradient boosting (ONNX, 1.4 MB) | **93.9%** | **94.1%** | **40 min** | **0.24** | **100%** |
| 1-D CNN (TFLite int8, 8.7 KB) | 83.3% | 70.6% | 13 min | 0.46 | 100% |

- **Fewer nuisance alarms.** 118 of the logger's 158 false alarms come from door openings and defrost cycles. Another 20 come from failing probes that report 122 °C.
- **Faults get their own alert.** Both models flag every test sensor fault as SENSOR and raise no temperature alarm for any of them.
- **Door left ajar** is where the model helps most: it catches 91% of these incidents, against 59% for the logger.
- **Exported models match training.** ONNX agrees with the scikit-learn model on 100% of 57,509 test windows; the fp32 TFLite agrees with Keras on 100%; the int8 TFLite on 97.6%.
- **Speed.** The ONNX model takes 0.8 ms per reading, features included. The CNN takes 0.02 ms. These are single-thread laptop timings, not measured on a Pi.

Device replay: `edge/monitor.py` replays test fridge te-014 one reading per minute. It raises a TEMPERATURE alarm 7 minutes after a compressor failure, while the probe still reads 6.79 °C; the logger rule fired at 48 minutes. It raises a SENSOR alert on the first 122.15 °C readings of a later probe fault. A test checks that the device path raises exactly the same alarms, at the same minutes, as the batch evaluation.

## Data

**Real sensor behaviour: Intel Berkeley Research Lab.** 2.3 million readings from the Intel Berkeley Research Lab sensor deployment (54 sensors, Feb 28 to Apr 5, 2004), published by MIT CSAIL at https://db.csail.mit.edu/labdata/labdata.html. This is room data, so it isn't used for temperature levels. It supplies three things the simulator replays:
- **Noise:** 3,951 two-hour chunks of healthy-sensor noise (std 0.094 °C).
- **Faults:** 295 real failure episodes, most locked at 122.15 °C. 96% of readings at or below 2.2 V are impossible, against essentially none at 2.4 V or above.
- **Dropouts:** real missing-reading run lengths.

**Fridges: simulated.** No public dataset has minute-level pharmacy fridge readings with labelled failures, so the fridges are simulated, and none of the fridge data is real. `coldchain/simulate.py` models:
- a compressor cycling on a thermostat;
- door openings, more of them during opening hours;
- defrost cycles;
- separate air and product temperatures (the product lags by 30 to 60 minutes);
- four incident types: compressor failure, power outage, door left ajar, sensor fault.

Each fridge gets its own insulation, set point and traffic. Training, validation and test fleets use different random seeds.

**Labels.** A minute is an excursion when an equipment incident is under way, or when the product temperature has been above 8 °C for 10 minutes or more. It is a sensor fault while a real fault episode is replayed.

## How it works

```
Intel Lab readings ──► noise, fault and dropout banks ──┐
                                                        ▼
fridge thermal simulator ──► air, product, probe reading per minute (train 60 / validation 15 / test 25 fridges)
                                                        │
              21 features from the last 120 minutes ◄───┤───► raw 60-minute window
                          │                             │              │
           HistGradientBoosting ──► ONNX                │      1-D CNN (Keras) ──► TFLite fp32 / int8
                          └──────────── alarm state machine (3 minutes on, 10 off) ────┘
                                                        ▼
                     evaluation vs logger rule ─► results/tables, notebooks, Power BI
```

Feature highlights:
- **The compressor's rhythm.** The time since the last cooling run and the number of cooling runs in the last hour. A failed compressor stops cycling well before the air warms past 8 °C, which is where the extra warning time comes from.
- **Each fridge's own normal.** The fridge's own 90th percentile over the previous day, so a well-insulated fridge isn't judged by a leaky one's standards.
- **Impossible readings, steps and missing data.** These separate a broken probe from a warm fridge.

Thresholds are the lowest that keep validation false alarms at or below 0.05 per fridge-week.

## Repository layout

```
coldchain/            pipeline package
  intel.py            download and profile the Intel Lab data; build the sensor banks
  simulate.py         fridge thermal model, incidents, labels
  features.py         window features (shared by training, evaluation and the device)
  alerts.py           alarm state machine, logger rule, scoring
  train.py            fleets, gradient boosting and CNN training, ONNX/TFLite export, evaluation
  runtime.py          ONNX Runtime and LiteRT wrappers used on the device
  benchmark.py        size, speed and agreement of the exported models
  export.py           tables for Power BI
  pipeline.py         runs everything
edge/
  monitor.py          the device script (replay a file or read a DS18B20 probe)
  sample_fridge.csv   3.7 days from test fridge te-014 for a hardware-free demo
models/               exported models and model_card.json (thresholds, features, alarm rule)
notebooks/            01 sensor data, 02 simulation, models and alarm performance (executed)
powerbi/              Power BI project (PBIP): Fleet, Methods, Fridge Timeline, Edge Models pages
results/              figures and tables
docs/raspberry_pi.md  wiring and running the monitor on a Pi
requirements-device.txt  minimal install for the device
tests/                features, alarm logic, simulator, device-vs-batch parity
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m coldchain.pipeline          # downloads the Intel Lab data (34 MB); about 2 minutes on a laptop
pytest -q
python edge/monitor.py --source replay --model gbm
```

Notebooks: `jupyter lab notebooks/`.

Power BI: run the pipeline, then open `powerbi/ColdChain.pbip` in Power BI Desktop. Under Transform data > Edit parameters, set **DataFolder** to your `powerbi\data\` folder, then select Refresh. To regenerate the project with a different default folder, run `python powerbi/build_pbip.py --data-folder "D:\path\to\powerbi\data\\"`.

On a Raspberry Pi, see [docs/raspberry_pi.md](docs/raspberry_pi.md).

## Limitations

- **Simulated fridges.** Results show the approach works on realistic signals, not how it performs in a particular pharmacy. Before relying on the alarms, collect a few weeks of real readings from each site and re-tune the thresholds on them.
- **Slow heat build-up from heavy door traffic** is hard to catch early (1 of 2 test cases).
- **No Pi timings.** Speed was measured on a laptop CPU. A Pi 4 is several times slower, which is still well under a second per reading.
- **Not a certified system.** This doesn't replace a calibrated, certified logger where regulations require one. It is meant as an earlier, quieter second opinion.

## License

MIT. Intel Lab data © its authors, used as published by MIT CSAIL.
