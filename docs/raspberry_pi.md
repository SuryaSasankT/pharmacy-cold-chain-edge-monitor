# Running the monitor on a Raspberry Pi

The device needs only NumPy and one model runtime. Training, simulation and the notebooks stay on a laptop.

## Hardware

- Raspberry Pi 3B+, 4 or 5 running Raspberry Pi OS (64-bit recommended)
- DS18B20 waterproof temperature probe with a 4.7 kΩ pull-up resistor (many probe kits include it)
- Optional: a small bottle of glycol or a vial of water to hold the probe tip. This damps door spikes the same way stock does.

Wiring (BCM numbering):

| DS18B20 wire | Pi pin |
|---|---|
| Red (VDD) | 3.3 V (pin 1) |
| Black (GND) | GND (pin 6) |
| Yellow (data) | GPIO4 (pin 7), with the 4.7 kΩ resistor between data and 3.3 V |

Run the flat cable through the door seal and place the probe in the middle of the fridge, away from the walls and the cooling plate.

## Enable the 1-wire interface

```bash
sudo raspi-config nonint do_onewire 0      # or: Interface Options > 1-Wire in raspi-config
sudo reboot
ls /sys/bus/w1/devices/                     # a folder starting with 28- is the probe
cat /sys/bus/w1/devices/28-*/w1_slave       # the second line ends in t=<millidegrees>
```

## Install

```bash
git clone https://github.com/SuryaSasankT/pharmacy-cold-chain-edge-monitor.git
cd pharmacy-cold-chain-edge-monitor
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-device.txt
python edge/monitor.py --source replay --model gbm     # self-check on the sample file
```

The self-check should print a TEMPERATURE alert at 03:57 on 2026-01-06 and a SENSOR alert at 06:08 on 2026-01-08.

To use the CNN instead of gradient boosting, pass `--model cnn-int8`. It runs on `ai-edge-litert` or the older `tflite-runtime` package, whichever is installed.

## Run it as a service

`/etc/systemd/system/coldchain.service`:

```ini
[Unit]
Description=Pharmacy fridge cold-chain monitor
After=network-online.target

[Service]
User=pi
WorkingDirectory=/home/pi/pharmacy-cold-chain-edge-monitor
Environment=COLDCHAIN_WEBHOOK_URL=
ExecStart=/home/pi/pharmacy-cold-chain-edge-monitor/.venv/bin/python edge/monitor.py --source ds18b20 --model gbm --log /home/pi/coldchain_log.csv
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now coldchain
journalctl -u coldchain -f
```

Set `COLDCHAIN_WEBHOOK_URL` to an endpoint that accepts JSON, such as a chat or ticketing integration you already use, to get each alert posted there.

## What to expect

- **Warm-up.** The monitor needs 120 minutes of readings before it scores anything. The personal-baseline features improve over the first day.
- **Log file.** One row per minute: time, reading, the class probabilities, and any alert that opened or closed that minute.
- **Thresholds.** Read from `models/model_card.json`. They were tuned on simulated fridges, so after two to four weeks on a real fridge, review the log and raise or lower them with `--threshold`.
- **Power cuts.** A cut stops the Pi as well. Pair it with a UPS HAT, or rely on the alarm that fires when readings resume and the fridge is warm.
