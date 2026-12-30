# HydroBots Raspberry Pi and ESP32 bring-up

This procedure starts with the V9 model, Raspberry Pi 5 and Camera Module 3, and the ESP32-S3 USB serial bench. It is suitable for the first integration session before propulsion power is connected. Use the board and motor-component manufacturer's instructions when the exact hardware models become available.

## Before powering the bench

- Complete [hardware inventory and calibration](Hardware_Inventory.md) with the actual board, ESC, thruster, supply, sensors and camera position.
- Keep propulsion power and propellers disconnected. Power the Pi and ESP32 through their supported USB connections. Use the board's designated USB data connection between Pi and ESP32.
- Fit the Camera Module 3 using the correct Pi 5 camera cable and connector orientation with power disconnected. [Raspberry Pi camera documentation](https://www.raspberrypi.com/documentation/accessories/camera-software.html).

## 1. Pi and camera

On Raspberry Pi OS 64-bit, follow the [repository setup](../README.md#2-raspberry-pi-5-and-camera-module-3-setup), then verify the camera and selected model files.

```bash
rpicam-hello --list-cameras
rpicam-hello --nopreview -t 5000
cd HydroBots-AI
source .venv/bin/activate
cd models && sha256sum -c SHA256SUMS.txt && cd ..
python hydrobots_serial_bench.py --self-test
```

Run the V9 camera-only test first and inspect `camera_dryrun_summary.json`. Repeat for NCNN, using the same scene and lighting. Compare the actual observed and confirmed frames, median and p95 processing time, and verify zero motion frames.

```bash
python hydrobots_pi_camera_dryrun.py --camera --model models/selected_bottle_mango_v9.pt --limit 100 --output runs/pi_v9_pt
python hydrobots_pi_camera_dryrun.py --camera --model models/selected_bottle_mango_v9_ncnn_model --limit 100 --output runs/pi_v9_ncnn
```

## 2. ESP32 bench firmware

Open `firmware/HydroBots_ESP32_Bench/HydroBots_ESP32_Bench.ino` in Arduino IDE. Select the exact ESP32-S3 board and USB serial settings, compile and flash with actuators disconnected. If using native USB CDC, follow the device's supported board settings in [Espressif's USB CDC guide](https://docs.espressif.com/projects/arduino-esp32/en/latest/tutorials/cdc_dfu_flash.html). Open the serial monitor at 115200, reset the board, and record `BENCH_RESULTS 21/21`. Close the monitor before running the Pi serial test.

On the Pi, list devices before and after attaching the ESP32 to identify the actual serial port. Prefer a stable `/dev/serial/by-id/` link where available.

```bash
python -m serial.tools.list_ports -v
ls -l /dev/serial/by-id/ 2>/dev/null
```

Substitute that port for `/dev/ttyACM0` in the following example. Do not open a port already in use. If access is denied, verify the Pi user's serial-device permissions before proceeding.

```bash
python hydrobots_serial_bench.py --port /dev/ttyACM0 --samples 20 --output runs/esp32_usb
python hydrobots_pi_camera_dryrun.py --camera --serial-port /dev/ttyACM0 --model models/selected_bottle_mango_v9.pt --limit 100 --output runs/pi_esp32_v9
```

The first test sends 20 disarmed packets. Each response must match the command sequence, report `PHYSICALLY_DISARMED` and report neutral left/right/net outputs. The second test passes each camera frame's command through the same real USB link. Expect 100 acknowledged frames and zero motion frames. Communication errors stop the test; record the error and correct the cable, selected port or firmware before retrying.

## 3. Integration acceptance and next phases

| Check | Expected evidence |
|---|---|
| Camera-only test | Both available backends complete 100 frames; neutral motor outputs |
| ESP32 startup | `BENCH_RESULTS 21/21` |
| USB serial bench | 20/20 sequence-matched neutral acknowledgements |
| Camera plus USB bench | 100/100 acknowledgements, zero motion, latency recorded |
| Hardware inventory | Actual parts, electrical limits, wiring and calibration recorded |
| Independent stop and watchdog | Verified on physical hardware with propulsion disconnected |

Complete the sensor and motor adapter after identifying the parts and experimentally verifying calibrated ESC neutral, direction, pulse/range limits, local arming and emergency-stop circuit, target-associated range and collection confirmation. Use [physical validation protocol](HydroBots_Physical_Validation_Protocol.md) for controlled moving-rover trials. The bench firmware has physical arm held false and provides no motor PWM pins. The real model and camera loop remain configurable through `--model`; another candidate can be benchmarked without modifying the USB protocol.

## Model comparison for research

Compare V9 and other candidate weights using identical camera recordings, inference size, threshold and annotated held-out test sessions. Include distant, transparent, partially submerged and drifting bottles, bottle-free water, vegetation, shadows and glare at rover height. Record per-domain mAP50/mAP50–95, recall, false detections and Pi latency. Prefer model selection from validation, then evaluate once on reserved test recordings. Adding representative regional data is useful when model failures are concentrated in these scenes.
