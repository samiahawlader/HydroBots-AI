# HydroBots v6 — Raspberry Pi and ESP32 preparation

The project hardware plan specifies Raspberry Pi 5, Camera Module 3, ESP32 and two independently controlled brushless thrusters, with a passive collection net. The software boundary now expresses signed, bounded normalized thrust commands and a passive-net collection-confirmation window. The protocol does not assign ESC pins or PWM pulse widths, which require the final ESC specifications and bench calibration.

## Verified integration software

- `hydrobots_pi_esp32_bridge.py` defines a checksummed command packet, sequence validation, neutral arming handshake, physical-arm override, receiver-local watchdog, emergency-stop latch, and dry-run receiver. All 21 checks passed locally and in MangoLab.
- `hydrobots_pi_camera_dryrun.py` accepts a recorded video or Raspberry Pi Camera Module 3 through Picamera2. It runs perception and target tracking, then sends commands only to a disarmed reference receiver. The camera path awaits testing on the physical Pi.
- `selected_bottle_mango_v4_ncnn_model/` contains the 960-pixel NCNN export, while the original PyTorch weights remain available for comparison.

## MangoLab CPU comparison

The same 129-frame FloW clip (`Sequence_85.avi`) was processed using both backends at 960 pixels. Timing includes frame acquisition, model inference, tracking, and command encoding, with the first frame excluded from the average and median.

| Backend | Frames | Observed target frames | Confirmed target frames | Median processing time | Approximate FPS | Motion frames |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch CPU | 129 | 42 | 15 | 189.46 ms | 6.124 | 0 |
| NCNN CPU | 129 | 43 | 17 | 495.31 ms | 2.065 | 0 |

The NCNN version achieved 84.90% mAP50 and 40.90% mAP50–95 on the published 131-image FloatingWaste-I test partition, compared with the original 960-pixel model's approximately 85.11% and 40.64%. Both backends are retained because the Raspberry Pi's ARM CPU can have a different performance profile from MangoLab's CPU. The video counts describe unlabelled observed tracking, so they are not accuracy measurements.

The verified archive is `MangoLab_v6_Deployment_Package.tar.gz`, SHA-256 `cace5dea326103ab3344b35157cef822d5523ef3a6296c827b9c123d16931190`. It contains the NCNN model, source, CPU measurements, labelled holdout results and bridge checks.

## How to reproduce the disarmed camera test

Copy the model, v5 autonomy code, bridge, and camera dry-run script to a suitable Raspberry Pi Python environment. Install the compatible Picamera2, OpenCV, Ultralytics and chosen inference backend packages using their current documentation. Run:

```bash
python hydrobots_pi_camera_dryrun.py --camera --model selected_bottle_mango_v4_ncnn_model --imgsz 960 --device cpu --limit 100 --output pi_camera_bench
```

For a recorded-video demonstration, replace `--camera` with `--source your_video.avi`. The reference to the ESP32 is a software receiver model; the dry-run cannot actuate motors or the passive net.

On the real rover, implement the receiver watchdog on the ESP32 and validate the physical arming switch, emergency stop, sensor freshness, range association, intake geometry, and independent neutral output before enabling any motor commands. The next supervised milestone is a Pi camera latency test, then the ESP32/ESC bench test with independent power cutoff, then low-speed controlled water trials with the passive net and a collection confirmation sensor.

Official references: https://docs.ultralytics.com/guides/raspberry-pi and https://pip-assets.raspberrypi.com/categories/786-raspberry-pi-camera-module-3/documents/RP-008156-DS-7-picamera2-manual.pdf
