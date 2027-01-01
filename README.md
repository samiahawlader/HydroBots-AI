# HydroBots AI — floating bottle detection and rover autonomy

HydroBots is a floating waste-collection rover for inland waters, including ponds, canals and rivers in Bangladesh. This repository contains a trained bottle detector, target tracker, collection-controller software, Raspberry Pi deployment artifacts, and ESP32-S3 bench firmware.

## Current status

The AI model, controller simulations and software deployment preparation have been validated in software. Hardware-level integration requires camera and sensor calibration, ESC and thruster testing, and supervised collection trials. The ESP32-S3 firmware has been compiled for bench testing, with on-device verification pending.

| Milestone | Verified result |
|---|---|
| Bottle detection | YOLO11n, selected V9 model at 960 pixels |
| FloatingWaste-I held-out test | 81.60% mAP50, 39.98% mAP50–95 (V9) |
| NCNN deployment export | 81.16% mAP50, 39.37% mAP50–95 (V9, same test) |
| V9 disarmed deployment replay | PyTorch and NCNN each decoded 129 frames with zero motion commands |
| FloW video replay | Both V9 and YOLO11s: 70/70 recordings, 7,704 frames; V9 confirms targets in 66/70 videos at 960 pixels and YOLO11s in 69/70 (70/70 with fallback) |
| Adaptive V11 full replay | 70/70 recordings, 67 confirmed-target videos, 3,987 confirmed frames; secondary inference on 3.21% of frames |
| Multi-domain validation | YOLO11n, YOLO11s and YOLO11m compared on 1,162 validation and 1,287 held-out images; V9 remains selected for deployment |
| PoTATO low-angle freshwater benchmark | 90.01% mAP50, 53.58% mAP50–95 on 978 held-out images (V9) |
| Controller simulation | 26/26 checks passed |
| Closed-loop simulation | 9/9 scenarios passed; 7 simulated collections and 2 controlled fault stops |
| Pi–ESP32 software protocol | 21/21 checks passed in MangoLab and locally |
| ESP32-S3 bench firmware | Successfully compiled for generic ESP32S3 Dev Module, no hardware flashing yet |
| USB serial readiness | Nine simulated serial tests passed; real board bench ready |

V9 combines 85% of V8's fine-tuned model weights with 15% of V4's weights. It was selected using equal-weight mean validation mAP50–95 across RF100-VL Floating Waste, FloatingWaste-I and PoTATO, subject to retaining each earlier validation domain within one percentage point of V4. Four additional replay-training epochs were also evaluated. See [the V9 report](docs/PoTATO_v9_Validation_Report.md) for validation and independent test comparisons. V4 and V8 remain available for comparative testing. V9 decoded all 70 FloW recordings, and source CRC, byte counts and frame counts match the V4 replay. At 960 pixels, confirmed-target frames increased from 1,240 to 3,956 and confirmed-target videos increased from 55 to 66. The optional 1280-pixel fallback confirms targets in 67 videos and 4,493 frames. Video metrics measure predicted tracking continuity without ground-truth bottle identities. The 960-pixel policy remains the deployment default. The V10 YOLO11s replay covers more recordings, while V9 has stronger sustained target locks and faster CPU inference. See [the complete tracking and deployment comparison](docs/FloW_V10s_Tracking_Deployment_Report.md). Autonomous collection and regional field performance require physical validation.

The V10 capacity experiment compared larger YOLO11s and YOLO11m models against V9. YOLO11s achieved the highest equal-weight validation mean (47.57% mAP50–95) and improved PoTATO and the regional test. V9 remains selected under the per-domain preservation rule. See [the V10 capacity comparison](docs/YOLO11_Capacity_V10_Report.md).

The V11 hybrid uses V9 for continuous detection and invokes YOLO11s selectively during target reacquisition. Across all 70 FloW recordings, the conservative 15-frame policy confirmed targets in 67 recordings and 3,981 frames, using YOLO11s on 6.02% of frames. V9 remains the default until Raspberry Pi timing is verified. See [the hybrid tracking and deployment report](docs/V11_Hybrid_Tracking_Deployment_Report.md).

Adaptive V11 is the preferred hybrid for disarmed Raspberry Pi 5 benchmarking. On all 70 FloW recordings (7,704 frames), it confirmed targets in 67 recordings and 3,987 frames, retained every recording confirmed by the original conservative hybrid, and reduced YOLO11s search calls from 464 to 247 (46.8%). MangoLab CPU proxy throughput improved by 13.5% in PyTorch and 12.2% in NCNN. V9 remains the initial integrated-control default until device-specific timing is validated. See [the full adaptive evaluation](docs/FloW70_V11_Adaptive_Report.md) and [the initial Pi optimization report](docs/V11_Pi_Optimization_Report.md).

Adaptive V11 is integrated with the target tracker, collection controller and Pi–ESP32 command protocol. MangoLab passed 15 focused integration checks, ten simulated collection/fault scenarios, three mocked camera-adapter checks and 7,109 host-native C++ receiver parity events. All 608 real-video frames received neutral loopback acknowledgements. The integrated Raspberry Pi entry point is `hydrobots_v11_autonomy.py`. See [the autonomy integration and deployment report](docs/V11_Autonomy_Integration_Report.md).

## Repository map

| File or folder | Purpose |
|---|---|
| `models/` | Selected PyTorch model and exported NCNN model |
| `hydrobots_autonomy_v5.py` | Target lock, reacquisition and collection-controller state machine |
| `hydrobots_closed_loop_sim.py` | Nine closed-loop simulation scenarios |
| `hydrobots_pi_camera_dryrun.py` | Recorded-video or Pi camera bench test, always disarmed |
| `hydrobots_v11_autonomy.py` | Integrated adaptive V11 perception, target lock, controller and disarmed ESP32 bench |
| `hydrobots_pi_esp32_bridge.py` | Checksummed motor-command protocol and reference receiver |
| `hydrobots_serial_bench.py` | Real disarmed USB serial acknowledgement test |
| `hydrobots_tracking_eval.py` | Ground-truth tracking evaluation |
| `hydrobots_flow_zip_replay.py` | Inventory and batch replay of raw FloW ZIP archives |
| `firmware/HydroBots_ESP32_Bench/` | Arduino-compatible source and bench instructions |
| `firmware/HydroBots_ESP32_Bench_Firmware_Backup.zip` | Generic compiled firmware and debug/build artifacts |
| `firmware/HydroBots_ESP32_Serial_Bench_Firmware.zip` | Updated sequence-acknowledgement firmware and verified generic build |
| `training/` | Colab notebooks and MangoLab training/evaluation sources |
| `data/` | Dataset provenance, annotation template and backup integrity records |
| `results/` | Recorded metrics, per-frame replay results, simulations and CPU measurements |
| `training/mango_flow70_runner.py` | Full-frame replay and adaptive-resolution policy benchmark |
| `docs/` | Deployment report, physical validation protocol and recovery instructions |

## 1. Quick software test on any computer

Clone the repository and use Python 3.10 or newer. The four checks below use Python's standard library and run without a GPU or a physical device.

```bash
git clone https://github.com/samiahawlader/HydroBots-AI.git
cd HydroBots-AI
python hydrobots_autonomy_v5.py --output runs/controller
python hydrobots_closed_loop_sim.py --output runs/closed_loop
python hydrobots_pi_esp32_bridge.py --output runs/bridge
python hydrobots_tracking_eval.py self-test
```

Expected results are 26 controller checks, nine closed-loop scenarios, 21 Pi–ESP32 checks, and one tracking-evaluation self-test. The simulation plant is illustrative, and its range, current, throttle and intake tolerances are not calibrated hardware settings.

## 2. Raspberry Pi 5 and Camera Module 3 setup

Use a Raspberry Pi 5 with supported 64-bit Raspberry Pi OS and Camera Module 3. The perception software interfaces with an ESP32-S3 control architecture for reversible ESCs, dual thrusters and a passive net. Keep the motor outputs disconnected and actuation disarmed during the first camera test. Confirm camera connector and cable compatibility using the official Raspberry Pi documentation.

On the Pi terminal, install the camera and Python environment. The system-site-packages virtual environment allows Picamera2 to use the system-provided libcamera bindings. The model and software were validated in MangoLab with Ultralytics 8.4.255. Use that version when compatible with the Pi environment and record any changes. The Pi's CPU architecture, operating system and available package wheels determine backend compatibility.

```bash
sudo apt update
sudo apt install -y git python3-venv python3-picamera2 python3-opencv
rpicam-hello --list-cameras
rpicam-hello --nopreview -t 5000

git clone https://github.com/samiahawlader/HydroBots-AI.git
cd HydroBots-AI
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-pi.txt
```

### Run the disarmed camera bench on the Pi

Run both formats and compare their actual processing latency and confirmed-target coverage at 960 pixels. The code captures 1280 × 720 camera frames and resizes for inference. Both formats use the same trained detector.

```bash
python hydrobots_pi_camera_dryrun.py --camera --model models/selected_bottle_mango_v9.pt --imgsz 960 --device cpu --limit 100 --output runs/pi_pytorch
python hydrobots_pi_camera_dryrun.py --camera --model models/selected_bottle_mango_v9_ncnn_model --imgsz 960 --device cpu --limit 100 --output runs/pi_ncnn
```

For a disarmed comparison with the larger YOLO11s research candidate, run the same camera bench with both of its model formats.

```bash
python hydrobots_pi_camera_dryrun.py --camera --model models/candidate_bottle_yolo11s_v10.pt --imgsz 960 --device cpu --limit 100 --output runs/pi_yolo11s_pytorch
python hydrobots_pi_camera_dryrun.py --camera --model models/yolo11s_ncnn_model --imgsz 960 --device cpu --limit 100 --output runs/pi_yolo11s_ncnn
```

For the adaptive V11 disarmed benchmark, use the full-resolution search with early termination of unsuccessful bursts.

```bash
python hydrobots_pi_camera_dryrun.py --camera --model models/selected_bottle_mango_v9.pt --secondary-model models/candidate_bottle_yolo11s_v10.pt --imgsz 960 --secondary-imgsz 960 --gap-frames 15 --burst-frames 3 --abort-empty-burst --device cpu --limit 100 --output runs/pi_v11_adaptive
```

For a recorded clip on the Pi or PC, replace `--camera` with `--source /path/to/video.avi`. The output directories contain the frame-level CSV and a summary with processing time, target continuity and motion frames. Motion frames must be zero for these bench tests. If NCNN is unavailable, follow the current [Ultralytics Raspberry Pi guide](https://docs.ultralytics.com/guides/raspberry-pi) for your installed OS and keep the PyTorch model as a comparison.

The 960-pixel model is the initial quality-first setting. On MangoLab, 640, 768 and 960 pixels achieved validation mAP50 of 77.72%, 85.47%, and 88.55% respectively. The actual Pi timing can differ from the university CPU. Record the Pi's processing latency and the vision-to-command timing budget before selecting a deployment setting.

### Integrated V11 autonomy bench

Run the adaptive V11 perception-to-command pipeline disarmed. The real camera adapter records capture metadata and frame age. For the optional flashed ESP32-S3 bench connection, use the serial device shown by the Pi.

```bash
python hydrobots_v11_autonomy.py --camera --device cpu --limit 100 --output runs/v11_autonomy
ls -l /dev/serial/by-id/
python hydrobots_v11_autonomy.py --camera --device cpu --serial-port /dev/ttyACM0 --limit 100 --output runs/v11_esp32_disarmed
```

Substitute the actual serial device. The benchmark logs target tracking, freshness and receiver acknowledgements, and sends a final neutral command. The MangoLab CPU proxy recorded nine stale PyTorch frames and 129 stale NCNN frames out of 129; verify the real Pi timing before enabling physical autonomy. See [the integration report](docs/V11_Autonomy_Integration_Report.md).

## 3. ESP32-S3 bench, then hardware integration

Start with the [Raspberry Pi and ESP32 hardware bring-up guide](docs/Hardware_Bringup.md), which includes a real disarmed USB serial test, combined camera-and-ESP32 test and hardware inventory. Use the current bench firmware source for the sequence-matched acknowledgements.

The reference hardware architecture uses two reversible brushless thrusters driven by appropriate ESCs, an ESP32-S3 and a passive front collection net. The ESP32 bench firmware validates the C++ receiver protocol with physical actuation disarmed. See [the firmware README](firmware/HydroBots_ESP32_Bench/README.md).

1. Select the exact ESP32-S3 board profile and USB serial configuration in Arduino IDE; the included build used generic `esp32:esp32:esp32s3`, Arduino ESP32 core 3.3.10.
2. With propulsion and intake actuators disconnected, build and upload `firmware/HydroBots_ESP32_Bench/HydroBots_ESP32_Bench.ino` to the board. Open the serial monitor at 115200 baud. Capture the onboard self-test output and verify `BENCH_RESULTS 21/21`.
3. Record the exact ESC, battery, wiring, physical arming/stop hardware and sensor models. Verify the ESC manufacturer's signal voltage, arming sequence and neutral/forward/reverse pulse values. Do not use generic assumed pulse widths.
4. Connect and calibrate sensor measurements, camera bearing, obstacle clearance, target-associated distance, independent emergency stopping and the passive-net collection confirmation sensor. The Pi controller expects explicit, fresh sensor data and an operator enable signal. The `net_window` signal requests collection verification; it does not drive a motorized net.
5. Adapt the verified receiver core into the live ESP32 motor adapter. The receiver's independent watchdog and physical stop must override all Pi motor commands. Bench-test with no propulsion actuation before enabling controlled thruster tests.
6. Verify stopping distance, slow approach speed, sensor fault response and physical collection in a supervised enclosed water test. Read [the physical validation protocol](docs/HydroBots_Physical_Validation_Protocol.md) for the staged pass criteria and research logging.

Live hardware deployment requires an implementation of the physical motor and sensor interfaces, calibrated ESC and sensor settings, and independent stopping mechanisms. The provided bench software supports verification of the perception and communication layers before actuating thrusters.

See [PoTATO full validation](docs/PoTATO_v8_Validation_Report.md), [acquisition and reproducibility](docs/PoTATO_Acquisition.md), [robustness validation](docs/Robustness_v7_Report.md) for the controlled stress tests and [additional dataset screening](docs/Additional_Inland_Water_Datasets.md) for future data selection.

## 4. Datasets

- [RF100-VL Floating Waste](https://huggingface.co/datasets/gatilin/rf100-vl)
- [FloatingWaste-I](https://github.com/wangruichen01/FloatingWaste-I)
- [FloW: A Dataset and Benchmark for Floating Waste Detection in Inland Waters](https://github.com/ORCAUBOAT/FloW-Dataset)
- [PoTATO](https://github.com/luisfelipewb/PoTATO)
- [Plastic Bottles in Rivers Dataset](https://github.com/m0-n/Plastic-Bottles-Dataset)

### Video replay and tracking evaluation

The batch replay utility processes FloW recordings one video at a time and writes resumable tracking results. See [V9 full-video validation](docs/FloW_V9_Validation_Report.md), [the matched V4/V9 comparison](results/flow70_v9/matched_comparison.json) and [V9 per-clip measurements](results/flow70_v9/aggregate.json). Unlabelled videos support qualitative testing. Quantitative tracking evaluation requires independently annotated bottle identities and positions.

```bash
python hydrobots_flow_zip_replay.py --archives /path/to/flow_videos.zip --output runs/flow_inventory --list-only
python hydrobots_flow_zip_replay.py --archives /path/to/flow_videos.zip --model models/selected_bottle_mango_v9.pt --output runs/flow_replay --imgsz 960 --device 0
```

Use one or more source archives; use `--device cpu` on a CPU-only computer. For identity-level evaluation, label a selected bottle consistently through each clip using `data/HydroBots_FloW_Track_Annotation_Template.csv`. Mark `status` as `visible`, `occluded`, `absent`, `ignore`, or `unreviewed`; for visible target frames include a stable `truth_id` and normalized `x1,y1,x2,y2` coordinates. Produce matching predictions and score the annotations:

```bash
python hydrobots_tracking_eval.py replay --model models/selected_bottle_mango_v9.pt --videos /path/to/videos --output runs/predictions.csv --device 0
python hydrobots_tracking_eval.py score --truth data/HydroBots_FloW_Track_Annotation_Template.csv --predictions runs/predictions.csv --output runs/tracking_scores.json
```

The template is intentionally unreviewed; scoring requires genuine ground-truth annotations. The next research dataset should include complete rover-mounted recordings from Bangladesh inland waters with site-separated holdout sessions, muddy and green water, reflections, vegetation, partly submerged bottles, and negative scenes.

## 5. Backups, model files and reproduction

GitHub is the primary project source. The selected model files, inference and controller code, deployment artifacts, training scripts, and research results are included in this repository. Larger prepared datasets, original recordings and complete experiment archives are stored separately. Public dataset download sources, preparation scripts, and integrity checks enable reconstruction of the training data. The dataset sources are listed above; the repository contains reproducibility metadata and model evaluation results.

- [Complete model, training and autonomy backups](https://drive.google.com/drive/folders/1iS1OhZIrEO4PGE44vno1m-4ucN7LIYwu)
- [FloW video archive](https://drive.google.com/drive/folders/1nOsSimgL7cOAQG3Jh_3BYqbN8eXlhiMD)
- [HydroBots root project backups](https://drive.google.com/drive/folders/1otOtb_ZfglGFXxN2c5UzrhmMQuLv45HR)
- [MangoLab training project](https://mango.uiu.ac.bd/lab/p/df742727-59c2-4e02-8296-61b553ae1f4b)

See [training restoration instructions](docs/Training_and_Backup_Restore.md) and the [integrity manifest](data/HydroBots_Final_Backup_Manifest.csv). Check model files against `models/SHA256SUMS.txt`. For example, on Linux run `cd models && sha256sum -c SHA256SUMS.txt`.

## References

- [FloW dataset project and paper](https://github.com/ORCAUBOAT/FloW-Dataset)
- [FloatingWaste-I dataset](https://github.com/wangruichen01/FloatingWaste-I), Li et al., 2023, DOI: [10.3390/jmse11122234](https://doi.org/10.3390/jmse11122234).
- [RF100-VL dataset mirror](https://huggingface.co/datasets/gatilin/rf100-vl)
- [Raspberry Pi camera software documentation](https://www.raspberrypi.com/documentation/accessories/camera-software.html)
- [Picamera2 library manual](https://pip-assets.raspberrypi.com/categories/786-raspberry-pi-camera-module-3/documents/RP-008156-DS-7-picamera2-manual.pdf)
- [Ultralytics Raspberry Pi deployment guide](https://docs.ultralytics.com/guides/raspberry-pi)

Review dataset source permissions and applicable software and model licenses before external distribution or publication.





