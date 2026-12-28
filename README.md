# HydroBots AI — floating bottle detection and rover autonomy

HydroBots is a floating waste-collection rover for inland waters, including ponds, canals and rivers in Bangladesh. This repository contains the trained bottle detector, target tracker, collection-controller software, Raspberry Pi inference preparation, and ESP32-S3 bench firmware for the team's first bottle-collection milestone.

## Current status

The AI model, controller simulations and software deployment preparation are complete for teammate handoff. The Raspberry Pi, actual ESP32 board, sensors, thrusters and passive net must still be assembled, calibrated and tested on the rover. The onboard ESP32 firmware checks have been compiled but have not yet been executed on the physical board. The full software system is not an experimentally validated autonomous watercraft yet.

| Milestone | Verified result |
|---|---|
| Bottle detection | YOLO11n, 960-pixel selected v4 model |
| Published inland-water test set | 85.11% mAP50, 40.64% mAP50–95 |
| NCNN deployment export | 84.90% mAP50, 40.90% mAP50–95 |
| FloW v5 video replay | 72 observed target frames, 16 confirmed, across 214 frames |
| Controller simulation | 26/26 checks passed |
| Closed-loop simulation | 9/9 scenarios passed; 7 simulated collections and 2 controlled fault stops |
| Pi–ESP32 software protocol | 21/21 checks passed in MangoLab and locally |
| ESP32-S3 bench firmware | Successfully compiled for generic ESP32S3 Dev Module, no hardware flashing yet |

The earlier ByteTrack replay at 960 pixels observed tracks on 26 frames, with seven stable target frames. V5 uses a different single-target confirmation rule. These counts are qualitative continuity measurements because the supplied videos lack labelled bottle identities. The 85.11% mAP50 is detection average precision on a published test set, not a measured probability of collection or a Bangladesh field accuracy claim.

## Repository map

| File or folder | Purpose |
|---|---|
| `models/` | Selected PyTorch model and exported NCNN model |
| `hydrobots_autonomy_v5.py` | Target lock, reacquisition and collection-controller state machine |
| `hydrobots_closed_loop_sim.py` | Nine closed-loop simulation scenarios |
| `hydrobots_pi_camera_dryrun.py` | Recorded-video or Pi camera bench test, always disarmed |
| `hydrobots_pi_esp32_bridge.py` | Checksummed motor-command protocol and reference receiver |
| `hydrobots_tracking_eval.py` | Ground-truth tracking evaluation |
| `hydrobots_flow_zip_replay.py` | Inventory and batch replay of raw FloW ZIP archives |
| `firmware/HydroBots_ESP32_Bench/` | Arduino-compatible source and bench instructions |
| `firmware/HydroBots_ESP32_Bench_Firmware_Backup.zip` | Generic compiled firmware and debug/build artifacts |
| `training/` | Colab notebooks and MangoLab training/evaluation sources |
| `data/` | Dataset manifests, complete video inventory and unreviewed annotation template |
| `results/` | Recorded metrics, per-frame replay results, simulations and CPU measurements |
| `docs/` | Deployment report, physical validation protocol and recovery instructions |

## 1. Quick software test on any computer

Clone this private repository after your GitHub collaborator invitation is accepted. Python 3.10 or newer is required by the controller's type annotations. The four checks below use Python's standard library and do not need a GPU or physical device.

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

Use the team's Raspberry Pi 5 with a supported 64-bit Raspberry Pi OS, the Camera Module 3 correctly connected, and the actual ESP32, reversible ESCs, thrusters and passive net assembled separately. For the first camera test, keep the motor outputs disconnected and all actuation disarmed. Confirm camera connector and cable compatibility using the official Raspberry Pi documentation.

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
python hydrobots_pi_camera_dryrun.py --camera --model models/selected_bottle_mango_v4.pt --imgsz 960 --device cpu --limit 100 --output runs/pi_pytorch
python hydrobots_pi_camera_dryrun.py --camera --model models/selected_bottle_mango_v4_ncnn_model --imgsz 960 --device cpu --limit 100 --output runs/pi_ncnn
```

For a recorded clip on the Pi or PC, replace `--camera` with `--source /path/to/Sequence_85.avi`. The output directories contain the frame-level CSV and a summary with processing time, target continuity and motion frames. Motion frames must be zero for these bench tests. If NCNN is unavailable, follow the current [Ultralytics Raspberry Pi guide](https://docs.ultralytics.com/guides/raspberry-pi) for your installed OS and keep the PyTorch model as a comparison.

The 960-pixel model is the initial quality-first setting. On MangoLab, 640, 768 and 960 pixels achieved validation mAP50 of 77.72%, 85.47%, and 88.55% respectively. The actual Pi timing can differ from the university CPU. Record the Pi's processing latency and the vision-to-command timing budget before selecting a deployment setting.

## 3. ESP32-S3 bench, then hardware integration

The team hardware plan uses two reversible brushless thrusters driven by appropriate ESCs, an ESP32-S3 and a passive front collection net. The ESP32 bench firmware deliberately does not initialize PWM or motor GPIO. It validates the C++ receiver protocol and keeps physical actuation disarmed. See [the firmware README](firmware/HydroBots_ESP32_Bench/README.md).

1. Select the exact ESP32-S3 board profile and USB serial configuration in Arduino IDE; the included build used generic `esp32:esp32:esp32s3`, Arduino ESP32 core 3.3.10.
2. With propulsion and intake actuators disconnected, build and upload `firmware/HydroBots_ESP32_Bench/HydroBots_ESP32_Bench.ino` to the board. Open the serial monitor at 115200 baud. Capture the onboard self-test output and verify `BENCH_RESULTS 21/21`.
3. Record the exact ESC, battery, wiring, physical arming/stop hardware and sensor models. Verify the ESC manufacturer's signal voltage, arming sequence and neutral/forward/reverse pulse values. Do not use generic assumed pulse widths.
4. Connect and calibrate sensor measurements, camera bearing, obstacle clearance, target-associated distance, independent emergency stopping and the passive-net collection confirmation sensor. The Pi controller expects explicit, fresh sensor data and an operator enable signal. The `net_window` signal requests collection verification; it does not drive a motorized net.
5. Adapt the verified receiver core into the live ESP32 motor adapter. The receiver's independent watchdog and physical stop must override all Pi motor commands. Bench-test with no propulsion actuation before enabling controlled thruster tests.
6. Verify stopping distance, slow approach speed, sensor fault response and physical collection in a supervised enclosed water test. Read [the physical validation protocol](docs/HydroBots_Physical_Validation_Protocol.md) for the staged pass criteria and research logging.

Neither this repository nor the compiled bench firmware is a plug-and-play motor controller. The Pi camera dry-run and ESP32 firmware do not command actual thrusters. The remaining hardware-specific work is explicitly identified so the team can calibrate it with the real components.

## 4. Dataset sources and original FloW videos

| Material | Usage |
|---|---|
| RF100-VL floating-waste, 2,934 images | Initial labelled bottle detection training and testing |
| FloatingWaste-I, 1,621 retained images | Additional low-angle inland-water transfer training and independent published test partition |
| FloW raw archive 001–050 (25 AVI clips) | `Sequence_24.avi` used for qualitative replay |
| FloW raw archive 051–100 (3 AVI clips) | `Sequence_85.avi` used for replay and CPU deployment tests |
| FloW raw archive 101–150 (42 AVI clips) | `Sequence_102.avi` used for qualitative replay |

The three original teammate ZIPs contain 70 AVI recordings in total and have all been backed up. Three representative clips (one from each archive) were processed in the validated experiments. The other 67 clips have not yet been replayed. The FloW videos are unlabelled, so they were kept separate from training ground truth. This repository includes a 70-clip inventory and a batch replay utility for the full set.

### Replay the complete 70-clip collection

Download the three ZIPs from the raw video Drive folder. The program reads one clip at a time into temporary storage and writes resumable qualitative tracking results. The validation code does not use its predictions as training labels.

```bash
python hydrobots_flow_zip_replay.py --archives /path/to/Video_Sequence_001_050.zip /path/to/Video_Sequence_051_100.zip /path/to/Video_Sequence_101_150.zip --output runs/full_flow_inventory --list-only
python hydrobots_flow_zip_replay.py --archives /path/to/Video_Sequence_001_050.zip /path/to/Video_Sequence_051_100.zip /path/to/Video_Sequence_101_150.zip --model models/selected_bottle_mango_v4.pt --output runs/full_flow_replay --imgsz 960 --device 0
```

Substitute the actual ZIP filenames; use `--device cpu` on a CPU-only computer. For identity-level evaluation, label a selected bottle consistently through each clip using `data/HydroBots_FloW_Track_Annotation_Template.csv`. Mark `status` as `visible`, `occluded`, `absent`, `ignore`, or leave `unreviewed`; for visible target frames include a stable `truth_id` and normalized `x1,y1,x2,y2` coordinates. Produce matching predictions and score the annotations:

```bash
python hydrobots_tracking_eval.py replay --model models/selected_bottle_mango_v4.pt --videos /path/to/three_clips --output runs/predictions.csv --device 0
python hydrobots_tracking_eval.py score --truth data/HydroBots_FloW_Track_Annotation_Template.csv --predictions runs/predictions.csv --output runs/tracking_scores.json
```

The template is intentionally unreviewed; scoring requires genuine ground-truth annotations. The next research dataset should include complete rover-mounted recordings from Bangladesh inland waters with site-separated holdout sessions, muddy and green water, reflections, vegetation, partly submerged bottles, and negative scenes.

## 5. Backups, model files and reproduction

The model files needed for inference are in this repository. The larger prepared datasets, raw video ZIPs, training checkpoints, plots, prediction videos, and complete experiment archives are kept in Drive to maintain a manageable Git repository. Your project owner must grant teammates access to the private Drive folders in addition to the GitHub repository.

- [Complete model, training and autonomy backups](https://drive.google.com/drive/folders/1iS1OhZIrEO4PGE44vno1m-4ucN7LIYwu)
- [All three original FloW ZIPs](https://drive.google.com/drive/folders/1nOsSimgL7cOAQG3Jh_3BYqbN8eXlhiMD)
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

The repository is private for team collaboration. Review dataset source permissions and applicable software/model licenses before external distribution or publication.
