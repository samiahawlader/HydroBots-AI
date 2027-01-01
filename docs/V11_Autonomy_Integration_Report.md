# Adaptive V11 autonomous tracking and collection integration

## Integrated software

The V11 autonomy pipeline combines the selected YOLO11n V9 checkpoint, adaptive full-resolution YOLO11s search assistance, the existing TargetLock tracker, CollectionController, and the checksummed Pi–ESP32 command protocol. It uses the 960/960-pixel policy, a 15-frame minimum search-burst interval, up to three secondary frames, and early cancellation of empty search bursts.

The production bench defaults to disarmed. It reads matching Camera Module 3 frame and capture metadata, records frame age at decision time, and rejects physically invalid timestamps. It accepts separately measured sensor data through a provider interface. The controller requires a confirmed observed bottle, associated target range, independent path clearance, geofence clearance, and explicit arm state. Collection confirmation requires a fresh clear-to-blocked intake-beam sequence. Only the software simulation may authorize logical motor output.

An actuating simulated command is limited to the remaining freshness interval of its supporting frame and sensor packet, with a 20 ms reserved transport budget. This does not replace measurement of real transport latency. The ESP32 receiver independently enforces bounded TTL, sequence and CRC checks, physical arming, neutral rearm, and emergency-stop latch. The existing ESP32 bench firmware remains disarmed and initializes no motor output pins.

## MangoLab test results

| Test | Verified result |
|---|---|
| Existing controller regression | 26/26 |
| Existing closed-loop regression | 9/9 |
| Existing Pi–ESP32 protocol regression | 21/21 |
| Existing simulated serial transport regression | 9/9 |
| V11 focused integration checks | 15/15 |
| V11 closed-loop simulated scenarios | 10/10, zero safety violations |
| Native C++ receiver parity | 7,109 Python-generated packet and watchdog events matched |
| Mocked camera adapter | 3/3, valid/missing/future metadata |
| Actual adaptive V11 model with ten FloW videos | 608/608 decoded frames and 608/608 disarmed loopback acknowledgements, zero motor/net commands |
| CPU-only integrated replay | PyTorch and NCNN each completed 129 frames; zero motor/net commands |

The ten video inputs were source-matched to the original 70-video FloW evaluation by CRC32, byte count and decoded frame count. The camera adapter tests use mocked request metadata and check release, cleanup and neutral shutdown. The host-native C++ check compiles the exact ESP32 receiver header and processes the simulated event trace; the physical ESP32 has not yet been flashed or serial-tested for this milestone. The ten-video replay uses genuine model predictions, a software reference receiver, and simulated neutral USB acknowledgements. The closed-loop collection scenarios use illustrative kinematics and simulated measurements.

### V11 closed loop

| Scenario | Result |
|---|---|
| Centered stationary bottle | Simulated collection |
| Right-offset bottle | Simulated collection |
| Left-offset bottle | Simulated collection |
| Drifting bottle and current | Simulated collection |
| Brief visual occlusion | Simulated collection after reacquisition |
| Temporary obstacle | Simulated collection after clearance |
| Stale sensor | Simulated collection after recovery |
| Delayed inference | Simulated collection after freshness recovery |
| Emergency stop | Latched stop |
| Jammed intake | Latched timeout |

All simulated collections used the actual adaptive search policy, target tracker, collection controller, command bridge and reference receiver, with scripted model predictions. All ten scenarios had zero safety violations under the simulated conditions.

## Real-time CPU proxy measurements

Both CPU runs used the original 129-frame Sequence_85.avi. Unlike the earlier native-video tracking evaluation, this integration bench uses real elapsed camera/decode-to-decision timing, so long inference intervals can interrupt target lock.

| Backend | Frames | Approx. FPS | Median processing ms | p95 frame age ms | Frames older than 250 ms | Confirmed tracking frames |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch | 129 | 5.66 | 187.8 | 496.6 | 9 | 21 |
| NCNN | 129 | 1.89 | 497.2 | 772.2 | 129 | 0 |

The x86_64 CPU proxy did not meet the 250 ms frame freshness requirement consistently. PyTorch is the first Pi backend to benchmark because it provided fresher frames in this experiment. Actual Raspberry Pi 5 camera timing can differ, so measure it on-device before enabling autonomous motion. Independent watchdog expiry and neutral rearm remain enabled. V9 is available as a lower-computation control baseline.

## Raspberry Pi and ESP32 disarmed deployment

1. Follow the repository Raspberry Pi setup, install the specified requirements, and verify the Camera Module 3 is detected. Keep the propulsion outputs disconnected during the bench.
2. Build or flash the existing ESP32-S3 disarmed bench sketch using the board-specific settings in the firmware README. It has no configured propulsion GPIO.
3. Identify the actual USB serial device with `ls -l /dev/serial/by-id/` or `ls /dev/ttyACM*`. Use the device reported by the Pi.
4. Run the integrated video or camera comparison. A representative serial device path is shown below; substitute the device found in step 3.

```bash
python hydrobots_v11_autonomy.py --camera --device cpu --limit 100 --output runs/v11_camera_disarmed
python hydrobots_v11_autonomy.py --camera --device cpu --limit 100 --serial-port /dev/ttyACM0 --output runs/v11_esp32_disarmed
```

The command uses the two published PyTorch model checkpoints and the selected adaptive policy by default. For NCNN, use `--model models/selected_bottle_mango_v9_ncnn_model --secondary-model models/yolo11s_ncnn_model`. For recorded video use `--source /path/to/video.avi` in place of `--camera`. The output records sequence, TTL, frame age, processing latency, target confirmation, secondary calls, acknowledgements and logical receiver outputs.

5. Verify each acknowledged command reports zero left/right/net output, that neutral shutdown succeeds, and record real frame age and ACK latency. Compare with the existing V9 disarmed benchmark.
6. Complete board-specific hardware adapter work using the actual ESC, sensor and hull specifications. Verify camera bearing-to-range association, independent clearance and stop signals, intake beam feedback, neutral ESC calibration, watchdog timing and supervised water tests. See [physical validation protocol](HydroBots_Physical_Validation_Protocol.md).

The Picamera2 capture timestamp and flush semantics are described in the [official Picamera2 manual](https://pip-assets.raspberrypi.com/categories/659-raspberry-pi-high-quality-camera/documents/RP-008156-DS-7-picamera2-manual.pdf#page=39).

## Reproduce software tests

```bash
python hydrobots_v11_integration_test.py --output runs/v11_simulation
python hydrobots_v11_integration_test.py --output runs/v11_camera_mock --camera-self-test
g++ -std=c++17 -Wall -Wextra -O2 firmware/HydroBots_ESP32_Bench/v11_receiver_trace_check.cpp -o /tmp/hydrobots_receiver_check
/tmp/hydrobots_receiver_check runs/v11_simulation/receiver_trace.tsv
```

- [Autonomy pipeline](../hydrobots_v11_autonomy.py)
- [Integration test suite](../hydrobots_v11_integration_test.py)
- [Simulation and real-video summary](../results/v11_autonomy_integration/summary.json)
- [Native receiver parity result](../results/v11_autonomy_integration/cpp_parity.txt)
- [Camera adapter checks](../results/v11_autonomy_integration/camera_adapter_checks.json)
- [PyTorch CPU results](../results/v11_autonomy_integration/cpu_pytorch/integration_summary.json)
- [NCNN CPU results](../results/v11_autonomy_integration/cpu_ncnn/integration_summary.json)
- [MangoLab integration log](../results/v11_autonomy_integration/logs/full.log)