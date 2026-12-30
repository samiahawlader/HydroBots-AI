# Hardware inventory and calibration record

Complete these fields from the actual components and manufacturer documentation during the first hardware session. Record measured calibration values before enabling motion.

| Item | Actual model / specification | Measured value or document |
|---|---|---|
| Raspberry Pi | Pi 5, RAM and OS version | |
| Camera | Camera Module 3 variant, cable and mount | Camera height, tilt, field of view |
| ESP32 | Exact board, revision, flash, PSRAM, USB mode | Serial port and board profile |
| Left/right thrusters | ESC-compatible motor model and direction | Verified orientation |
| ESCs | Model and firmware | Rated signal levels, neutral, deadband, forward/reverse range, arming procedure |
| Power supply and propulsion battery | Rated voltage, current and protection | Measured battery voltage, ground reference and approved wiring |
| Independent arming and emergency stop | Switch/contact/circuit specification | Verified neutral and stop response |
| Obstacle sensor | Exact model and mount | Range, blind zone, update rate |
| Target range sensor | Exact model and target association method | Distance calibration and uncertainty |
| Intake / passive net sensor | Model and mounting | Retention confirmation threshold and failure cases |
| Hull and test area | Dimensions, intake geometry, supervised boundaries | Stopping distance and slow approach conditions |

Keep a separate timestamped log for each test session with firmware and model checksums, Pi OS version, sensor calibration, video file, controller logs, observed outcomes and interventions.
