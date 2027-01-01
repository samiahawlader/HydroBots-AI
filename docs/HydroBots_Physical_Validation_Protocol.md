# HydroBots physical validation and research protocol

## Scope and hardware readiness

The current software baseline is the selected V9 bottle detector and adaptive V11 search assistance, the v5 target lock and collection controller, and the Pi–ESP32 command protocol. The [integrated V11 disarmed bench](V11_Autonomy_Integration_Report.md) has passed software and simulated serial testing. The project hardware plan specifies Raspberry Pi 5, Camera Module 3, ESP32, two reversible thrusters and a passive net. Actual ESC pulse measurements, motor orientation, sensor selection, camera height, intake geometry, and battery specifications must be recorded before enabling movement.

## Stage 1 — Disarmed perception bench

1. Install the Raspberry Pi camera and chosen inference backend using their supported software packages.
2. Run the integrated V11 camera bench for at least 100 frames in each backend at 960 pixels and compare V9. Record median and 95th-percentile frame age, stale-frame count, confirmed-target continuity and process failures. Run the optional USB bench with the actual disarmed ESP32-S3 and verify neutral acknowledgements.
3. Repeat on a bottle at several measured distances and locations within the camera view. Keep all motor outputs disconnected and record the capture timestamps, lighting and camera geometry.
4. Compare backend speed and detection quality on the Pi. Select the backend based on observed performance and the control-system timing budget.

## Stage 2 — Sensor and ESP32 bench

1. Record exact ESP32 board, ESC model, propulsion battery, independent emergency-stop hardware, and sensor models. Obtain manufacturer documentation for supported signal levels, neutral/arming sequence, motor direction and allowable operation.
2. Implement the v6 receiver on the ESP32 with a local hardware watchdog, explicit arming control, and neutral output upon lost or invalid command packets. Bench-test with no propeller actuation first.
3. Verify sensor packets include timestamps, operator-enable state, obstacle clearance, geofence state, and a target-associated range. A generic forward proximity sensor is insufficient to establish which detected bottle produced the range.
4. Calibrate camera bearing and range association with measured targets. Verify a passive-net collection sensor or independent observation can confirm a bottle is retained. Record false confirmations and missed confirmations.

## Stage 3 — Controlled moving-rover trials

Use a supervised enclosed water test area, with independently verified stopping and recovery mechanisms. Begin with one clean floating bottle and no bystanders or unintended debris. Adjust maximum thrust and intake approach only after observing the actual hull's stopping distance and drift. The simulation uses illustrative calibration values and does not establish safe hardware settings.

| Trial | Measure | Pass evidence |
|---|---|---|
| Stationary centered target | Detection, acquisition, approach and retention | Timestamped video and confirmed retained bottle |
| Off-axis target, left and right | Bearing control and convergence | Stable approach from both directions |
| Slow drifting bottle | Continuity and alignment | Stable acquisition and retention |
| Brief visual occlusion | Command stop and reacquisition | Logs show neutral output while unobserved |
| Obstacle enters path | Independent clearance interlock | Neutral output and supervised stopping |
| Sensor or communication loss | Watchdog action | Neutral output within verified hardware timeout |
| Emergency stop | Independent stop and latch | No uncommanded restart |
| Collection sensor blocked | False-confirmation rejection | No successful-collection record without verified retention |

## Stage 4 — Bangladesh inland-water research dataset

Capture low-mounted forward-facing video from the actual rover on ponds, canals, rivers or other appropriate inland-water sites, including muddy and green water, reflections, vegetation, shadows, clear and partially submerged bottles, clutter and bottle-free scenes. Use clean retrievable items and recover all test bottles. Record independent recording-session IDs and site labels. Avoid recording identifiable people or private information wherever practical.

Annotate bottle bounding boxes and track identities through selected complete clips. Record visibility and occlusion, bottle type, approximate range, lighting condition and difficult negatives. Preserve original videos, timestamps and annotation versions. Split by recording session or site before model tuning, and reserve a held-out set for final evaluation.

### Research measurements

- Detection: precision, recall, mAP50 and mAP50–95 by environment, target size and illumination.
- Tracking: ID switches, verified target reacquisition, longest uninterrupted confirmed track, and tracking coverage against annotated identities.
- Collection: successful retained bottles / attempted collections, time to capture, loss or timeout events, and intervention counts.
- Deployment: frame latency and throughput on the Raspberry Pi, command-age distribution, watchdog events, energy use measured with actual hardware, and observed stopping distance.

Maintain the selected detector as a baseline and compare each improvement on the same site-separated validation and test partitions. Preserve failed trials as well as successes.
