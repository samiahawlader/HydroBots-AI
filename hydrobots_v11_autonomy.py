"""Adaptive V11 perception-to-command pipeline and disarmed Pi/ESP32 bench."""
import argparse
import csv
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import statistics
import time

from hydrobots_autonomy_v5 import CollectionController, Detection, Motion, Observation, SensorPacket, TargetLock
from hydrobots_hybrid import HybridDetector
from hydrobots_pi_esp32_bridge import CommandPacket, ESP32ReferenceReceiver, PiCommandBridge, encode


@dataclass(frozen=True)
class ControlStep:
    target: Observation | None
    motion: Motion
    packet: CommandPacket
    secondary_called: bool
    detections: int
    captured_at: float
    decided_at: float

    @property
    def wire(self):
        return encode(self.packet)


class V11Autonomy:
    """Compose the selected detector, tracker, controller and command protocol.

    The default is disarmed. Simulated actuation requires an explicit constructor
    option and is used only with the reference receiver by the integration tests.
    Sensor providers must supply independently measured and associated range.
    """
    def __init__(self, detector, *, simulation=False):
        self.detector = detector
        self.simulation = simulation
        self.tracker = TargetLock()
        self.controller = CollectionController()
        self.bridge = PiCommandBridge()
        self.target = None

    def step(self, frame, captured_at, read_sensors, clock):
        boxes, secondary_called = self.detector.predict(frame, self.target)
        self.target = self.tracker.update([Detection(*box) for box in boxes], captured_at)
        sensors = read_sensors(self.target)
        now = clock()
        if not self.simulation:
            sensors = replace(sensors, operator_enable=False)
        motion = self.controller.update(self.target, sensors, now)
        packet = self.bridge.command(motion, sensors.operator_enable, sensors.emergency_stop)
        if packet.left or packet.right or packet.net_window:
            # A command may not outlive either its supporting observation or
            # sensor packet. Reserve 20 ms for processing/transport overhead;
            # real hardware must separately verify this budget.
            remaining = min(self.target.timestamp + self.controller.frame_timeout,
                            sensors.timestamp + self.controller.sensor_timeout) - now
            ttl = math.floor(remaining * 1000) - 20
            if ttl < 1:
                motion = self.controller.stop('COMMAND_DEADLINE', self.target.track_id)
                packet = replace(packet, left=0, right=0, net_window=False)
            else:
                packet = replace(packet, ttl_ms=min(packet.ttl_ms, ttl))
        return ControlStep(self.target, motion, packet, secondary_called, len(boxes), captured_at, now)

    def disarm(self):
        return encode(self.bridge.command(Motion('DISARMED'), False))


def build_detector(primary, secondary, device):
    return HybridDetector(primary, secondary, device=device, imgsz=960, gap_frames=15,
                          secondary_imgsz=960, burst_frames=3, abort_empty_burst=True)


def run_bench(detector, output, *, source=None, camera=False, limit=100, serial_transport=None):
    """Run the actual detector and control path without motor commands."""
    import cv2
    if camera == (source is not None):
        raise ValueError('Choose exactly one camera or recorded source')
    if limit < 1:
        raise ValueError('A positive frame limit is required')
    pipeline = V11Autonomy(detector)
    receiver = ESP32ReferenceReceiver()
    output.mkdir(parents=True, exist_ok=True)
    cap = cam = None
    clock = time.monotonic
    if camera:
        from picamera2 import Picamera2
        clock = lambda: time.clock_gettime(time.CLOCK_BOOTTIME)
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(main={'size': (1280, 720), 'format': 'RGB888'}, queue=False))
        cam.start()
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f'Cannot open {source}')
    start = clock()
    records = []
    shutdown_ack = False
    try:
        while len(records) < limit:
            began = clock()
            if camera:
                # Read the frame and its metadata from the very same request.
                request = cam.capture_request(flush=True)
                try:
                    frame = request.make_array('main')
                    metadata = request.get_metadata()
                    # SensorTimestamp identifies first-pixel readout; subtract
                    # exposure to conservatively approximate the exposure start.
                    captured_at = metadata['SensorTimestamp'] / 1e9 - metadata['ExposureTime'] / 1e6
                    if not math.isfinite(captured_at) or not 0 <= captured_at <= clock():
                        raise RuntimeError('Invalid camera timestamp')
                finally:
                    request.release()
            else:
                captured_at = began
                ok, frame = cap.read()
                if not ok:
                    break
            step = pipeline.step(frame, captured_at, lambda target: SensorPacket(timestamp=clock()), clock)
            response = receiver.receive(step.wire, round((step.decided_at-start)*1000), False, False)
            assert not (step.packet.armed or step.packet.left or step.packet.right or step.packet.net_window)
            assert not (response.left or response.right or response.net_window)
            ack = serial_transport.exchange(step.wire) if serial_transport else None
            records.append(dict(frame=len(records), observed=bool(step.target and step.target.observed),
                                confirmed=bool(step.target and step.target.confirmed),
                                track_id=step.target.track_id if step.target else '', detection_count=step.detections,
                                secondary_called=int(step.secondary_called), frame_age_ms=round((step.decided_at-captured_at)*1000, 3),
                                processing_ms=round((clock()-began)*1000, 3), state=step.motion.state,
                                sequence=step.packet.seq, ttl_ms=step.packet.ttl_ms, receiver_state=response.status,
                                left=response.left, right=response.right, net_window=int(response.net_window),
                                serial_ack_ms=ack['ack_ms'] if ack else ''))
    finally:
        # Even on a detection or serial error, attempt one neutral shutdown.
        neutral = pipeline.disarm()
        try:
            receiver.receive(neutral, round((clock()-start)*1000), False, False)
            if serial_transport:
                serial_transport.exchange(neutral)
                shutdown_ack = True
        finally:
            if cap is not None:
                cap.release()
            if cam is not None:
                cam.stop(); cam.close()
    if not records:
        raise RuntimeError('No frames captured')
    with (output/'integration_frames.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0]); writer.writeheader(); writer.writerows(records)
    ages = [row['frame_age_ms'] for row in records]
    measured = [row['processing_ms'] for row in records[1:]] or [records[0]['processing_ms']]
    summary = dict(source='Camera Module 3' if camera else str(source), frames=len(records),
                   observed_frames=sum(row['observed'] for row in records), confirmed_frames=sum(row['confirmed'] for row in records),
                   secondary_calls=sum(row['secondary_called'] for row in records),
                   median_processing_ms=statistics.median(measured), approximate_fps=1000/statistics.mean(measured),
                   stale_frame_count=sum(age > 250 for age in ages), max_frame_age_ms=max(ages),
                   p95_frame_age_ms=sorted(ages)[math.ceil(.95*len(ages))-1],
                   serial_acks=sum(row['serial_ack_ms'] != '' for row in records), shutdown_ack=shutdown_ack,
                   motion_frames=sum(bool(row['left'] or row['right'] or row['net_window']) for row in records))
    (output/'integration_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--camera', action='store_true')
    src.add_argument('--source', type=Path)
    parser.add_argument('--model', type=Path, default=Path('models/selected_bottle_mango_v9.pt'))
    parser.add_argument('--secondary-model', type=Path, default=Path('models/candidate_bottle_yolo11s_v10.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--serial-port', help='Optional disarmed ESP32 bench USB port')
    args = parser.parse_args()
    detector = build_detector(args.model, args.secondary_model, args.device)
    if args.serial_port:
        from hydrobots_serial_bench import SerialBenchTransport, open_serial
        with open_serial(args.serial_port) as port:
            time.sleep(2)
            run_bench(detector, args.output, camera=args.camera, source=args.source, limit=args.limit,
                      serial_transport=SerialBenchTransport(port))
    else:
        run_bench(detector, args.output, camera=args.camera, source=args.source, limit=args.limit)


if __name__ == '__main__':
    main()
