"""Bottle target tracking and supervised approach logic; offline replay and simulation."""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import csv
import json
import math


@dataclass(frozen=True)
class Target:
    track_id: int
    confidence: float
    cx: float  # normalized horizontal center, 0 left and 1 right
    area: float


@dataclass(frozen=True)
class Sensors:
    clearance: bool = False
    range_m: float | None = None
    intake_confirmed: bool = False
    emergency_stop: bool = False


@dataclass(frozen=True)
class Command:
    state: str
    target_id: int | None = None
    left: float = 0.0
    right: float = 0.0
    intake: bool = False


@dataclass
class Controller:
    confidence: float = .30
    stable_frames: int = 4
    lost_frames: int = 5
    alignment: float = .10
    intake_range_m: float = .30  # placeholder; calibrate with the actual intake geometry
    max_throttle: float = .25
    max_frame_gap: float = .5
    target_id: int | None = None
    stable: int = 0
    lost: int = 0
    last_time: float | None = None
    collected: bool = False

    def update(self, targets: list[Target], sensors: Sensors, timestamp: float) -> Command:
        if sensors.emergency_stop:
            self.stable = 0
            self.last_time = timestamp
            return Command('EMERGENCY_STOP', self.target_id)
        if self.last_time is not None and (timestamp <= self.last_time or timestamp-self.last_time > self.max_frame_gap):
            self.stable = 0
            self.last_time = timestamp
            return Command('STALE_FRAME', self.target_id)
        self.last_time = timestamp
        if self.collected:
            return Command('COLLECTED', self.target_id)
        valid = [t for t in targets if t.confidence >= self.confidence and 0 <= t.cx <= 1
                 and 0 < t.area <= 1]
        if self.target_id is None and valid:
            # Prefer large, centered, confident targets, then maintain their identity.
            chosen = max(valid, key=lambda t: t.confidence*math.sqrt(t.area)/(1+abs(t.cx-.5)))
            self.target_id = chosen.track_id
        target = next((t for t in valid if t.track_id == self.target_id), None)
        if target is None:
            self.stable = 0
            self.lost += 1
            if self.lost >= self.lost_frames:
                self.target_id = None
            return Command('LOST' if self.target_id is not None else 'SEARCH', self.target_id)
        self.lost = 0
        self.stable += 1
        if self.stable < self.stable_frames:
            return Command('ACQUIRE', self.target_id)
        if not sensors.clearance:
            return Command('BLOCKED_OR_UNVERIFIED', self.target_id)
        # A camera bounding-box area is insufficient for a physical intake distance.
        range_valid = sensors.range_m is not None and math.isfinite(sensors.range_m) and sensors.range_m > 0
        if not range_valid:
            return Command('RANGE_UNVERIFIED', self.target_id)
        error = 2 * (target.cx - .5)
        if sensors.range_m <= self.intake_range_m:
            if abs(error) > self.alignment:
                return Command('NEAR_UNALIGNED', self.target_id)
            if sensors.intake_confirmed:
                self.collected = True
                return Command('COLLECTED', self.target_id)
            return Command('INTAKE_REQUEST', self.target_id, intake=True)
        # Differential propulsion, with forward only after alignment.
        turn = min(self.max_throttle, max(-self.max_throttle, error * .25))
        forward = self.max_throttle * max(0., 1 - abs(error)/.55)
        forward *= min(1., (sensors.range_m - self.intake_range_m)/.7)
        clamp = lambda value: max(-self.max_throttle, min(self.max_throttle, value))
        return Command('APPROACH' if abs(error) <= .25 else 'ALIGN', self.target_id,
                       clamp(forward+turn), clamp(forward-turn))


def simulation():
    c = Controller()
    target = lambda x, area=.02: Target(7, .85, x, area)
    commands = []
    def step(targets, sensors):
        cmd = c.update(targets, sensors, (len(commands)+1)*.1)
        commands.append(cmd)
        return cmd
    # Never move on an unverified obstacle/range input; acquire a stable ID.
    for _ in range(4):
        step([target(.75)], Sensors())
    assert commands[-1].state == 'BLOCKED_OR_UNVERIFIED' and commands[-1].left == commands[-1].right == 0
    assert step([target(.75)], Sensors(clearance=True)).state == 'RANGE_UNVERIFIED'
    right = step([target(.75)], Sensors(True, 2.0))
    assert right.left > right.right and right.state == 'ALIGN'
    approach = step([target(.51)], Sensors(True, 1.1))
    assert approach.left > 0 and approach.right > 0 and approach.state == 'APPROACH'
    lost = step([], Sensors(True, 1.0))
    assert lost.state == 'LOST' and lost.left == lost.right == 0
    for _ in range(4):
        step([target(.51)], Sensors(True, .25))
    assert commands[-1].state == 'INTAKE_REQUEST' and commands[-1].intake and commands[-1].left == 0
    assert step([target(.51)], Sensors(True, .25, True)).state == 'COLLECTED'
    assert step([target(.51)], Sensors(True, .25, True, True)).state == 'EMERGENCY_STOP'
    return [asdict(c) for c in commands]


def replay(model_path: Path, videos: Path, output: Path, device='0', imgsz=768):
    import cv2
    from ultralytics import YOLO
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for video in sorted(videos.glob('*.avi')):
        model = YOLO(str(model_path))
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS) or 10.
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(output/(video.stem+'.mp4')), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width,height))
        if not capture.isOpened() or not writer.isOpened():
            raise RuntimeError(f'Cannot open video or output for {video}')
        controller = Controller(max_frame_gap=max(.5, 2/fps))
        records = []
        unique_ids = set()
        frame_count = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                result = model.track(frame, persist=True, tracker='bytetrack.yaml', imgsz=imgsz,
                                     conf=.15, iou=.5, device=device, verbose=False)[0]
                targets = []
                if result.boxes is not None and result.boxes.id is not None:
                    boxes = result.boxes
                    for track_id, confidence, xywh in zip(boxes.id.int().cpu().tolist(),
                                                           boxes.conf.cpu().tolist(), boxes.xywhn.cpu().tolist()):
                        targets.append(Target(track_id, confidence, xywh[0], xywh[2]*xywh[3]))
                        unique_ids.add(track_id)
                # Recorded videos have no synchronized proximity, obstacle or intake sensors.
                cmd = controller.update(targets, Sensors(), (frame_count+1)/fps)
                records.append(dict(frame=frame_count, time_s=round(frame_count/fps,4),
                                    tracks=len(targets), **asdict(cmd)))
                annotated = result.plot()
                cv2.putText(annotated, f'OFFLINE | {cmd.state} | target {cmd.target_id}', (15,30),
                            cv2.FONT_HERSHEY_SIMPLEX,.65,(0,230,255),2,cv2.LINE_AA)
                writer.write(annotated)
                frame_count += 1
        finally:
            capture.release(); writer.release()
        with (output/(video.stem+'.csv')).open('w', newline='') as f:
            if records:
                csv_writer=csv.DictWriter(f, fieldnames=list(records[0])); csv_writer.writeheader(); csv_writer.writerows(records)
        summaries.append(dict(video=video.name, frames=frame_count, tracked_frames=sum(r['tracks']>0 for r in records),
                              unique_track_ids=len(unique_ids), stable_target_frames=sum(r['state']=='BLOCKED_OR_UNVERIFIED' for r in records),
                              motion_commands=sum(bool(r['left'] or r['right']) for r in records)))
    (output/'replay_summary.json').write_text(json.dumps(summaries,indent=2))
    return summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path)
    parser.add_argument('--videos', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--imgsz', type=int, default=768)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    simulated = simulation()
    (args.output/'controller_simulation.json').write_text(json.dumps(simulated, indent=2))
    print('SIMULATION PASSED', len(simulated), 'steps', flush=True)
    if args.model and args.videos:
        print('REPLAY', json.dumps(replay(args.model,args.videos,args.output,args.device,args.imgsz)), flush=True)
