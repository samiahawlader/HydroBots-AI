"""HydroBots temporal target lock and fail-safe collection state machine.

All commands are software outputs. Hardware integration requires calibrated sensor
and motor interfaces, a physical emergency stop, and supervised water trials.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import csv
import json
import math


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class Detection:
    cx: float
    cy: float
    width: float
    height: float
    confidence: float

    @property
    def area(self):
        return self.width * self.height

    def valid(self):
        return (all(math.isfinite(v) for v in asdict(self).values()) and
                0 <= self.cx <= 1 and 0 <= self.cy <= 1 and
                0 < self.width <= 1 and 0 < self.height <= 1 and
                0 <= self.confidence <= 1)


@dataclass(frozen=True)
class Observation:
    track_id: int
    cx: float
    cy: float
    area: float
    confidence: float
    observed: bool
    confirmed: bool
    timestamp: float


class TargetLock:
    """Single-target association with short occlusion memory and guarded acquisition."""
    def __init__(self, acquire_conf=.30, continue_conf=.12, stable_hits=3,
                 memory_seconds=.60, max_gap=.40):
        self.acquire_conf = acquire_conf
        self.continue_conf = continue_conf
        self.stable_hits = stable_hits
        self.memory_seconds = memory_seconds
        self.max_gap = max_gap
        self.serial = 0
        self.target = None
        self.last_time = None
        self.last_seen = None
        self.hits = 0
        self.strong_hits = 0
        self.vx = self.vy = 0.0

    def _clear(self):
        self.target = None
        self.last_seen = None
        self.hits = self.strong_hits = 0
        self.vx = self.vy = 0.0

    def update(self, detections, timestamp):
        if not math.isfinite(timestamp):
            self._clear()
            return None
        if self.last_time is not None and (timestamp <= self.last_time or timestamp-self.last_time > self.max_gap):
            self._clear()
            self.last_time = timestamp
            return None
        self.last_time = timestamp
        valid = [d for d in detections if d.valid() and d.confidence >= self.continue_conf]
        if self.target is not None and timestamp-self.last_seen > self.memory_seconds:
            self._clear()
        if self.target is None:
            strong = [d for d in valid if d.confidence >= self.acquire_conf]
            if not strong:
                return None
            chosen = max(strong, key=lambda d: d.confidence*math.sqrt(d.area)/(1+abs(d.cx-.5)))
            self.serial += 1
            self.target = chosen
            self.last_seen = timestamp
            self.hits = self.strong_hits = 1
        else:
            elapsed = max(.001, timestamp-self.last_seen)
            previous = self.target
            px = clamp(previous.cx+self.vx*elapsed, 0, 1)
            py = clamp(previous.cy+self.vy*elapsed, 0, 1)
            # Cap the search radius even after an occlusion to avoid jumping to unrelated debris.
            gate = min(.16, max(.035, 1.4*math.sqrt(previous.area)+.12*elapsed))
            options = []
            for d in valid:
                distance = math.hypot(d.cx-px, d.cy-py)
                area_ratio = d.area/previous.area
                if distance <= gate and .25 <= area_ratio <= 4:
                    score = distance/gate + .22*abs(math.log(area_ratio)) - .15*d.confidence
                    options.append((score, d))
            if not options:
                self.hits = 0
                self.strong_hits = 0
                return Observation(self.serial, px, py, previous.area, 0., False, False, timestamp)
            options.sort(key=lambda item: item[0])
            chosen = options[0][1]
            # If two plausible objects are almost tied, retain memory but withhold control.
            if len(options) > 1 and options[1][0]-options[0][0] < .08:
                self.hits = self.strong_hits = 0
                return Observation(self.serial, px, py, previous.area, 0., False, False, timestamp)
            self.vx = clamp(.65*self.vx+.35*(chosen.cx-previous.cx)/elapsed, -.7, .7)
            self.vy = clamp(.65*self.vy+.35*(chosen.cy-previous.cy)/elapsed, -.7, .7)
            # Relock after an unobserved frame; weak detections can maintain identity but cannot alone authorize thrust.
            self.target = chosen
            self.last_seen = timestamp
            self.hits += 1
            self.strong_hits = self.strong_hits+1 if chosen.confidence >= self.acquire_conf else 0
        return Observation(self.serial, chosen.cx, chosen.cy, chosen.area, chosen.confidence,
                           True, self.hits >= self.stable_hits and self.strong_hits >= 2, timestamp)


@dataclass(frozen=True)
class SensorPacket:
    timestamp: float
    clearance: bool = False
    target_range_m: float | None = None
    range_associated: bool = False
    intake_beam: bool | None = None
    emergency_stop: bool = False
    operator_enable: bool = False
    geofence_clear: bool = False


@dataclass(frozen=True)
class Motion:
    state: str
    left: float = 0.
    right: float = 0.
    intake: bool = False
    target_id: int | None = None


class CollectionController:
    """Fail-closed controller with fresh sensors, target association and intake handshake."""
    def __init__(self, intake_distance=.30, sensor_timeout=.25, frame_timeout=.25,
                 intake_timeout=2., max_throttle=.23, intake_entry_margin=.025):
        self.intake_distance = intake_distance
        self.sensor_timeout = sensor_timeout
        self.frame_timeout = frame_timeout
        self.intake_timeout = intake_timeout
        self.max_throttle = max_throttle
        self.intake_entry_margin = intake_entry_margin
        self.last_time = None
        self.latched = False
        self.complete = False
        self.intake_start = None
        self.intake_target = None
        self.beam_seen_clear = False
        self.near_since = None
        self.last_target_id = None
        self.confirm_count = 0

    def _abort_intake(self):
        self.intake_start = None
        self.intake_target = None
        self.beam_seen_clear = False
        self.near_since = None
        self.confirm_count = 0

    def stop(self, state, target=None):
        self._abort_intake()
        return Motion(state, target_id=target)

    def reset(self, sensors: SensorPacket, now):
        # Explicit reset while disarmed, with a fresh packet and released physical stop.
        if (sensors.operator_enable or sensors.emergency_stop or not math.isfinite(now) or
                not 0 <= now-sensors.timestamp <= self.sensor_timeout):
            return False
        self.latched = self.complete = False
        self.last_time = None
        self.last_target_id = None
        self._abort_intake()
        return True

    def update(self, target: Observation | None, sensors: SensorPacket, now: float):
        target_id = None if target is None else target.track_id
        if sensors.emergency_stop:
            self.latched = True
        if self.latched:
            return self.stop('E_STOP_LATCHED', target_id)
        if not math.isfinite(now) or (self.last_time is not None and now <= self.last_time):
            return self.stop('CLOCK_FAULT', target_id)
        self.last_time = now
        if self.complete:
            return self.stop('COLLECTED', target_id)
        if not 0 <= now-sensors.timestamp <= self.sensor_timeout:
            return self.stop('SENSOR_STALE', target_id)
        if not sensors.operator_enable:
            return self.stop('DISARMED', target_id)
        if not sensors.geofence_clear or not sensors.clearance:
            return self.stop('PATH_BLOCKED', target_id)
        if (target is None or not target.observed or not target.confirmed or
                not 0 <= now-target.timestamp <= self.frame_timeout or target.confidence < .25):
            return self.stop('WAIT_TARGET', target_id)
        if target_id != self.last_target_id:
            self._abort_intake()
            self.last_target_id = target_id
        distance = sensors.target_range_m
        if not sensors.range_associated or distance is None or not math.isfinite(distance) or distance <= 0:
            return self.stop('RANGE_UNVERIFIED', target_id)
        if sensors.intake_beam is True and self.intake_start is None:
            return self.stop('INTAKE_ALREADY_BLOCKED', target_id)
        if self.intake_start is not None and distance > self.intake_distance:
            return self.stop('INTAKE_RANGE_LOST', target_id)
        error = 2*(target.cx-.5)
        if distance <= self.intake_distance and abs(error) > .11:
            return self.stop('NEAR_UNALIGNED', target_id)
        # Enter the intake state just inside its acceptance envelope, leaving
        # room for modest outward drift during the stationary confirmation hold.
        intake_ready = distance <= self.intake_distance - self.intake_entry_margin
        intake_holding = (self.near_since is not None or self.intake_start is not None) and distance <= self.intake_distance
        if intake_ready or intake_holding:
            if sensors.intake_beam is None:
                return self.stop('INTAKE_SENSOR_UNVERIFIED', target_id)
            if self.intake_start is None:
                if sensors.intake_beam:
                    return self.stop('INTAKE_ALREADY_BLOCKED', target_id)
                if self.near_since is None:
                    self.near_since = now
                if now-self.near_since < .25:
                    return Motion('INTAKE_ALIGN_HOLD', target_id=target_id)
                self.intake_start = now
                self.intake_target = target_id
                self.beam_seen_clear = True
            if now-self.intake_start > self.intake_timeout:
                self.latched = True
                return self.stop('INTAKE_TIMEOUT_LATCHED', target_id)
            if self.intake_target != target_id:
                return self.stop('TARGET_CHANGED', target_id)
            self.confirm_count = self.confirm_count+1 if self.beam_seen_clear and sensors.intake_beam else 0
            if self.confirm_count >= 2:
                self.complete = True
                return self.stop('COLLECTED', target_id)
            return Motion('INTAKE_ACTIVE', intake=True, target_id=target_id)
        self._abort_intake()
        turn = clamp(.28*error, -.15, .15)
        # Rotation first, forward speed tapered by remaining calibrated range.
        # Keep a small bounded approach command above the intake threshold so
        # the rover can reach it against drag or a slowly drifting bottle.
        # Calibrate this fraction and stopping distance on the real hull.
        speed = self.max_throttle * clamp((distance-self.intake_distance)/.85, .20, 1)
        speed *= clamp(1-abs(error)/.30, 0, 1)
        left = clamp(speed+turn, -self.max_throttle, self.max_throttle)
        right = clamp(speed-turn, -self.max_throttle, self.max_throttle)
        return Motion('ALIGN' if abs(error)>.30 else 'APPROACH', left, right, target_id=target_id)


def simulate():
    checks = []
    def check(name, condition):
        assert condition, name
        checks.append({'name':name,'passed':True})
    track = TargetLock()
    detect = lambda x=.5, conf=.8: Detection(x,.7,.045,.025,conf)
    a = track.update([detect(.62)], .1)
    b = track.update([detect(.625)], .2)
    c = track.update([detect(.63)], .3)
    check('three-hit acquisition', not a.confirmed and not b.confirmed and c.confirmed)
    missing = track.update([], .4)
    weak = track.update([detect(.64,.18)], .5)
    recovered = track.update([detect(.645)], .6)
    confirmed = track.update([detect(.65)], .7)
    check('occlusion retains identity but removes control confidence', not missing.observed and weak.track_id==c.track_id and not weak.confirmed and not recovered.confirmed)
    check('reacquisition retains target identity', confirmed.confirmed and confirmed.track_id==c.track_id)
    check('distant distractor cannot steal lock', not track.update([detect(.15)], .8).observed)
    ctl = CollectionController()
    def obs(t,x=.5): return Observation(1,x,.7,.01,.8,True,True,t)
    def sensor(t, **kw):
        params=dict(timestamp=t,clearance=True,target_range_m=1.2,range_associated=True,intake_beam=False,operator_enable=True,geofence_clear=True)
        params.update(kw); return SensorPacket(**params)
    def update(t,x=.5,**kw): return ctl.update(obs(t,x),sensor(t,**kw),t)
    check('rightward alignment', (m:=update(1.,.85)).state=='ALIGN' and m.left>m.right)
    check('centered approach', (m:=update(1.1)).state=='APPROACH' and m.left>0 and m.right>0)
    check('lost observation stops propulsion', ctl.update(None,sensor(1.2),1.2)==Motion('WAIT_TARGET'))
    check('clearance interlock', (m:=update(1.3,clearance=False)).state=='PATH_BLOCKED' and m.left==m.right==0)
    check('geofence interlock', update(1.4,geofence_clear=False).state=='PATH_BLOCKED')
    check('stale sensor interlock', ctl.update(obs(1.5),sensor(1.),1.5).state=='SENSOR_STALE')
    check('unassociated range interlock', update(1.6,range_associated=False).state=='RANGE_UNVERIFIED')
    check('already-blocked intake is not a collection', update(1.7,target_range_m=.25,intake_beam=True).state=='INTAKE_ALREADY_BLOCKED')
    check('intake alignment hold', update(1.8,target_range_m=.25).state=='INTAKE_ALIGN_HOLD')
    check('intake activation with stopped thrusters', (m:=update(2.1,target_range_m=.25)).intake and m.left==m.right==0)
    check('single beam transition is insufficient', update(2.2,target_range_m=.25,intake_beam=True).state=='INTAKE_ACTIVE')
    check('two consecutive confirmed beam samples complete collection', update(2.3,target_range_m=.25,intake_beam=True).state=='COLLECTED')
    check('completion remains latched', update(2.4).state=='COLLECTED')
    check('emergency overrides completion', update(2.5,emergency_stop=True).state=='E_STOP_LATCHED')
    check('emergency persists after release', update(2.6).state=='E_STOP_LATCHED')
    check('cannot reset while armed', not ctl.reset(sensor(2.7),2.7))
    check('disarmed explicit reset', ctl.reset(sensor(2.8,operator_enable=False),2.8))
    check('future sensor packet rejected', ctl.update(obs(2.9),sensor(3.0),2.9).state=='SENSOR_STALE')
    check('near approach restarts after reset', update(3.,target_range_m=.25).state=='INTAKE_ALIGN_HOLD')
    check('intake starts', update(3.3,target_range_m=.25).intake)
    check('stuck intake latches timeout', update(5.4,target_range_m=.25).state=='INTAKE_TIMEOUT_LATCHED')
    check('no movement after intake timeout', update(5.5).state=='E_STOP_LATCHED')
    return checks


def replay(model_path, videos, output, imgsz=960, device='0'):
    """Compare track continuity on unlabelled footage; deliberately disarm all motion."""
    import cv2
    from ultralytics import YOLO
    output.mkdir(parents=True, exist_ok=True)
    model=YOLO(str(model_path))
    summaries=[]
    for video in sorted(videos.glob('*.avi')):
        cap=cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open {video}')
        fps=cap.get(cv2.CAP_PROP_FPS) or 10.
        lock=TargetLock(max_gap=max(.4,2/fps))
        ctl=CollectionController()
        records=[]
        last_id=None
        max_run=run=0
        try:
            while True:
                ok,frame=cap.read()
                if not ok: break
                result=model.predict(frame,imgsz=imgsz,conf=.10,iou=.5,device=device,verbose=False)[0]
                detections=[Detection(*box,conf) for box,conf in zip(result.boxes.xywhn.cpu().tolist(),result.boxes.conf.cpu().tolist())]
                t=(len(records)+1)/fps
                target=lock.update(detections,t)
                cmd=ctl.update(target,SensorPacket(t),t)
                observed=bool(target and target.observed)
                confirmed=bool(target and target.confirmed)
                if observed and last_id==target.track_id: run+=1
                elif observed: run=1
                else: run=0
                if observed: last_id=target.track_id
                max_run=max(max_run,run)
                records.append(dict(frame=len(records),timestamp=t,detections=len(detections),
                    track_id=target.track_id if target else None, observed=observed,confirmed=confirmed,
                    confidence=target.confidence if target else 0.,state=cmd.state,left=cmd.left,right=cmd.right,intake=cmd.intake))
        finally:
            cap.release()
        if records:
            with (output/(video.stem+'.csv')).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
        summaries.append(dict(video=video.name,frames=len(records),detection_frames=sum(r['detections']>0 for r in records),
            observed_target_frames=sum(r['observed'] for r in records),confirmed_target_frames=sum(r['confirmed'] for r in records),
            longest_observed_run=max_run,unique_target_ids=len({r['track_id'] for r in records if r['observed']}),
            motion_commands=sum(bool(r['left'] or r['right'] or r['intake']) for r in records)))
    (output/'replay_summary.json').write_text(json.dumps(summaries,indent=2))
    return summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--videos',type=Path)
    parser.add_argument('--imgsz',type=int,default=960)
    parser.add_argument('--device',default='0')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    checks=simulate()
    (args.output/'simulation_checks.json').write_text(json.dumps(checks,indent=2))
    print('PASS',len(checks),'simulation checks',flush=True)
    if args.model and args.videos:
        print('REPLAY',json.dumps(replay(args.model,args.videos,args.output,args.imgsz,args.device)),flush=True)
