"""Bounded two-detector search assistance for HydroBots perception.

The V9 detector runs on every frame; YOLO11s only assists when the
primary is weak and the tracker has not confirmed an observed bottle.
"""
from dataclasses import dataclass


@dataclass
class SearchGate:
    gap_frames: int = 15
    burst_frames: int = 3
    weak_threshold: float = .30
    weak_streak: int = 0
    remaining: int = 0
    last_start: int = -1000000
    frame_index: int = -1

    def __post_init__(self):
        if not 1 <= self.burst_frames <= self.gap_frames:
            raise ValueError('The burst must fit within its frame budget')

    def observe_secondary(self, secondary):
        if not any(box[4] >= self.weak_threshold for box in secondary):
            self.remaining = 0

    def request(self, primary, previous):
        self.frame_index += 1
        if any(box[4] >= self.weak_threshold for box in primary):
            self.weak_streak = self.remaining = 0
            return False
        self.weak_streak += 1
        if self.remaining:
            self.remaining -= 1
            return True
        confirmed = bool(previous and previous.confirmed and previous.observed)
        if confirmed or self.weak_streak < 2 or self.frame_index-self.last_start < self.gap_frames:
            return False
        self.last_start = self.frame_index
        self.remaining = self.burst_frames - 1
        return True


def predict_boxes(model, frame, size, device):
    result = model.predict(frame, imgsz=size, conf=.10, iou=.5, device=device, verbose=False)[0]
    return [tuple(map(float, (*box, confidence))) for box, confidence in
            zip(result.boxes.xywhn.cpu().tolist(), result.boxes.conf.cpu().tolist())]


def overlap(first, second):
    def bounds(box):
        x,y,w,h = box[:4]
        return max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)
    a,b,c,d = bounds(first)
    e,f,g,h = bounds(second)
    intersection = max(0,min(c,g)-max(a,e))*max(0,min(d,h)-max(b,f))
    union = (c-a)*(d-b)+(g-e)*(h-f)-intersection
    return intersection/union if union>0 else 0.


def merge_boxes(primary, secondary):
    kept = []
    for box in sorted([*primary, *secondary], key=lambda box:box[4], reverse=True):
        if not any(overlap(box, candidate) > .5 for candidate in kept):
            kept.append(box)
    return kept


class HybridDetector:
    def __init__(self, primary_path, secondary_path, device='cpu', imgsz=960, gap_frames=15, secondary_imgsz=None, burst_frames=3, abort_empty_burst=False):
        from ultralytics import YOLO
        self.primary=YOLO(str(primary_path), task='detect')
        self.secondary=YOLO(str(secondary_path), task='detect')
        self.device=device
        self.imgsz=imgsz
        self.secondary_imgsz=imgsz if secondary_imgsz is None else secondary_imgsz
        self.gate=SearchGate(gap_frames=gap_frames, burst_frames=burst_frames)
        self.abort_empty_burst=abort_empty_burst

    def predict(self, frame, previous):
        primary=predict_boxes(self.primary,frame,self.imgsz,self.device)
        requested=self.gate.request(primary,previous)
        if requested:
            secondary=predict_boxes(self.secondary,frame,self.secondary_imgsz,self.device)
            if self.abort_empty_burst:
                self.gate.observe_secondary(secondary)
            return merge_boxes(primary,secondary), True
        return primary, False
