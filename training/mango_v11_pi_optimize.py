"""Resolution/burst ablation on native FloW recordings and disarmed CPU proxy."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import zlib

from hydrobots_autonomy_v5 import Detection, TargetLock
from hydrobots_hybrid import SearchGate, merge_boxes, predict_boxes
from hydrobots_pi_camera_dryrun import run


POLICIES = {'v9': (None, 3), 'v11': (960, 3), 'secondary768': (768, 3),
            'secondary640': (640, 3), 'secondary768_short': (768, 1)}


FOLLOWUP_POLICIES = {'abort960': (960, 3), 'abort768': (768, 3), 'abort640': (640, 3), 'two640': (640, 2), 'two960': (960, 2)}


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def replay(root, out, videos, device):
    import cv2
    from ultralytics import YOLO
    primary = YOLO(str(root/'experiments/potato_v9/selected_bottle_mango_v9.pt'))
    secondary = YOLO(str(root/'experiments/capacity_v10/yolo11s_candidate.pt'))
    baseline = json.loads((root/'experiments/flow70_v9/aggregate.json').read_text())
    original = {row['video']: row for row in baseline['clips']}
    for video in sorted(videos.glob('*.avi')):
        mark = out/f'{video.stem}.json'
        if mark.exists():
            continue
        crc = 0
        with video.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                crc = zlib.crc32(block, crc)
        source = original[video.name]
        assert video.stat().st_size == source['source_bytes'] and f'{crc:08x}' == source['source_crc32']
        cap = cv2.VideoCapture(str(video))
        assert cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        trackers = {key: TargetLock(max_gap=max(.4, 2/fps)) for key in POLICIES}
        gates = {key: SearchGate(gap_frames=15, burst_frames=burst) for key, (size, burst) in POLICIES.items() if size}
        previous = dict.fromkeys(POLICIES)
        records = {key: [] for key in POLICIES}
        frame = 0
        started = time.monotonic()
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                first = predict_boxes(primary, image, 960, device)
                requested = {key: gate.request(first, previous[key]) for key, gate in gates.items()}
                sizes = {POLICIES[key][0] for key, needed in requested.items() if needed}
                second = {size: predict_boxes(secondary, image, size, device) for size in sorted(sizes)}
                for key, tracker in trackers.items():
                    called = requested.get(key, False)
                    boxes = merge_boxes(first, second[POLICIES[key][0]]) if called else first
                    if called and key.startswith('abort'):
                        gates[key].observe_secondary(second[POLICIES[key][0]])
                    target = tracker.update([Detection(*box) for box in boxes], (frame+1)/fps)
                    previous[key] = target
                    records[key].append(dict(frame=frame, detection_count=len(boxes), secondary_called=int(called),
                                             observed=int(bool(target and target.observed)), confirmed=int(bool(target and target.confirmed)),
                                             track_id=target.track_id if target else '', motion_commands=0))
                frame += 1
        finally:
            cap.release()
        assert frame == source['frames'] > 0
        result = dict(video=video.name, frames=frame, source_crc32=source['source_crc32'], source_bytes=source['source_bytes'],
                      elapsed_seconds=round(time.monotonic()-started, 2), policies={})
        for key, rows in records.items():
            result['policies'][key] = dict(detection_frames=sum(row['detection_count']>0 for row in rows),
                                            observed_frames=sum(row['observed'] for row in rows), confirmed_frames=sum(row['confirmed'] for row in rows),
                                            secondary_calls=sum(row['secondary_called'] for row in rows), motion_commands=0)
            with (out/f'{video.stem}_{key}.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
        write_json(mark, result)
        print('CLIP', video.name, frame, {key: value['confirmed_frames'] for key, value in result['policies'].items()}, flush=True)
    clips = [json.loads(path.read_text()) for path in sorted(out.glob('Sequence_*.json'))]
    totals = {'videos':len(clips), 'frames':sum(row['frames'] for row in clips), 'policies':{}}
    for key in POLICIES:
        totals['policies'][key] = {field:sum(row['policies'][key][field] for row in clips) for field in
                                   ('detection_frames','observed_frames','confirmed_frames','secondary_calls','motion_commands')}
        totals['policies'][key]['confirmed_videos'] = sum(row['policies'][key]['confirmed_frames']>0 for row in clips)
    write_json(out/'comparison.json', dict(policies=POLICIES, totals=totals, clips=clips))
    print('REPLAY_COMPLETE', json.dumps(totals), flush=True)


def benchmark(root, out, backend):
    import torch
    primary = root/'experiments/potato_v9/selected_bottle_mango_v9.pt'
    secondary = root/'experiments/capacity_v10/yolo11s_candidate.pt'
    if backend == 'ncnn':
        primary = primary.with_name('selected_bottle_mango_v9_ncnn_model')
        secondary = root/'experiments/flow70_v10s/deployment/yolo11s_ncnn_model'
    source = root/'videos/original/Sequence_85.avi'
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    summary = dict(machine=platform.machine(), source_sha256=digest, cpu_affinity=len(os.sched_getaffinity(0)), backend=backend, models={})
    for key, (size, burst) in POLICIES.items():
        torch.set_num_threads(2)
        dest = out/key
        result = run(primary, dest, source=source, imgsz=960, limit=129, device='cpu',
                     secondary_model_path=secondary if size else None, secondary_imgsz=size, burst_frames=burst, abort_empty_burst=key.startswith('abort'))
        with (dest/'camera_dryrun_frames.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 129 and result['motion_frames'] == 0 and all(float(row['left']) == float(row['right']) == 0 for row in rows)
        result['secondary_inference_frames'] = result.get('secondary_inference_frames', 0)
        result['torch_threads'] = torch.get_num_threads()
        summary['models'][key] = result
        write_json(out/'comparison.json', summary)
        print('BENCH', backend, key, result['approximate_fps'], result['confirmed_frames'], result['secondary_inference_frames'], flush=True)
    print('BENCH_COMPLETE', backend, flush=True)


def main():
    global POLICIES
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('replay', 'pytorch', 'ncnn'))
    parser.add_argument('--videos', type=Path)
    parser.add_argument('--device', default='0')
    parser.add_argument('--followup', action='store_true')
    parser.add_argument('--policy', action='append', help='Limit benchmark to the specified policies')
    args = parser.parse_args()
    if args.followup:
        POLICIES = FOLLOWUP_POLICIES
    if args.policy:
        if args.mode == 'replay' or not set(args.policy) <= set(POLICIES):
            parser.error('--policy is only available for known benchmark policies')
        POLICIES = {name: POLICIES[name] for name in args.policy}
    root = Path('HydroBots').resolve()
    out = root/'experiments'/('v11_pi_optimize_followup' if args.followup else 'v11_pi_optimize')/args.mode
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == 'replay':
        replay(root, out, args.videos or root/'videos/original', args.device)
    else:
        benchmark(root, out, args.mode)


if __name__ == '__main__':
    main()
