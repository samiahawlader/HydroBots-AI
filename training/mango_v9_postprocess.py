"""Replay available FloW recordings and validate the selected V9 NCNN export."""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from mango_flow70_runner import replay_one
from mango_potato_v8 import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('HydroBots'))
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / 'experiments/potato_v9'
    models = {'v4': root / 'models/detection/selected_bottle_mango_v4.pt',
              'v8': root / 'experiments/potato_v8/potato_candidate.pt',
              'v9': output / 'selected_bottle_mango_v9.pt'}
    videos = sorted((root / 'videos/original').glob('*.avi'))
    if not videos:
        raise RuntimeError('No source recordings found')
    results = {}
    for name, weight in models.items():
        model = YOLO(str(weight))
        results[name] = {}
        for video in videos:
            destination = output / 'sample_video_replay' / name / video.stem
            destination.mkdir(parents=True, exist_ok=True)
            result = replay_one(model, video, destination, args.device)
            results[name][video.name] = result
            (destination / 'summary.json').write_text(json.dumps(result, indent=2))
    (output / 'sample_video_comparison.json').write_text(json.dumps(results, indent=2))
    exported = Path(YOLO(str(models['v9'])).export(format='ncnn', imgsz=960, half=False, device='cpu'))
    metrics = evaluate(exported, root / 'dataset/bottle_v4/test.txt', 'cpu')
    (output / 'ncnn_test.json').write_text(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
