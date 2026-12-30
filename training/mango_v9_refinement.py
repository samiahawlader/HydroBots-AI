"""Refine V8 and select a detector using three recording-independent validation domains."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import torch
import yaml
from ultralytics import YOLO

from mango_potato_v8 import evaluate, prepare


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def interpolate(baseline, specialist, fraction, destination):
    original = YOLO(str(baseline)).model.float().state_dict()
    candidate = YOLO(str(specialist))
    current = candidate.model.float().state_dict()
    assert original.keys() == current.keys()
    merged = {}
    for key, value in current.items():
        assert value.shape == original[key].shape
        merged[key] = torch.lerp(original[key], value, fraction) if value.is_floating_point() else value
    candidate.model.load_state_dict(merged)
    candidate.save(str(destination))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path('HydroBots'))
    parser.add_argument('--device', default='0')
    parser.add_argument('--epochs', type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    scratch = args.scratch.resolve()
    output = root / 'experiments/potato_v9'
    output.mkdir(parents=True, exist_ok=True)
    work = scratch / 'refinement'
    work.mkdir(parents=True, exist_ok=True)
    baseline = root / 'models/detection/selected_bottle_mango_v4.pt'
    specialist = root / 'experiments/potato_v8/potato_candidate.pt'
    prior = root / 'dataset'
    validation = {'natural': prior / 'bottle_v3/natural_val.txt', 'external': prior / 'bottle_v4/val.txt'}
    models = {'v4': baseline, 'v8': specialist}
    for fraction in (.5, .7, .85, .95):
        name = f'blend_{int(fraction * 100)}'
        destination = work / f'{name}.pt'
        if not destination.exists():
            interpolate(baseline, specialist, fraction, destination)
        models[name] = destination
    report_path = output / 'validation.json'
    results = json.loads(report_path.read_text()) if report_path.exists() else {}

    def measure(name, domains):
        scores = results.setdefault(name, {})
        for domain, listing in domains.items():
            if domain not in scores:
                scores[domain] = evaluate(models[name], listing, args.device)
                save_json(report_path, results)

    for name in models:
        measure(name, validation)
    print('PRIOR_VALIDATION_COMPLETE', flush=True)
    while not (scratch / 'verified.json').exists():
        time.sleep(30)
    data = prepare(scratch)
    validation['potato'] = data / 'val.txt'
    for name in models:
        measure(name, validation)
    mixed = data / 'v9_train.txt'
    old = (prior / 'bottle_v4/mixed_train.txt').read_text().splitlines()
    new = (data / 'train.txt').read_text().splitlines()
    assert old and new
    mixed.write_text('\n'.join(new + old * 3) + '\n')
    config = data / 'v9.yaml'
    config.write_text(yaml.safe_dump({'path': str(data), 'train': str(mixed), 'val': str(data / 'val.txt'), 'names': {0: 'bottle'}}))
    checkpoint = output / 'replay_last.pt'
    candidate = output / 'replay_candidate.pt'
    if not candidate.exists():
        def persist(trainer):
            for source, target in ((trainer.last, checkpoint), (trainer.best, output / 'replay_best.pt'), (trainer.csv, output / 'training_results.csv')):
                if Path(source).exists():
                    temporary = target.with_suffix('.tmp')
                    shutil.copy2(source, temporary)
                    temporary.replace(target)
        model = YOLO(str(specialist))
        model.add_callback('on_model_save', persist)
        model.train(data=str(config), epochs=args.epochs, imgsz=768, batch=8, workers=1, device=args.device,
                    optimizer='AdamW', lr0=.00005, lrf=.1, warmup_epochs=.5, seed=91, mosaic=.1,
                    close_mosaic=2, degrees=3, hsv_h=.015, hsv_s=.25, hsv_v=.3, fliplr=.5, flipud=0,
                    cache=False, project=str(work), name='replay', exist_ok=True, save=True, plots=False)
        shutil.copy2(work / 'replay/weights/best.pt', candidate)
    models['replay'] = candidate
    measure('replay', validation)
    eligible = [name for name, scores in results.items() if all(scores[d]['map50_95'] >= results['v4'][d]['map50_95'] - .01 for d in ('natural', 'external'))]
    selected = max(eligible, key=lambda name: sum(results[name][d]['map50_95'] for d in validation) / len(validation))
    chosen = output / 'selected_bottle_mango_v9.pt'
    shutil.copy2(models[selected], chosen)
    selection = {'selected': selected, 'eligible': eligible, 'validation': results, 'sha256': hashlib.sha256(chosen.read_bytes()).hexdigest(), 'selection_rule': 'Maximum equally weighted validation mAP50-95 with both prior domains within 0.01 of V4.'}
    save_json(output / 'selection.json', selection)
    tests = {'natural': prior / 'bottle_v3/natural_test.txt', 'external': prior / 'bottle_v4/test.txt', 'potato': data / 'test.txt'}
    held_out = {}
    for name in dict.fromkeys(('v4', 'v8', selected)):
        held_out[name] = {domain: evaluate(models[name], listing, args.device) for domain, listing in tests.items()}
        save_json(output / 'held_out_tests.json', held_out)
    print('FINAL_V9', json.dumps(selection), flush=True)


if __name__ == '__main__':
    main()
