"""Train comparable YOLO11s/m candidates on the established inland-water split."""
import argparse
import csv
import xml.etree.ElementTree as ET
from PIL import Image
import hashlib
import json
from pathlib import Path
import shutil
import time

import torch
import yaml
from ultralytics import YOLO

from mango_potato_v8_recovery import evaluate, prepare


def rebase(prior, source):
    destination = source.with_suffix('.rebased.txt')
    files = [prior / line.split('HydroBots/dataset/', 1)[1] for line in source.read_text().splitlines() if line.strip()]
    if not files or not all(path.is_file() for path in files):
        raise RuntimeError(f'Incomplete restored partition {source}')
    destination.write_text('\n'.join(map(str, files)) + '\n')
    return destination


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


# IDs refer to the sorted 460-image, manually reviewed source inventory.
REGIONAL_REVISION = '76b84abc4c8180f7ee0a67abfee917185d925776'
REGIONAL_TRAIN = {271, 272, 273, 276, 434, 435, 436, 437, 438, 439, 440,
                  441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451,
                  452, 454, 455, 456, 457, 458, 459}
REGIONAL_TEST = {415, 416, 419, 420, 422, 431, 432}


def image_hash(path):
    with Image.open(path) as image:
        pixels = list(image.convert('L').resize((9, 8), Image.Resampling.LANCZOS).getdata())
    return sum(int(pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
               for y in range(8) for x in range(8))


def regional_prepare(scratch, output, prior_lists):
    source = scratch / 'regional_bottles'
    data = scratch / 'regional_yolo'
    inventory = sorted(p for p in source.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')
                       and p.with_suffix('.xml').exists())
    if len(inventory) != 460:
        raise RuntimeError(f'Unexpected regional inventory: {len(inventory)}')
    prior_hashes = set()
    for listing in prior_lists:
        for line in listing.read_text().splitlines():
            if line.strip():
                prior_hashes.add(image_hash(Path(line)))
    accepted = {'train': [], 'test': []}
    rows = []
    # Reserve held-out capture sessions before selecting train images.
    for split, ids in [('test', REGIONAL_TEST), ('train', REGIONAL_TRAIN)]:
        for number in sorted(ids):
            path = inventory[number - 1]
            row = {'id': number, 'image': str(path.relative_to(source)), 'split': split,
                   'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'status': '', 'bottles': 0}
            rows.append(row)
            fingerprint = image_hash(path)
            if any((fingerprint ^ old).bit_count() <= 3 for old in prior_hashes):
                row['status'] = 'near_duplicate'
                continue
            annotation = ET.parse(path.with_suffix('.xml')).getroot()
            with Image.open(path) as raw:
                width, height = raw.size
                annotated = (int(annotation.findtext('size/width')), int(annotation.findtext('size/height')))
                if annotated != raw.size:
                    row['status'] = 'dimension_mismatch'
                    continue
                labels = []
                for obj in annotation.findall('object'):
                    if obj.findtext('name', '').strip().lower() != 'plastic bottle':
                        continue
                    box = obj.find('bndbox')
                    x1, y1, x2, y2 = (float(box.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
                    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                        raise ValueError(f'Invalid bounding box: {path}')
                    labels.append(f'0 {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}')
                if not labels:
                    row['status'] = 'no_bottle_labels'
                    continue
                image_dir, label_dir = data / 'images' / split, data / 'labels' / split
                image_dir.mkdir(parents=True, exist_ok=True)
                label_dir.mkdir(parents=True, exist_ok=True)
                image_path = image_dir / f'{number:03d}.jpg'
                image = raw.convert('RGB')
                image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                image.save(image_path, quality=94)
                (label_dir / f'{number:03d}.txt').write_text('\n'.join(labels) + '\n')
                row['status'], row['bottles'] = 'accepted', len(labels)
                accepted[split].append(str(image_path))
                prior_hashes.add(fingerprint)
    with (output / 'regional_manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for split, images in accepted.items():
        if not images:
            raise RuntimeError(f'Empty screened regional {split} split')
        (data / f'{split}.txt').write_text('\n'.join(images) + '\n')
    save_json(output / 'regional_selection.json', {'revision': REGIONAL_REVISION, 'reviewed_images': 460,
              'screened_candidates': len(rows), 'accepted': {k: len(v) for k, v in accepted.items()},
              'train_sessions': ['018', '034'], 'test_sessions': ['031', '033'],
              'rule': 'Riverbank or low-oblique view, ordinary inland water, bottle labels; exclude overhead, rotated, coastal, extreme waste, rocky shallow stream views; dHash distance <=3 filtered against established heldout and accepted regional images.'})
    return data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path('HydroBots'))
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    root = args.root.resolve()
    output = root / 'experiments/capacity_v10'
    output.mkdir(parents=True, exist_ok=True)
    prior = scratch / 'prior/HydroBots/dataset'
    while not (scratch / 'verified.json').exists() or not (scratch / 'prior/restored.json').exists() or len(json.loads((scratch / 'prior/restored.json').read_text())) != 8:
        time.sleep(20)
    potato = prepare(scratch)
    natural = prior / 'bottle_v3'
    external = prior / 'bottle_v4'
    training = [rebase(prior, natural / 'natural_train.txt'), rebase(prior, external / 'train.txt'), potato / 'train.txt']
    validation = {'natural': rebase(prior, natural / 'natural_val.txt'), 'external': rebase(prior, external / 'val.txt'), 'potato': potato / 'val.txt'}
    tests = {'natural': rebase(prior, natural / 'natural_test.txt'), 'external': rebase(prior, external / 'test.txt'), 'potato': potato / 'test.txt'}
    regional = regional_prepare(scratch, output, [*validation.values(), *tests.values()])
    training.append(regional / 'train.txt')
    tests['regional'] = regional / 'test.txt'
    combined = scratch / 'combined_train.txt'
    combined.write_text(''.join(path.read_text() for path in training))
    combined_val = scratch / 'combined_val.txt'
    combined_val.write_text(''.join(path.read_text() for path in validation.values()))
    config = scratch / 'capacity.yaml'
    config.write_text(yaml.safe_dump({'path': str(scratch), 'train': str(combined), 'val': str(combined_val), 'names': {0: 'bottle'}}))
    save_json(output / 'dataset_counts.json', {'train': [len(path.read_text().splitlines()) for path in training], 'validation': {k: len(p.read_text().splitlines()) for k,p in validation.items()}, 'test': {k: len(p.read_text().splitlines()) for k,p in tests.items()}})
    models = {'v9': root / 'experiments/potato_v9/selected_bottle_mango_v9.pt'}
    scores = {}
    for name, batch in (('yolo11s', 4), ('yolo11m', 2)):
        run = scratch / 'runs' / name
        candidate = output / f'{name}_candidate.pt'
        if not candidate.exists():
            model = YOLO(f'{name}.pt')
            def persist(trainer):
                if Path(trainer.csv).exists():
                    shutil.copy2(trainer.csv, output / f'{name}_training.csv')
                if Path(trainer.best).exists():
                    # Inference snapshot without optimizer, suitable for GitHub and runtime recovery.
                    state = torch.load(trainer.best, map_location='cpu', weights_only=False)
                    state['optimizer'] = None
                    state['scaler'] = None
                    temporary = output / f'{name}_snapshot.tmp'
                    torch.save(state, temporary)
                    temporary.replace(output / f'{name}_snapshot.pt')
            last = run / 'weights/last.pt'
            if last.is_file():
                model = YOLO(str(last))
                model.add_callback('on_model_save', persist)
                model.train(resume=True, device=args.device, workers=1)
            else:
                model.add_callback('on_model_save', persist)
                model.train(data=str(config), epochs=args.epochs, imgsz=768, batch=batch, workers=1,
                            device=args.device, optimizer='AdamW', lr0=.0005, lrf=.1, warmup_epochs=1,
                            seed=101, mosaic=.2, close_mosaic=3, degrees=3, hsv_h=.015, hsv_s=.25,
                            hsv_v=.3, fliplr=.5, flipud=0, cache=False, project=str(run.parent),
                            name=run.name, exist_ok=True, save=True, plots=False)
            shutil.copy2(run / 'weights/best.pt', candidate)
        models[name] = candidate
        scores[name] = {domain: evaluate(candidate, listing, args.device) for domain, listing in validation.items()}
        save_json(output / 'validation.json', scores)
    scores['v9'] = {domain: evaluate(models['v9'], listing, args.device) for domain, listing in validation.items()}
    eligible = [name for name in models if all(scores[name][d]['map50_95'] >= scores['v9'][d]['map50_95'] - .01 for d in validation)]
    selected = max(eligible, key=lambda name: sum(scores[name][d]['map50_95'] for d in validation) / len(validation))
    report = {'selected': selected, 'eligible': eligible, 'validation': scores,
              'selection_rule': 'Highest equally weighted validation mAP50-95, with each domain within one percentage point of V9.',
              'sha256': hashlib.sha256(models[selected].read_bytes()).hexdigest()}
    save_json(output / 'selection.json', report)
    held = {}
    for name, model in models.items():
        held[name] = {domain: evaluate(model, listing, args.device) for domain, listing in tests.items()}
        save_json(output / 'held_out_tests.json', held)
    print('CAPACITY_COMPLETE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

