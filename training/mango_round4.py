"""HydroBots external inland-water benchmark and resumable transfer learning."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import random
import re
import shutil
import xml.etree.ElementTree as ET

from PIL import Image, ImageOps
import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'HydroBots/dataset/bottle_v4'
OLD = ROOT / 'HydroBots/dataset/bottle_v3'
OUT = ROOT / 'HydroBots/experiments/mango_bottle_v4'
MODELS = ROOT / 'HydroBots/models/detection'
BASELINE = MODELS / 'selected_bottle_mango_v3.pt'
SOURCE = Path.home() / 'hydrobots_v4_source'
REVISION = '5a9b169edbed5a176363772847fe82346e9fb174'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(name, train, val, test):
    path = DATA / name
    path.write_text(yaml.safe_dump(dict(path=str(DATA), train=train, val=val,
                                        test=test, names={0: 'bottle'})))
    return path


def image_hash(image):
    small = ImageOps.grayscale(image).resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(small.getdata())
    return sum((pixels[i * 9 + j] > pixels[i * 9 + j + 1]) << (i * 8 + j)
               for i in range(8) for j in range(8))


def parse_annotation(path, width, height):
    root = ET.parse(path).getroot()
    w = int(root.findtext('size/width') or width)
    h = int(root.findtext('size/height') or height)
    lines, counts = [], Counter()
    for obj in root.findall('object'):
        name = obj.findtext('name', '').strip().lower()
        counts[name] += 1
        if name != 'bottle':
            continue
        b = obj.find('bndbox')
        x1 = max(0., float(b.findtext('xmin')) / w)
        x2 = min(1., float(b.findtext('xmax')) / w)
        y1 = max(0., float(b.findtext('ymin')) / h)
        y2 = min(1., float(b.findtext('ymax')) / h)
        if x2 > x1 and y2 > y1:
            lines.append(f'0 {(x1+x2)/2:.7f} {(y1+y2)/2:.7f} {x2-x1:.7f} {y2-y1:.7f}')
    return lines, counts


def prepare():
    if (DATA / 'prepared.json').exists():
        return
    source = SOURCE / f'FloatingWaste-I-{REVISION}'
    assert source.is_dir(), f'Missing extracted source {source}'
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    test_root = source / 'dataset_test'
    pairs = [(test_root / 'images', test_root / 'Annotations', 'test'),
             (source / 'Image', source / 'Annotations', 'development')]
    samples, class_counts, missing = [], Counter(), []
    for images, annotations, split in pairs:
        assert images.is_dir() and annotations.is_dir(), (images, annotations)
        index = {p.stem: p for p in images.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
        for xml in sorted(annotations.glob('*.xml')):
            if xml.stem not in index:
                missing.append(str(xml.relative_to(source)))
                continue
            image = index[xml.stem]
            with Image.open(image) as opened:
                rgb = opened.convert('RGB')
                labels, counts = parse_annotation(xml, *rgb.size)
                class_counts.update(counts)
                samples.append(dict(image=image, annotation=xml, source_split=split,
                                    sha256=sha(image), dhash=image_hash(rgb), labels=labels))
    # Allocate contiguous numerical filename blocks to validation. The published
    # test partition is retained. Remove exact and near-duplicate cross-split images.
    def group(sample):
        m = re.search(r'\d+', sample['image'].stem)
        return int(m.group()) // 30 if m else sample['image'].stem

    development = [s for s in samples if s['source_split'] == 'development']
    groups = sorted({group(s) for s in development}, key=str)
    random.Random(42).shuffle(groups)
    val_groups = set(groups[:max(1, round(len(groups)*.18))])
    for sample in samples:
        sample['split'] = ('test' if sample['source_split'] == 'test' else
                           'val' if group(sample) in val_groups else 'train')
    priority = {'test': 0, 'val': 1, 'train': 2}
    accepted, skipped = [], []
    for sample in sorted(samples, key=lambda s: priority[s['split']]):
        duplicate = next((other for other in accepted if other['sha256'] == sample['sha256'] or
                          (other['split'] != sample['split'] and
                           (other['dhash'] ^ sample['dhash']).bit_count() <= 3)), None)
        if duplicate is not None:
            skipped.append((str(sample['image'].relative_to(source)), str(duplicate['image'].relative_to(source))))
        else:
            accepted.append(sample)
    lists = {key: [] for key in priority}
    rows = []
    for sample in accepted:
        split = sample['split']
        folder = DATA / 'images' / split
        label_folder = DATA / 'labels' / split
        folder.mkdir(parents=True, exist_ok=True)
        label_folder.mkdir(parents=True, exist_ok=True)
        stem = f"fwi_{sample['source_split']}_{sample['image'].stem}"
        destination = folder / (stem + '.jpg')
        with Image.open(sample['image']) as image:
            image = image.convert('RGB')
            image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            image.save(destination, quality=80, optimize=True)
        (label_folder / (stem + '.txt')).write_text('\n'.join(sample['labels'])+'\n' if sample['labels'] else '')
        lists[split].append(str(destination))
        rows.append(dict(source=str(sample['image'].relative_to(source)), source_split=sample['source_split'],
                         split=split, image=str(destination.relative_to(DATA)),
                         group=str(group(sample)), bottles=len(sample['labels']),
                         original_sha256=sample['sha256'], prepared_sha256=sha(destination),
                         dhash=f"{sample['dhash']:016x}"))
    assert all(lists.values()) and all(any(s['split']==k and s['labels'] for s in accepted) for k in lists)
    with (DATA/'manifest.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for split, paths in lists.items():
        (DATA/f'{split}.txt').write_text('\n'.join(paths)+'\n')
    replay = (OLD/'natural_train.txt').read_text().splitlines()
    random.Random(42).shuffle(replay)
    replay = replay[:min(500, len(replay))]
    replay = [str((OLD / p).resolve()) if not Path(p).is_absolute() else p for p in replay]
    assert all(Path(p).is_file() for p in replay)
    (DATA/'mixed_train.txt').write_text('\n'.join(lists['train']+replay)+'\n')
    config('external.yaml', 'train.txt', 'val.txt', 'test.txt')
    config('mixed.yaml', 'mixed_train.txt', 'val.txt', 'test.txt')
    report = dict(source='https://github.com/wangruichen01/FloatingWaste-I', revision=REVISION,
                  citation='Li et al., J. Mar. Sci. Eng. 2023, 11, 2234. doi:10.3390/jmse11122234',
                  class_counts=dict(class_counts), splits={k:len(v) for k,v in lists.items()},
                  bottle_counts={k:sum(r['bottles'] for r in rows if r['split']==k) for k in lists},
                  replay=len(replay), missing_annotations=missing, duplicate_pairs=skipped,
                  grouping='30 consecutive numeric image IDs; recording-session metadata unavailable')
    (DATA/'prepared.json').write_text(json.dumps(report, indent=2))
    print('PREPARED', json.dumps({k:v for k,v in report.items() if k!='duplicate_pairs'}), flush=True)


def evaluate(model, config_file, split, name, size=768):
    from ultralytics import YOLO
    m = YOLO(str(model)).val(data=str(config_file), split=split, imgsz=size, batch=8,
                             device=0, workers=1, plots=True, project=str(OUT/'evaluation'),
                             name=name, exist_ok=True)
    return dict(precision=float(m.box.mp), recall=float(m.box.mr), map50=float(m.box.map50),
                map50_95=float(m.box.map), inference_ms=float(m.speed['inference']))


def train():
    import torch
    from ultralytics import YOLO
    run = OUT/'runs'/'inland_transfer'
    best, last = run/'weights/best.pt', run/'weights/last.pt'
    marker = run/'completed.json'
    if marker.exists():
        return best
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        resumable = state.get('optimizer') is not None and state.get('epoch', -1) >= 0
        del state
        if resumable:
            YOLO(str(last)).train(resume=True, data=str(DATA/'mixed.yaml'), device=0, batch=8, workers=1)
        elif best.exists():
            print('Completed stripped weights found; proceeding to evaluation.', flush=True)
        else:
            raise RuntimeError('Checkpoint exists but cannot be resumed.')
    else:
        YOLO(str(BASELINE)).train(data=str(DATA/'mixed.yaml'), epochs=25, imgsz=768, batch=8,
            workers=1, device=0, seed=42, project=str(run.parent), name=run.name, exist_ok=True,
            optimizer='AdamW', lr0=.0005, lrf=.1, warmup_epochs=1, save=True, save_period=-1,
            patience=10, cache=False, degrees=4, hsv_h=.02, hsv_s=.35, hsv_v=.45,
            fliplr=.5, flipud=0, mosaic=.35, close_mosaic=8, plots=True)
    marker.write_text(json.dumps({'sha256':sha(best),'weight':str(best)}, indent=2))
    return best


def main():
    prepare()
    candidate = train()
    comparison = {}
    models = {'v3_baseline': BASELINE, 'v4_transfer': candidate}
    for name, model in models.items():
        comparison[name] = {'external_val':evaluate(model, DATA/'external.yaml','val',name+'_external_val'),
                            'original_val':evaluate(model, OLD/'natural.yaml','val',name+'_original_val')}
    # Balance external validation and retention of the original domain equally.
    scores = {k:(v['external_val']['map50_95']+v['original_val']['map50_95'])/2 for k,v in comparison.items()}
    selected = max(scores, key=scores.get)
    report = dict(selected=selected, validation=comparison, selection_scores=scores)
    (OUT/'candidate_validation.json').write_text(json.dumps(report, indent=2))
    # Both test evaluations are predeclared, and do not enter selection.
    for name, model in models.items():
        comparison[name]['external_test'] = evaluate(model, DATA/'external.yaml','test',name+'_external_test')
        comparison[name]['original_test'] = evaluate(model, OLD/'natural.yaml','test',name+'_original_test')
    selected_file = MODELS/'selected_bottle_mango_v4.pt'
    shutil.copy2(models[selected], selected_file)
    report.update(sha256=sha(selected_file), weights=str(selected_file))
    (OUT/'final_evaluation.json').write_text(json.dumps(report, indent=2))
    print('FINAL', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
