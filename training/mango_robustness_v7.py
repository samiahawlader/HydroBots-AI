"""Reproducible inland-water photometric robustness experiment.

Train only on the existing mixed training split. Evaluate original and simulated
water-camera conditions on the two disjoint labelled validation splits.
"""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from mango_flow70_runner import average_precision, read_truth

CONDITIONS = ('clean', 'murky', 'glare', 'motion_blur', 'low_light')


def transform(image, condition, seed, training=False):
    rng = np.random.default_rng(seed)
    strength = float(rng.uniform(.65, 1.35)) if training else 1.0
    pixels = image.astype(np.float32)
    if condition == 'murky':
        alpha = min(.46, .30 * strength)
        pixels = pixels * (1 - alpha) + np.array([65, 105, 95]) * alpha
    elif condition == 'glare':
        h, w = image.shape[:2]
        y, x = np.ogrid[:h, :w]
        center_x = rng.uniform(.15, .85) * w
        center_y = rng.uniform(.25, .85) * h
        mask = np.exp(-((x-center_x)**2/(.24*w)**2 + (y-center_y)**2/(.12*h)**2))
        alpha = (mask * min(.70, .48*strength))[..., None]
        pixels = pixels * (1-alpha) + 255*alpha
    elif condition == 'motion_blur':
        size = max(3, round(7 * strength) | 1)
        kernel = np.zeros((size, size), np.float32)
        kernel[size//2] = 1 / size
        pixels = cv2.filter2D(pixels, -1, kernel)
    elif condition == 'low_light':
        pixels = pixels * max(.35, 1-.42*strength) + rng.normal(0, 3*strength, pixels.shape)
    elif condition != 'clean':
        raise ValueError(condition)
    return np.clip(pixels, 0, 255).astype(np.uint8)


def paths(list_file):
    return [Path(line.strip()) for line in list_file.read_text().splitlines() if line.strip()]


def label_path(image):
    return Path(str(image).replace('/images/', '/labels/')).with_suffix('.txt')


def prepare(data, scratch):
    source = paths(data/'bottle_v4/mixed_train.txt')
    validation = paths(data/'bottle_v4/val.txt') + paths(data/'bottle_v3/natural_val.txt')
    assert not set(source).intersection(validation)
    randomizer = random.Random(73)
    chosen = randomizer.sample(source, len(source)//2)
    images = scratch/'images/train'
    labels = scratch/'labels/train'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    augmented = []
    for index, original in enumerate(chosen):
        destination = images/f'robust_{index:05d}.jpg'
        label = labels/f'robust_{index:05d}.txt'
        image = cv2.imread(str(original))
        if image is None or not label_path(original).is_file():
            raise RuntimeError(f'Missing training pair {original}')
        condition = CONDITIONS[1+index%4]
        if not cv2.imwrite(str(destination), transform(image, condition, index+73, True)):
            raise RuntimeError(f'Unable to write {destination}')
        shutil.copyfile(label_path(original), label)
        augmented.append(destination)
    train_list = scratch/'train.txt'
    train_list.write_text('\n'.join(map(str, source+augmented))+'\n')
    config = scratch/'robust.yaml'
    config.write_text(yaml.safe_dump({'path': str(scratch), 'train':str(train_list),
        'val':str(data/'bottle_v4/val.txt'), 'names':{0:'bottle'}}))
    print(f'Prepared {len(source)} original and {len(augmented)} augmented training images', flush=True)
    return config


def evaluate(weights, data, device):
    model = YOLO(str(weights))
    report = {}
    for domain, listing in [('natural',data/'bottle_v3/natural_val.txt'),('external',data/'bottle_v4/val.txt')]:
        files = paths(listing)
        truth = [read_truth(file) for file in files]
        report[domain] = {}
        for condition in CONDITIONS:
            predictions = []
            for start in range(0, len(files), 8):
                frames = []
                for index, file in enumerate(files[start:start+8],start):
                    image = cv2.imread(str(file))
                    if image is None: raise RuntimeError(f'Cannot read {file}')
                    frames.append(transform(image,condition,index+10000))
                for result in model.predict(frames,imgsz=960,conf=.001,iou=.5,device=device,verbose=False):
                    predictions.append([(*box,float(conf)) for box,conf in zip(result.boxes.xywhn.cpu().tolist(),result.boxes.conf.cpu().tolist())])
            ap = [average_precision(predictions,truth,.5+.05*i)[0] for i in range(10)]
            report[domain][condition] = {'images':len(files),'map50':ap[0],'map50_95':float(np.mean(ap))}
            print('EVALUATION',weights.name,domain,condition,json.dumps(report[domain][condition]),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('HydroBots'))
    parser.add_argument('--scratch',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--device',default='0')
    args=parser.parse_args()
    data=(args.root/'dataset').resolve()
    scratch=args.scratch.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    baseline=(args.root/'models/detection/selected_bottle_mango_v4.pt').resolve()
    baseline_result=args.output/'baseline.json'
    if not baseline_result.exists():
        baseline_result.write_text(json.dumps(evaluate(baseline,data,args.device),indent=2))
    config=prepare(data,scratch)
    run=scratch/'runs/robust_finetune'
    candidate=run/'weights/best.pt'
    if not candidate.exists():
        YOLO(str(baseline)).train(data=str(config),epochs=args.epochs,imgsz=768,batch=8,
            device=args.device,workers=1,seed=73,optimizer='AdamW',lr0=.00015,lrf=.1,
            warmup_epochs=1,mosaic=.15,close_mosaic=3,hsv_h=.01,hsv_s=.22,hsv_v=.25,
            degrees=3,fliplr=.5,flipud=0,cache=False,project=str(run.parent),name=run.name,
            exist_ok=True,save=True,plots=False)
    result=evaluate(candidate,data,args.device)
    original=json.loads(baseline_result.read_text())
    domains=('natural','external')
    clean_ok=all(result[d]['clean']['map50_95'] >= original[d]['clean']['map50_95']-.01 for d in domains)
    gain=float(np.mean([result[d][c]['map50_95']-original[d][c]['map50_95'] for d in domains for c in CONDITIONS[1:]]))
    selection='candidate' if clean_ok and gain>=.005 else 'baseline'
    shutil.copyfile(candidate,args.output/'robust_candidate.pt')
    if (run/'results.csv').exists(): shutil.copyfile(run/'results.csv',args.output/'training_results.csv')
    report={'baseline':original,'candidate':result,'clean_noninferiority':clean_ok,'stress_map50_95_gain':gain,'selected':selection,'candidate_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest()}
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2))
    print('FINAL',json.dumps(report),flush=True)


if __name__=='__main__':
    main()
