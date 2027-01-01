"""Compare V9 and conditional search assistance against seven reserved Bangladesh images."""
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from hydrobots_hybrid import merge_boxes, overlap, predict_boxes

REVISION = '76b84abc4c8180f7ee0a67abfee917185d925776'
BASE = f'https://raw.githubusercontent.com/m0-n/Plastic-Bottles-Dataset/{REVISION}/'


def fetch(relative, destination):
    if not destination.exists():
        with urlopen(BASE + quote(relative, safe='/'), timeout=45) as response:
            destination.write_bytes(response.read())
    return destination


def match(predictions, truth, threshold):
    remaining = list(truth)
    tp = fp = 0
    for prediction in sorted((p for p in predictions if p[4] >= threshold), key=lambda p: p[4], reverse=True):
        scores = [overlap(prediction, target) for target in remaining]
        if scores and max(scores) >= .5:
            tp += 1
            remaining.pop(scores.index(max(scores)))
        else:
            fp += 1
    return dict(tp=tp, fp=fp, fn=len(remaining))


def main():
    root = Path('HydroBots').resolve()
    output = root/'experiments/v11_pi_optimize/regional'
    output.mkdir(parents=True, exist_ok=True)
    scratch = Path.home()/'hydrobots_pi_opt/regional'
    scratch.mkdir(parents=True, exist_ok=True)
    with (root/'experiments/capacity_v10/regional_manifest.csv').open() as source:
        held = [row for row in csv.DictReader(source) if row['split'] == 'test' and row['status'] == 'accepted']
    assert len(held) == 7
    first = YOLO(str(root/'experiments/potato_v9/selected_bottle_mango_v9.pt'))
    second = YOLO(str(root/'experiments/capacity_v10/yolo11s_candidate.pt'))
    rows = []
    for row in held:
        image_path = fetch(row['image'], scratch/f"{row['id']}.jpg")
        assert hashlib.sha256(image_path.read_bytes()).hexdigest() == row['sha256']
        xml_path = fetch(str(Path(row['image']).with_suffix('.xml')), scratch/f"{row['id']}.xml")
        annotation = ET.parse(xml_path).getroot()
        with Image.open(image_path) as image:
            width, height = image.size
            assert (width, height) == (int(annotation.findtext('size/width')), int(annotation.findtext('size/height')))
            image = image.convert('RGB'); image.thumbnail((1600,1600), Image.Resampling.LANCZOS)
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        truth = []
        for obj in annotation.findall('object'):
            if obj.findtext('name', '').strip().lower() == 'plastic bottle':
                box = obj.find('bndbox')
                x1, y1, x2, y2 = (float(box.findtext(k)) for k in ('xmin','ymin','xmax','ymax'))
                truth.append(((x1+x2)/(2*width),(y1+y2)/(2*height),(x2-x1)/width,(y2-y1)/height,1.0))
        assert len(truth) == int(row['bottles'])
        primary = predict_boxes(first, frame, 960, '0')
        weak = not any(box[4] >= .30 for box in primary)
        predictions = {'v9': primary}
        for size in (960,768,640):
            predictions[f'search{size}'] = merge_boxes(primary,predict_boxes(second,frame,size,'0')) if weak else primary
        rows.append(dict(id=row['id'], source_sha256=row['sha256'], bottles=len(truth), weak=weak,
                         policies={key:{str(threshold):match(boxes,truth,threshold) for threshold in (.10,.30)} for key,boxes in predictions.items()}))
    totals = {}
    for key in rows[0]['policies']:
        totals[key] = {}
        for threshold in ('.1','.3'):
            threshold = str(float(threshold))
            result = {metric:sum(row['policies'][key][threshold][metric] for row in rows) for metric in ('tp','fp','fn')}
            result['precision'] = result['tp'] / max(1, result['tp'] + result['fp'])
            result['recall'] = result['tp'] / max(1, result['tp'] + result['fn'])
            totals[key][threshold] = result
    report = dict(revision=REVISION,images=len(rows),ground_truth_bottles=sum(row['bottles'] for row in rows),
                  weak_images=sum(row['weak'] for row in rows), note='Static search-state proxy; temporal gate and tracking are assessed separately.', totals=totals, rows=rows)
    (output/'comparison.json').write_text(json.dumps(report,indent=2))
    print('REGIONAL_COMPLETE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
