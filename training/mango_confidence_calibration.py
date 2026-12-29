"""Calibrate bottle detection confidence on held-out clean and stressed images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from mango_flow70_runner import average_precision, read_truth
from mango_robustness_v7 import CONDITIONS, paths, transform


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('HydroBots'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='0')
    args=parser.parse_args()
    model=YOLO(str(args.root/'models/detection/selected_bottle_mango_v4.pt'))
    data=args.root/'dataset'
    thresholds=[.15,.20,.25,.30,.35,.40,.45,.50]
    results={str(t):{} for t in thresholds}
    for domain,listing in [('natural',data/'bottle_v3/natural_val.txt'),('external',data/'bottle_v4/val.txt')]:
        files=paths(listing)
        truth=[read_truth(file) for file in files]
        for condition in CONDITIONS:
            predictions=[]
            for start in range(0,len(files),8):
                frames=[transform(cv2.imread(str(file)),condition,index+10000) for index,file in enumerate(files[start:start+8],start)]
                for r in model.predict(frames,imgsz=960,conf=.10,iou=.5,device=args.device,verbose=False):
                    predictions.append([(*box,float(conf)) for box,conf in zip(r.boxes.xywhn.cpu().tolist(),r.boxes.conf.cpu().tolist())])
            for threshold in thresholds:
                boxes=[[b for b in row if b[4]>=threshold] for row in predictions]
                _,precision,recall=average_precision(boxes,truth,.5)
                f1=2*precision*recall/(precision+recall) if precision+recall else 0.
                results[str(threshold)][f'{domain}_{condition}']={'precision':precision,'recall':recall,'f1':f1}
            print('CALIBRATED',domain,condition,flush=True)
    scores={t:float(np.mean([row['f1'] for row in conditions.values()])) for t,conditions in results.items()}
    # Precision protection in each domain-condition limits additional false detections.
    baseline=results['0.3']
    eligible=[t for t in results if all(results[t][k]['precision']>=v['precision']-.005 for k,v in baseline.items())]
    best=max(eligible,key=lambda t:scores[t])
    selected=best if scores[best]>=scores['0.3']+.005 else '0.3'
    report={'metrics':results,'mean_f1':scores,'selected_detection_confidence':float(selected),'baseline_confidence':.30,'movement_policy':'unchanged; physical validation required'}
    args.output.write_text(json.dumps(report,indent=2))
    print('FINAL_CALIBRATION',json.dumps({'mean_f1':scores,'selected':selected}),flush=True)


if __name__=='__main__':main()
