"""Test lightweight contrast correction on existing held-out inland-water images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from mango_flow70_runner import average_precision, read_truth
from mango_robustness_v7 import CONDITIONS, paths, transform


def improve_visibility(image):
    """Apply mild local contrast only when measured luminance range is limited."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0]
    sample = luminance[::8, ::8]
    low, median, high = np.percentile(sample, (5, 50, 95))
    if high-low >= 85 and median >= 65:
        return image, False
    adjusted = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8,8)).apply(luminance)
    lab[:,:,0] = cv2.addWeighted(luminance,.45,adjusted,.55,0.)
    return cv2.cvtColor(lab,cv2.COLOR_LAB2BGR), True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('HydroBots'))
    parser.add_argument('--baseline-results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='0')
    args=parser.parse_args()
    model=YOLO(str(args.root/'models/detection/selected_bottle_mango_v4.pt'))
    data=args.root/'dataset'
    baseline=json.loads(args.baseline_results.read_text())
    candidate={}
    for domain,listing in [('natural',data/'bottle_v3/natural_val.txt'),('external',data/'bottle_v4/val.txt')]:
        files=paths(listing)
        truth=[read_truth(p) for p in files]
        candidate[domain]={}
        for condition in CONDITIONS:
            predictions=[]
            corrected=0
            for start in range(0,len(files),8):
                frames=[]
                for index,p in enumerate(files[start:start+8],start):
                    image=cv2.imread(str(p))
                    if image is None: raise RuntimeError(f'Unreadable image {p}')
                    image,changed=improve_visibility(transform(image,condition,index+10000))
                    frames.append(image)
                    corrected+=int(changed)
                for result in model.predict(frames,imgsz=960,conf=.001,iou=.5,device=args.device,verbose=False):
                    predictions.append([(*b,float(c)) for b,c in zip(result.boxes.xywhn.cpu().tolist(),result.boxes.conf.cpu().tolist())])
            ap=[average_precision(predictions,truth,.5+.05*i)[0] for i in range(10)]
            candidate[domain][condition]={'images':len(files),'corrected':corrected,'map50':ap[0],'map50_95':float(np.mean(ap))}
            print('VISIBILITY',domain,condition,json.dumps(candidate[domain][condition]),flush=True)
    domains=('natural','external')
    stress_gain=float(np.mean([candidate[d][c]['map50_95']-baseline[d][c]['map50_95'] for d in domains for c in CONDITIONS[1:]]))
    clean_ok=all(candidate[d]['clean']['map50_95']>=baseline[d]['clean']['map50_95']-.01 for d in domains)
    outcome={'baseline':baseline,'candidate':candidate,'stress_gain':stress_gain,'clean_noninferiority':clean_ok,'selected':'adaptive' if clean_ok and stress_gain>=.005 else 'original'}
    args.output.write_text(json.dumps(outcome,indent=2))
    print('FINAL_VISIBILITY',json.dumps({'stress_gain':stress_gain,'clean_noninferiority':clean_ok,'selected':outcome['selected']}),flush=True)


if __name__=='__main__':main()
