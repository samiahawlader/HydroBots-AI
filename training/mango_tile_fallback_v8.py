"""Evaluate an optional overlapping-tile fallback for distant floating bottles."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from mango_flow70_runner import average_precision, merge, read_truth


def boxes(result):
    return [(*b,float(c)) for b,c in zip(result.boxes.xywhn.cpu().tolist(),result.boxes.conf.cpu().tolist())]


def tile_predict(model,image,device):
    height,width=image.shape[:2]
    tw,th=round(width*.60),round(height*.60)
    bounds=[(x,y,x+tw,y+th) for y in (0,height-th) for x in (0,width-tw)]
    crops=[image[y1:y2,x1:x2] for x1,y1,x2,y2 in bounds]
    predictions=[]
    for result,(x1,y1,x2,y2) in zip(model.predict(crops,imgsz=640,conf=.001,iou=.5,device=device,verbose=False),bounds):
        for cx,cy,w,h,c in boxes(result):
            predictions.append(((x1+cx*(x2-x1))/width,(y1+cy*(y2-y1))/height,w*(x2-x1)/width,h*(y2-y1)/height,c))
    return predictions


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('HydroBots'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='0')
    args=p.parse_args()
    data=args.root/'dataset'
    model=YOLO(str(args.root/'models/detection/selected_bottle_mango_v4.pt'))
    outcomes={}
    for name,listing in [('natural',data/'bottle_v3/natural_val.txt'),('external',data/'bottle_v4/val.txt')]:
        files=[Path(line) for line in listing.read_text().splitlines() if line.strip()]
        truth=[read_truth(p) for p in files]
        base=[]; adaptive=[]; triggered=0
        for start in range(0,len(files),8):
            frames=[cv2.imread(str(f)) for f in files[start:start+8]]
            if any(frame is None for frame in frames):raise RuntimeError('Missing validation image')
            for result,frame in zip(model.predict(frames,imgsz=960,conf=.001,iou=.5,device=args.device,verbose=False),frames):
                original=boxes(result);base.append(original)
                if not any(b[4]>=.30 for b in original):
                    triggered+=1
                    adaptive.append(merge(original,tile_predict(model,frame,args.device)))
                else:adaptive.append(original)
        metrics={}
        for mode,predictions in [('baseline',base),('tile_fallback',adaptive)]:
            ap=[average_precision(predictions,truth,.5+.05*i)[0] for i in range(10)]
            metrics[mode]={'map50':ap[0],'map50_95':float(np.mean(ap))}
        outcomes[name]={'images':len(files),'fallback_images':triggered,**metrics}
        print('TILE',name,json.dumps(outcomes[name]),flush=True)
    gains=[v['tile_fallback']['map50_95']-v['baseline']['map50_95'] for v in outcomes.values()]
    result={'domains':outcomes,'mean_gain':float(np.mean(gains)),'selected':'tile_fallback' if min(gains)>=-.005 and np.mean(gains)>=.005 else 'baseline','deployment':'additional compute requires hardware latency measurement'}
    args.output.write_text(json.dumps(result,indent=2))
    print('FINAL_TILE',json.dumps(result),flush=True)


if __name__=='__main__':main()
