"""Exploratory validation on fully received contiguous PoTATO archive entries.

The complete publisher MD5 is required for training. This audit reads only the
verified-by-HTTP-length prefix while acquisition is in progress, and labels it
as preliminary. It neither trains nor changes the deployment model.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import tarfile

import cv2
import numpy as np
from ultralytics import YOLO
from mango_flow70_runner import average_precision
from mango_potato_v8 import rgb_from_raw


class PrefixReader:
    def __init__(self, stream, limit):
        self.stream=stream
        self.limit=limit
    def read(self,size=-1):
        remaining=max(0,self.limit-self.stream.tell())
        return self.stream.read(remaining if size<0 else min(size,remaining))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--scratch',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('HydroBots'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='0')
    p.add_argument('--limit',type=int,default=50)
    a=p.parse_args()
    state=json.loads((a.scratch/'download_state.json').read_text())
    completed=set(state['complete']); contiguous=0
    while contiguous in completed:contiguous+=1
    prefix=min(state['size'],contiguous*64*1024*1024)
    document=json.loads((a.scratch/'val_rgb_preview.json').read_text())
    annotation=defaultdict(list)
    for item in document['annotations']:annotation[item['image_id']].append(item)
    images={Path(r['file_name']).stem.removesuffix('_rgb'):r for r in document['images']}
    samples=[]
    with (a.scratch/'potato.tgz').open('rb') as file:
        try:
            with tarfile.open(fileobj=PrefixReader(file,prefix),mode='r|gz') as tar:
                for member in tar:
                    if not member.isfile() or not member.name.endswith('_raw.png'):continue
                    stem=Path(member.name).name.removesuffix('_raw.png')
                    if stem not in images:continue
                    record=images[stem]
                    raw=cv2.imdecode(np.frombuffer(tar.extractfile(member).read(),dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
                    if raw is None:raise RuntimeError(f'Cannot decode {stem}')
                    w,h=record['width'],record['height']
                    truth=[((x+bw/2)/w,(y+bh/2)/h,bw/w,bh/h,1.) for item in annotation[record['id']] for x,y,bw,bh in [item['bbox']]]
                    samples.append((stem,rgb_from_raw(raw),truth))
                    if len(samples)>=a.limit:break
        except (tarfile.ReadError,EOFError):
            if prefix==state['size']:raise
    if not samples:raise RuntimeError('No complete labelled validation frames yet')
    truth=[row[2] for row in samples]
    result={'preliminary':True,'full_archive_checksum_verified':False,'prefix_bytes':prefix,'images':len(samples),'bottles':sum(map(len,truth)),'frames':[row[0] for row in samples],'models':{}}
    for name,weight in [('v4',a.root/'models/detection/selected_bottle_mango_v4.pt'),('v7',a.root/'experiments/robust_v7/robust_candidate.pt')]:
        model=YOLO(str(weight)); predictions=[]
        for start in range(0,len(samples),8):
            frames=[r[1] for r in samples[start:start+8]]
            for output in model.predict(frames,imgsz=960,conf=.001,iou=.5,device=a.device,verbose=False):
                predictions.append([(*b,float(c)) for b,c in zip(output.boxes.xywhn.cpu().tolist(),output.boxes.conf.cpu().tolist())])
        values=[average_precision(predictions,truth,.5+.05*i)[0] for i in range(10)]
        result['models'][name]={'map50':values[0],'map50_95':float(np.mean(values))}
    a.output.write_text(json.dumps(result,indent=2))
    print('POTATO_PRELIMINARY',json.dumps({k:v for k,v in result.items() if k!='frames'}),flush=True)


if __name__=='__main__':main()
