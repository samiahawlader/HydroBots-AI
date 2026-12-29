"""Fast provisional PoTATO transfer experiment while the complete archive downloads.

Only complete publisher-labelled frames within the contiguous received prefix are
used. Recording days 1–5 train; days 6–7 are held out. A full source checksum and
full recording-day benchmark remain required for final model selection.
"""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import random
import shutil
import tarfile

import cv2
import numpy as np
import yaml
from ultralytics import YOLO
from mango_potato_v8 import rgb_from_raw, day_split, evaluate
from mango_potato_partial_audit import PrefixReader


def prepare(scratch, output):
    state=json.loads((scratch/'download_state.json').read_text())
    complete=set(state['complete']); n=0
    while n in complete:n+=1
    prefix=min(state['size'],n*64*1024*1024)
    if prefix<128*1024*1024:raise RuntimeError('Insufficient complete source prefix')
    data=scratch/'pilot_dataset'
    for split in ('train','val'):
        (data/'images'/split).mkdir(parents=True,exist_ok=True)
        (data/'labels'/split).mkdir(parents=True,exist_ok=True)
    paths=defaultdict(list); days=Counter(); bottles=Counter(); selected=set(); images={}; labels=defaultdict(list)
    with (scratch/'potato.tgz').open('rb') as stream:
        try:
            with tarfile.open(fileobj=PrefixReader(stream,prefix),mode='r|gz') as archive:
                for member in archive:
                    if not member.isfile():continue
                    name=Path(member.name).name
                    if name=='val_rgb.json':
                        document=json.load(archive.extractfile(member))
                        images={Path(r['file_name']).stem.removesuffix('_rgb'):r for r in document['images']}
                        labels=defaultdict(list)
                        for item in document['annotations']:labels[item['image_id']].append(item)
                    elif name.endswith('_raw.png') and name.removesuffix('_raw.png') in images:
                        stem=name.removesuffix('_raw.png')
                        if stem in selected:raise RuntimeError('Duplicate source frame')
                        split,day=day_split(stem); split='train' if split=='train' else 'val'
                        record=images[stem]
                        encoded=archive.extractfile(member).read()
                        image=rgb_from_raw(cv2.imdecode(np.frombuffer(encoded,dtype=np.uint8),cv2.IMREAD_GRAYSCALE))
                        w,h=record['width'],record['height']; boxes=[]
                        for item in labels[record['id']]:
                            x,y,bw,bh=item['bbox']; assert bw>0 and bh>0 and x>=-.01 and y>=-.01 and x+bw<=w+.01 and y+bh<=h+.01
                            x1,y1,x2,y2=max(0,x),max(0,y),min(w,x+bw),min(h,y+bh)
                            boxes.append(f'0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
                        if not boxes:raise RuntimeError('Missing labels')
                        destination=data/'images'/split/f'{stem}.jpg'
                        if not cv2.imwrite(str(destination),image,[cv2.IMWRITE_JPEG_QUALITY,90]):raise IOError('Image write failed')
                        (data/'labels'/split/f'{stem}.txt').write_text('\n'.join(boxes)+'\n')
                        paths[split].append(str(destination)); days[day]+=1; bottles[split]+=len(boxes);selected.add(stem)
        except (tarfile.ReadError,EOFError):
            if prefix==state['size']:raise
    if len(paths['train'])<25 or len(paths['val'])<15:
        raise RuntimeError(f'Insufficient provisional data: {dict((k,len(v)) for k,v in paths.items())}')
    for split,items in paths.items():(data/f'{split}.txt').write_text('\n'.join(sorted(items))+'\n')
    manifest={'preliminary':True,'full_archive_checksum_verified':False,'prefix_bytes':prefix,'images':{k:len(v) for k,v in paths.items()},'bottles':dict(bottles),'days':dict(days),'sources':{k:[Path(p).stem for p in v] for k,v in paths.items()}}
    (output/'prepared.json').write_text(json.dumps(manifest,indent=2));print('PILOT_PREPARED',json.dumps({k:v for k,v in manifest.items() if k!='sources'}),flush=True)
    return data


def main():
    p=argparse.ArgumentParser();p.add_argument('--scratch',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--root',type=Path,default=Path('HydroBots'));p.add_argument('--device',default='0');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    data=prepare(a.scratch.resolve(),a.output)
    prior=(a.root/'dataset').resolve();base=(a.root/'models/detection/selected_bottle_mango_v4.pt').resolve()
    old=(prior/'bottle_v4/mixed_train.txt').read_text().splitlines(); old=random.Random(84).sample(old,min(800,len(old)))
    new=(data/'train.txt').read_text().splitlines()
    (data/'mixed.txt').write_text('\n'.join(old+new*4)+'\n')
    config=data/'mixed.yaml';config.write_text(yaml.safe_dump({'path':str(data),'train':str(data/'mixed.txt'),'val':str(data/'val.txt'),'names':{0:'bottle'}}))
    lists={'potato_pilot':data/'val.txt','natural':prior/'bottle_v3/natural_val.txt','external':prior/'bottle_v4/val.txt'}
    baseline={k:evaluate(base,v,a.device) for k,v in lists.items()};(a.output/'baseline.json').write_text(json.dumps(baseline,indent=2))
    run=a.scratch/'runs/potato_pilot'
    YOLO(str(base)).train(data=str(config),epochs=4,imgsz=768,batch=8,workers=1,device=a.device,optimizer='AdamW',lr0=.0002,lrf=.1,warmup_epochs=1,seed=84,mosaic=.1,close_mosaic=2,hsv_h=.015,hsv_s=.25,hsv_v=.25,fliplr=.5,flipud=0,cache=False,project=str(run.parent),name=run.name,exist_ok=True,save=True,plots=False)
    candidate=run/'weights/best.pt';shutil.copy2(candidate,a.output/'pilot_candidate.pt');shutil.copy2(run/'results.csv',a.output/'training_results.csv')
    after={k:evaluate(candidate,v,a.device) for k,v in lists.items()}
    summary={'preliminary':True,'baseline':baseline,'candidate':after,'deployment':'existing model remains selected pending full source validation'}
    (a.output/'comparison.json').write_text(json.dumps(summary,indent=2));print('FINAL_PILOT',json.dumps(summary),flush=True)


if __name__=='__main__':main()

