"""Bounded FloW replay and inference-policy comparison in MangoLab.

All original AVI frames are decoded at their native resolution. Neither
predicted tracks nor detections are treated as ground truth.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import zipfile

from hydrobots_autonomy_v5 import Detection, TargetLock


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def boxes(model,frame,size,device,conf):
    r=model.predict(frame,imgsz=size,conf=conf,iou=.5,device=device,verbose=False)[0]
    return [(float(x),float(y),float(w),float(h),float(c)) for (x,y,w,h),c in zip(r.boxes.xywhn.cpu().tolist(),r.boxes.conf.cpu().tolist())]


def corners(box):
    x,y,w,h=box[:4];return max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)


def iou(a,b):
    x1,y1,x2,y2=corners(a);a1,b1,a2,b2=corners(b)
    inter=max(0,min(x2,a2)-max(x1,a1))*max(0,min(y2,b2)-max(y1,b1))
    union=(x2-x1)*(y2-y1)+(a2-a1)*(b2-b1)-inter
    return inter/union if union>0 else 0.


def merge(a,b):
    kept=[]
    for candidate in sorted(a+b,key=lambda box:box[4],reverse=True):
        if not any(iou(candidate,k)>.5 for k in kept):kept.append(candidate)
    return kept


def predict_pair(model,frame,device,conf):
    base=boxes(model,frame,960,device,conf)
    fallback=not any(b[4]>=.30 for b in base)
    enhanced=merge(base,boxes(model,frame,1280,device,conf)) if fallback else base
    return base,enhanced,fallback


def csv_file(path,rows):
    if rows:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def replay_one(model,video,output,device):
    import cv2
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise RuntimeError(f'Cannot decode {video.name}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 20.
    expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    locks={name:TargetLock(max_gap=max(.4,2/fps)) for name in ('baseline','fallback')}
    histories={name:[] for name in locks};fallback_count=0;started=time.monotonic()
    frame=0
    try:
        while True:
            ok,image=cap.read()
            if not ok:break
            first,second,fallback=predict_pair(model,image,device,.10)
            fallback_count+=int(fallback)
            for name,predictions in (('baseline',first),('fallback',second)):
                lock=locks[name];track=lock.update([Detection(*b) for b in predictions],(frame+1)/fps)
                observed=bool(track and track.observed);box=lock.target if observed else None
                histories[name].append(dict(frame=frame,timestamp_s=round(frame/fps,4),detection_count=len(predictions),
                    max_confidence=max((p[4] for p in predictions),default=0.),track_id=track.track_id if track else '',
                    observed=int(observed),confirmed=int(bool(track and track.confirmed)),
                    cx=box.cx if box else '',cy=box.cy if box else '',width=box.width if box else '',height=box.height if box else '',
                    motion_commands=0))
            frame+=1
    finally:cap.release()
    if frame<1 or (expected>0 and frame!=expected):raise RuntimeError(f'Incomplete decoding {video.name}: {frame}/{expected}')
    result=dict(video=video.name,frames=frame,expected_frames=expected,fps=fps,fallback_inference_frames=fallback_count,
                elapsed_seconds=round(time.monotonic()-started,3))
    for name,records in histories.items():
        longest=run=0;prev=None
        for record in records:
            if record['observed']:
                run=run+1 if record['track_id']==prev else 1
                prev=record['track_id'];longest=max(longest,run)
            else:run=0
        result[name]=dict(detection_frames=sum(r['detection_count']>0 for r in records),observed_target_frames=sum(r['observed'] for r in records),
            confirmed_target_frames=sum(r['confirmed'] for r in records),longest_observed_run=longest,
            unique_track_ids=len({r['track_id'] for r in records if r['observed']}),motion_commands=0)
        csv_file(output/f'{name}_frames.csv',records)
    return result


def batch_run(model_path,batch,output,device,temp_root=None):
    from ultralytics import YOLO
    output.mkdir(parents=True,exist_ok=True)
    fingerprint=digest(model_path)
    config=output/'configuration.json'
    identity=dict(model_sha256=fingerprint,baseline_imgsz=960,fallback_imgsz=1280,fallback_trigger_confidence=.30,decode='all native frames')
    if config.exists() and json.loads(config.read_text())!=identity:raise RuntimeError('Output model or policy differs')
    config.write_text(json.dumps(identity,indent=2))
    model=YOLO(str(model_path),task='detect')
    with zipfile.ZipFile(batch) as z:
        manifest=json.loads(z.read('batch_manifest.json'))
        for item in manifest['items']:
            clip=item['clip'];info=z.getinfo(clip)
            if info.CRC!=int(item['crc32'],16) or info.file_size!=item['bytes']:raise RuntimeError('Source video integrity mismatch')
            directory=output/Path(clip).stem;directory.mkdir(exist_ok=True)
            mark=directory/'summary.json'
            if mark.exists():
                old=json.loads(mark.read_text());assert old['source_crc32']==item['crc32'];print('SKIP',clip,flush=True);continue
            with tempfile.TemporaryDirectory(prefix='flow70_',dir=temp_root) as temporary:
                video=Path(temporary)/Path(clip).name
                with z.open(clip) as source,video.open('wb') as dest:shutil.copyfileobj(source,dest,1024*1024)
                result=replay_one(model,video,directory,device)
                result.update(source_crc32=item['crc32'],source_bytes=item['bytes'])
                mark.write_text(json.dumps(result,indent=2))
                print('CLIP',clip,result['frames'],result['baseline']['confirmed_target_frames'],result['fallback']['confirmed_target_frames'],flush=True)
    aggregate(output)


def aggregate(output):
    rows=[json.loads(p.read_text()) for p in sorted(output.glob('Sequence_*/summary.json'))]
    totals=dict(completed_videos=len(rows),frames=sum(r['frames'] for r in rows),fallback_inference_frames=sum(r['fallback_inference_frames'] for r in rows))
    for name in ('baseline','fallback'):
        totals[name]=dict(**{k:sum(r[name][k] for r in rows) for k in ('detection_frames','observed_target_frames','confirmed_target_frames','motion_commands')},
                         videos_with_confirmed_target=sum(r[name]['confirmed_target_frames']>0 for r in rows))
    (output/'aggregate.json').write_text(json.dumps(dict(totals=totals,clips=rows),indent=2))
    flat=[]
    for r in rows:
        row={k:r[k] for k in ('video','frames','expected_frames','fps','source_crc32','source_bytes','fallback_inference_frames','elapsed_seconds')}
        for name in ('baseline','fallback'):
            row.update({name+'_'+k:v for k,v in r[name].items()})
        flat.append(row)
    csv_file(output/'clip_results.csv',flat)
    print('AGGREGATE',json.dumps(totals),flush=True)
    return totals


def read_truth(image):
    label=Path(str(image).replace('/images/','/labels/')).with_suffix('.txt')
    if not label.exists():raise RuntimeError(f'Missing label {label}')
    rows=[]
    for line in label.read_text().splitlines():
        c,x,y,w,h=map(float,line.split());assert c==0;rows.append((x,y,w,h,1.))
    return rows


def average_precision(predictions,truth,threshold):
    import numpy as np
    total=sum(len(t) for t in truth)
    order=sorted(((b[4],idx,b) for idx,boxes_ in enumerate(predictions) for b in boxes_),key=lambda x:x[0],reverse=True)
    matched=[set() for _ in truth];tp=[]
    for _,idx,box in order:
        candidates=[(iou(box,target),j) for j,target in enumerate(truth[idx]) if j not in matched[idx]]
        best=max(candidates,default=(0.,-1))
        hit=best[0]>=threshold
        if hit:matched[idx].add(best[1])
        tp.append(int(hit))
    if not total or not tp:return 0.,0.,0.
    hits=np.cumsum(tp);recall=hits/total;precision=hits/np.arange(1,len(tp)+1)
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    sample=np.linspace(0,1,101);ap=np.mean([max(envelope[recall>=point],default=0.) for point in sample])
    return float(ap),float(precision[-1]),float(recall[-1])


def evaluate(model_path,lists,output,device):
    import cv2
    from ultralytics import YOLO
    model=YOLO(str(model_path),task='detect');output.mkdir(parents=True,exist_ok=True)
    results={}
    for image_list in lists:
        truth=[];predictions={'baseline':[],'fallback':[]};triggers=0
        for line in image_list.read_text().splitlines():
            if not line.strip():continue
            image=Path(line.strip())
            frame=cv2.imread(str(image))
            if frame is None:raise RuntimeError(f'Cannot read {image}')
            truth.append(read_truth(image));base,alternate,trigger=predict_pair(model,frame,device,.001)
            predictions['baseline'].append(base);predictions['fallback'].append(alternate);triggers+=int(trigger)
        row=dict(images=len(truth),instances=sum(map(len,truth)),fallback_frames=triggers)
        for name,boxes_ in predictions.items():
            values=[average_precision(boxes_,truth,.5+.05*i)[0] for i in range(10)]
            row[name]={'map50':values[0],'map50_95':sum(values)/len(values)}
        results[image_list.name]=row;print('LABELLED',image_list.name,json.dumps(row),flush=True)
    (output/'labelled_policy_comparison.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='0');p.add_argument('--batch',type=Path);p.add_argument('--temp-root',type=Path);p.add_argument('--labelled',nargs='+',type=Path);p.add_argument('--aggregate',action='store_true');a=p.parse_args()
    if a.batch:batch_run(a.model,a.batch,a.output,a.device,a.temp_root)
    elif a.labelled:evaluate(a.model,a.labelled,a.output,a.device)
    elif a.aggregate:aggregate(a.output)
    else:p.error('Specify --batch, --labelled or --aggregate')
