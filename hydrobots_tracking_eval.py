"""Single-target track annotation and evaluation for the HydroBots collection task."""
from pathlib import Path
import argparse
import csv
import json
import math

from hydrobots_autonomy_v5 import TargetLock, Detection

TRUTH_FIELDS=['clip','frame','status','truth_id','x1','y1','x2','y2','notes']
PRED_FIELDS=['clip','frame','track_id','observed','confirmed','confidence','x1','y1','x2','y2']


def write_csv(path,fields,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def template(path):
    # Frame counts verified by the completed MangoLab v5 replay.
    clips={'Sequence_102.avi':48,'Sequence_24.avi':37,'Sequence_85.avi':129}
    rows=[dict(clip=clip,frame=frame,status='unreviewed',truth_id='',x1='',y1='',x2='',y2='',notes='')
          for clip,count in clips.items() for frame in range(count)]
    write_csv(path,TRUTH_FIELDS,rows)


def replay(model,videos,output,imgsz,device):
    import cv2
    from ultralytics import YOLO
    detector=YOLO(str(model),task='detect')
    rows=[]
    for clip in sorted(videos.glob('*.avi')):
        capture=cv2.VideoCapture(str(clip))
        if not capture.isOpened():raise RuntimeError(f'Cannot open {clip}')
        fps=capture.get(cv2.CAP_PROP_FPS) or 10.
        tracker=TargetLock(max_gap=max(.4,2/fps))
        frame_idx=0
        try:
            while True:
                ok,frame=capture.read()
                if not ok:break
                result=detector.predict(frame,imgsz=imgsz,conf=.10,iou=.5,device=device,verbose=False)[0]
                detections=[Detection(*box,conf) for box,conf in zip(result.boxes.xywhn.cpu().tolist(),result.boxes.conf.cpu().tolist())]
                target=tracker.update(detections,(frame_idx+1)/fps)
                observed=bool(target and target.observed)
                row=dict(clip=clip.name,frame=frame_idx,track_id=target.track_id if target else '',observed=int(observed),
                         confirmed=int(bool(target and target.confirmed)),confidence=target.confidence if target else 0.,x1='',y1='',x2='',y2='')
                if observed:
                    box=tracker.target
                    row.update(x1=max(0.,box.cx-box.width/2),y1=max(0.,box.cy-box.height/2),
                               x2=min(1.,box.cx+box.width/2),y2=min(1.,box.cy+box.height/2))
                rows.append(row);frame_idx+=1
        finally:capture.release()
    write_csv(output,PRED_FIELDS,rows)


def bounds(row):
    box=tuple(float(row[k]) for k in ('x1','y1','x2','y2'))
    if not all(math.isfinite(v) and 0<=v<=1 for v in box) or box[2]<=box[0] or box[3]<=box[1]:
        raise ValueError(f'Invalid normalized box: {row["clip"]} frame {row["frame"]}')
    return box


def iou(a,b):
    overlap=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
    return overlap/union if union else 0.


def read_rows(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


def score(truth,predictions,threshold=.5):
    def index(rows):
        result={}
        for row in rows:
            key=(row['clip'],int(row['frame']))
            if key in result:raise ValueError(f'Duplicate frame {key}')
            result[key]=row
        return result
    gt=index(truth);pred=index(predictions)
    statuses={'visible','absent','occluded','ignore','unreviewed'}
    unknown={r['status'] for r in gt.values()}-statuses
    if unknown:raise ValueError(f'Unknown annotation statuses: {unknown}')
    reviewed={k:r for k,r in gt.items() if r['status'] not in {'ignore','unreviewed'}}
    if not reviewed:raise ValueError('No reviewed annotations. Complete ground truth before reporting scores.')
    missing=set(reviewed)-set(pred)
    if missing:raise ValueError(f'Missing predictions for {len(missing)} reviewed frames')
    results={}
    for mode in ('observed','confirmed'):
        tp=fp=fn=negative=visible=0
        switches=0
        last_match=None
        overlaps=[]
        for key,row in sorted(reviewed.items()):
            p=pred[key];active=p[mode] in {'1','true','True'}
            if row['status']!='visible':
                negative+=1;fp+=int(active);last_match=None;continue
            visible+=1
            if not row['truth_id']:raise ValueError(f'Missing target identity at {key}')
            ground=bounds(row)
            overlap=iou(ground,bounds(p)) if active else 0.
            if active and overlap>=threshold:
                if not p['track_id']:raise ValueError(f'Missing predicted track ID at {key}')
                tp+=1;overlaps.append(overlap)
                if last_match and last_match[0]==key[0] and last_match[1]+1==key[1] and last_match[2]==row['truth_id'] and last_match[3]!=p['track_id']:
                    switches+=1
                last_match=(key[0],key[1],row['truth_id'],p['track_id'])
            else:
                fn+=1;fp+=int(active);last_match=None
        results[mode]=dict(tp=tp,fp=fp,fn=fn,visible_frames=visible,nonvisible_frames=negative,
             precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
             mean_matched_iou=sum(overlaps)/len(overlaps) if overlaps else None,
             consecutive_match_id_switches=switches)
    return dict(reviewed_frames=len(reviewed),ignored_or_unreviewed_frames=len(gt)-len(reviewed),iou_threshold=threshold,results=results)


def self_test():
    gt=[dict(clip='a',frame=str(i),status='visible' if i<3 else 'absent',truth_id='bottle-1' if i<3 else '',x1='0.1',y1='0.2',x2='0.3',y2='0.4') for i in range(4)]
    pred=[dict(clip='a',frame=str(i),track_id=str(i+1),observed='1' if i!=2 else '0',confirmed='1' if i==0 else '0',x1='0.1',y1='0.2',x2='0.3',y2='0.4') for i in range(4)]
    r=score(gt,pred)
    assert r['results']['observed']['tp']==2 and r['results']['observed']['fn']==1 and r['results']['observed']['fp']==1
    assert r['results']['observed']['consecutive_match_id_switches']==1
    assert r['results']['confirmed']['tp']==1 and r['results']['confirmed']['fn']==2
    print('Tracking evaluation self-test passed')


if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='mode',required=True)
    t=sub.add_parser('template');t.add_argument('--output',type=Path,required=True)
    r=sub.add_parser('replay');r.add_argument('--model',type=Path,required=True);r.add_argument('--videos',type=Path,required=True);r.add_argument('--output',type=Path,required=True);r.add_argument('--imgsz',type=int,default=960);r.add_argument('--device',default='0')
    e=sub.add_parser('score');e.add_argument('--truth',type=Path,required=True);e.add_argument('--predictions',type=Path,required=True);e.add_argument('--output',type=Path,required=True)
    sub.add_parser('self-test')
    a=p.parse_args()
    if a.mode=='template':template(a.output)
    elif a.mode=='replay':replay(a.model,a.videos,a.output,a.imgsz,a.device)
    elif a.mode=='score':
        result=score(read_rows(a.truth),read_rows(a.predictions));a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    else:self_test()
