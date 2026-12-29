"""Prepare and validate RGB-only PoTATO with recording-day-separated partitions."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from mango_flow70_runner import average_precision, read_truth

SOURCE_MD5='0d02d1695160025bc39caa088acd728a'
SOURCE_BYTES=16084835869


def rgb_from_raw(raw):
    """Reproduce the publisher's four-polarization Bayer average in BGR order."""
    if raw.shape!=(2048,2448): raise ValueError(f'Unexpected raw dimensions {raw.shape}')
    channels=[cv2.cvtColor(raw[row::2,col::2],cv2.COLOR_BayerBG2BGR) for row,col in [(1,1),(0,1),(0,0),(1,0)]]
    a=cv2.addWeighted(channels[0],.5,channels[2],.5,0.)
    b=cv2.addWeighted(channels[1],.5,channels[3],.5,0.)
    return cv2.addWeighted(a,.5,b,.5,0.)


def day_split(stem):
    day=int(re.match(r'exp(\d+)_frame\d+$',stem).group(1))
    if day not in range(1,8):raise ValueError(f'Unexpected recording day {day}')
    return ('test' if day==7 else 'val' if day==6 else 'train'),day


def prepare(scratch):
    identity=json.loads((scratch/'verified.json').read_text())
    archive=scratch/'potato.tgz'
    if identity['md5']!=SOURCE_MD5 or identity['bytes']!=SOURCE_BYTES or archive.stat().st_size!=SOURCE_BYTES:
        raise RuntimeError('Unverified publisher archive')
    data=scratch/'rgb_dataset'
    marker=data/'prepared.json'
    if marker.exists():return data
    for split in ('train','val','test'):
        (data/'images'/split).mkdir(parents=True,exist_ok=True)
        (data/'labels'/split).mkdir(parents=True,exist_ok=True)
    annotation={}
    seen=set()
    with tarfile.open(archive,'r|gz') as source:
        for member in source:
            if not member.isfile():continue
            name=Path(member.name).name
            if name in ('train_rgb.json','val_rgb.json','test_rgb.json'):
                annotation[name]=json.load(source.extractfile(member))
            elif name.endswith('_raw.png'):
                stem=name.removesuffix('_raw.png')
                split,day=day_split(stem)
                if stem in seen:raise RuntimeError(f'Duplicate source image {stem}')
                seen.add(stem)
                destination=data/'images'/split/f'{stem}.jpg'
                encoded=source.extractfile(member).read()
                raw=cv2.imdecode(np.frombuffer(encoded,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
                if raw is None:raise RuntimeError(f'Unreadable source {name}')
                if not cv2.imwrite(str(destination),rgb_from_raw(raw),[cv2.IMWRITE_JPEG_QUALITY,90]):
                    raise RuntimeError(f'Could not save {destination}')
                if len(seen)%500==0:print('RGB_CONVERTED',len(seen),flush=True)
    if len(annotation)!=3:raise RuntimeError('Missing RGB partition annotations')
    files=defaultdict(list)
    rows=[]
    used=set()
    for official,document in annotation.items():
        image_ids={record['id'] for record in document['images']}
        if len(image_ids)!=len(document['images']):raise RuntimeError('Duplicate image IDs in source annotations')
        if any(item['image_id'] not in image_ids for item in document['annotations']):raise RuntimeError('Orphan source annotation')
        categories={c['id']:c['name'].lower() for c in document['categories']}
        if set(categories.values())!={'bottle'}:raise RuntimeError('Unexpected categories')
        labels=defaultdict(list)
        for item in document['annotations']:
            if item.get('iscrowd') or item.get('ignore'):raise RuntimeError('Ambiguous bottle annotation')
            labels[item['image_id']].append(item)
        for record in document['images']:
            stem=Path(record['file_name']).stem.removesuffix('_rgb')
            if stem in used:raise RuntimeError(f'Duplicate annotation image {stem}')
            used.add(stem)
            split,day=day_split(stem)
            image=data/'images'/split/f'{stem}.jpg'
            label=data/'labels'/split/f'{stem}.txt'
            if not image.is_file():raise RuntimeError(f'Missing original frame {stem}')
            w,h=record['width'],record['height']
            if (w,h)!=(1224,1024):raise RuntimeError(f'Unexpected annotation dimensions for {stem}')
            boxes=[]
            for item in labels[record['id']]:
                x,y,bw,bh=item['bbox']
                if min(bw,bh)<=0 or x<-.01 or y<-.01 or x+bw>w+.01 or y+bh>h+.01:
                    raise RuntimeError(f'Invalid box {stem}: {item["bbox"]}')
                x1,y1,x2,y2=max(0,x),max(0,y),min(w,x+bw),min(h,y+bh)
                boxes.append(f'0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
            if not boxes:raise RuntimeError(f'Unlabelled PoTATO image {stem}')
            label.write_text('\n'.join(boxes)+'\n')
            files[split].append(str(image))
            rows.append({'image':str(image.relative_to(data)),'source':record['file_name'],'day':day,'split':split,'published_split':official,'bottles':len(boxes),'sha256':hashlib.sha256(image.read_bytes()).hexdigest()})
    source_images=sum(len(doc['images']) for doc in annotation.values())
    source_bottles=sum(len(doc['annotations']) for doc in annotation.values())
    if len(used)!=source_images or sum(r['bottles'] for r in rows)!=source_bottles:
        raise RuntimeError('Prepared labels differ from the checksum-verified source')
    if set(files)!={'train','val','test'} or any(not rows for rows in files.values()):raise RuntimeError('Missing recording-day partition')
    print('SOURCE_TOTALS',source_images,source_bottles,'paper totals',4600,12380,flush=True)
    if used!=seen:print('Unannotated raw images excluded from explicit split lists:',len(seen-used),flush=True)
    for split,items in files.items():(data/f'{split}.txt').write_text('\n'.join(sorted(items))+'\n')
    with (data/'manifest.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    metadata={'images':len(rows),'bottles':sum(r['bottles'] for r in rows),'splits':{k:len(v) for k,v in files.items()},'days':dict(Counter(r['day'] for r in rows)),'source_md5':SOURCE_MD5,'published_paper_images':4600,'published_paper_bottles':12380,'archive_partition_counts':{k:{'images':len(v['images']),'bottles':len(v['annotations'])} for k,v in annotation.items()},'raw_images':len(seen)}
    marker.write_text(json.dumps(metadata,indent=2));print('PREPARED_POTATO',json.dumps(metadata),flush=True)
    return data


def evaluate(model_path,listing,device):
    model=YOLO(str(model_path))
    files=[Path(p) for p in listing.read_text().splitlines() if p.strip()]
    truth=[read_truth(p) for p in files]
    predictions=[]
    for start in range(0,len(files),8):
        frames=[cv2.imread(str(p)) for p in files[start:start+8]]
        if any(frame is None for frame in frames):raise IOError('Missing validation frame')
        for result in model.predict(frames,imgsz=960,conf=.001,iou=.5,device=device,verbose=False):
            predictions.append([(*b,float(c)) for b,c in zip(result.boxes.xywhn.cpu().tolist(),result.boxes.conf.cpu().tolist())])
    ap=[average_precision(predictions,truth,.5+.05*i)[0] for i in range(10)]
    result={'images':len(files),'map50':ap[0],'map50_95':float(np.mean(ap))}
    print('EVALUATED',model_path.name,listing.name,json.dumps(result),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scratch',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=Path('HydroBots'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--device',default='0')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    data=prepare(args.scratch.resolve())
    prior=(args.root/'dataset').resolve()
    baseline=(args.root/'models/detection/selected_bottle_mango_v4.pt').resolve()
    new_images=(data/'train.txt').read_text().splitlines()
    replay=(prior/'bottle_v4/mixed_train.txt').read_text().splitlines()
    if not new_images or not replay:raise RuntimeError('Empty training domain')
    ratio=(len(new_images)+len(replay)-1)//len(replay)
    mixed=new_images+replay*max(1,ratio)
    (data/'mixed.txt').write_text('\n'.join(mixed)+'\n')
    print('BALANCED_TRAINING',len(new_images),len(replay),ratio,len(mixed),flush=True)
    config=data/'mixed.yaml'
    config.write_text(yaml.safe_dump({'path':str(data),'train':str(data/'mixed.txt'),'val':str(data/'val.txt'),'test':str(data/'test.txt'),'names':{0:'bottle'}}))
    shutil.copy2(data/'prepared.json',args.output/'prepared.json')
    shutil.copy2(data/'manifest.csv',args.output/'manifest.csv')
    lists={'potato_val':data/'val.txt','natural_val':prior/'bottle_v3/natural_val.txt','external_val':prior/'bottle_v4/val.txt'}
    baseline_json=args.output/'baseline.json'
    if not baseline_json.exists():baseline_json.write_text(json.dumps({k:evaluate(baseline,v,args.device) for k,v in lists.items()},indent=2))
    run=args.scratch/'runs/potato_transfer'
    candidate=run/'weights/best.pt'
    marker=args.output/'training_complete.json'
    def persist_checkpoint(trainer):
        for source,destination in [(trainer.last,args.output/'last_checkpoint.pt'),(trainer.best,args.output/'best_checkpoint.pt')]:
            if Path(source).is_file():
                temporary=destination.with_suffix('.tmp')
                shutil.copy2(source,temporary)
                temporary.replace(destination)
        if Path(trainer.csv).is_file():shutil.copy2(trainer.csv,args.output/'training_results.csv')
    if not marker.exists():
        last=run/'weights/last.pt'
        if not last.exists() and (args.output/'last_checkpoint.pt').exists():
            last=args.output/'last_checkpoint.pt'
        if last.exists():
            import torch
            state=torch.load(last,map_location='cpu',weights_only=False)
            resumable=state.get('optimizer') is not None and state.get('epoch',-1)>=0
            del state
            if resumable:
                model=YOLO(str(last))
                model.add_callback('on_model_save',persist_checkpoint)
                model.train(resume=True,data=str(config),device=args.device,workers=1)
            elif not candidate.exists() and not (args.output/'best_checkpoint.pt').exists():raise RuntimeError('Missing best checkpoint')
        else:
            model=YOLO(str(baseline))
            model.add_callback('on_model_save',persist_checkpoint)
            model.train(data=str(config),epochs=args.epochs,imgsz=768,batch=8,workers=1,device=args.device,
                optimizer='AdamW',lr0=.00015,lrf=.1,warmup_epochs=1,seed=84,mosaic=.2,close_mosaic=3,
                degrees=3,hsv_h=.015,hsv_s=.25,hsv_v=.3,fliplr=.5,flipud=0,cache=False,project=str(run.parent),name=run.name,exist_ok=True,save=True,plots=False)
        if not candidate.exists() and (args.output/'best_checkpoint.pt').exists():candidate=args.output/'best_checkpoint.pt'
        marker.write_text(json.dumps({'candidate_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest()}))
    if not candidate.exists() and (args.output/'best_checkpoint.pt').exists():candidate=args.output/'best_checkpoint.pt'
    shutil.copy2(candidate,args.output/'potato_candidate.pt')
    if (run/'results.csv').exists():shutil.copy2(run/'results.csv',args.output/'training_results.csv')
    original=json.loads(baseline_json.read_text())
    updated={k:evaluate(candidate,v,args.device) for k,v in lists.items()}
    safe=all(updated[k]['map50_95']>=original[k]['map50_95']-.01 for k in ('natural_val','external_val'))
    gain=updated['potato_val']['map50_95']-original['potato_val']['map50_95']
    selected='candidate' if safe and gain>=.02 else 'baseline'
    report={'baseline':original,'candidate':updated,'selected':selected,'prior_domains_noninferior':safe,'potato_val_gain':gain}
    # The test set is evaluated after model selection and never enters it.
    report['potato_test']={'baseline':evaluate(baseline,data/'test.txt',args.device),'candidate':evaluate(candidate,data/'test.txt',args.device)}
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2))
    print('FINAL_POTATO',json.dumps(report),flush=True)


if __name__=='__main__':main()



