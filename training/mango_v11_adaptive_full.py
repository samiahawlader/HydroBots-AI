"""Evaluate the adaptive V11 search policy alongside both original V11 budgets on all matched FloW clips."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile
import time
import zipfile
import zlib

from hydrobots_autonomy_v5 import Detection, TargetLock
from hydrobots_hybrid import SearchGate, predict_boxes, merge_boxes
from mango_flow70_runner import digest, csv_file

POLICIES={'budget15':15,'budget8':8,'adaptive960':15}


def replay(primary, secondary, video, output, device):
    import cv2
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise RuntimeError(f'Cannot decode {video}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 20.
    expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    trackers={name:TargetLock(max_gap=max(.4,2/fps)) for name in POLICIES}
    gates={name:SearchGate(gap_frames=gap) for name,gap in POLICIES.items()}
    previous={name:None for name in POLICIES}
    records={name:[] for name in POLICIES}
    primary_started=time.monotonic()
    frames=0
    try:
        while True:
            ok,image=cap.read()
            if not ok: break
            first=predict_boxes(primary,image,960,device)
            requested={name:gate.request(first,previous[name]) for name,gate in gates.items()}
            second=predict_boxes(secondary,image,960,device) if any(requested.values()) else []
            for name,tracker in trackers.items():
                merged=merge_boxes(first,second) if requested[name] else first
                if name=='adaptive960' and requested[name]: gates[name].observe_secondary(second)
                track=tracker.update([Detection(*box) for box in merged],(frames+1)/fps)
                previous[name]=track
                observed=bool(track and track.observed)
                target=tracker.target if observed else None
                records[name].append({'frame':frames,'timestamp_s':round(frames/fps,4),
                    'primary_detections':len(first),'secondary_called':int(requested[name]),
                    'secondary_detections':len(second) if requested[name] else 0,
                    'detection_count':len(merged),'max_confidence':max((box[4] for box in merged),default=0.),
                    'track_id':track.track_id if track else '', 'observed':int(observed),
                    'confirmed':int(bool(track and track.confirmed)), 'cx':target.cx if target else '',
                    'cy':target.cy if target else '', 'width':target.width if target else '',
                    'height':target.height if target else '', 'motion_commands':0})
            frames+=1
    finally: cap.release()
    if frames<1 or (expected and expected!=frames): raise RuntimeError(f'Incomplete decode {video}: {frames}/{expected}')
    summary={'video':video.name,'frames':frames,'expected_frames':expected,'fps':fps,
             'elapsed_seconds':round(time.monotonic()-primary_started,3)}
    for name,rows in records.items():
        run=longest=0
        prev=None
        for row in rows:
            if row['observed']:
                run=run+1 if row['track_id']==prev else 1
                longest=max(longest,run)
                prev=row['track_id']
            else: run=0
        summary[name]={'detection_frames':sum(r['detection_count']>0 for r in rows),
            'observed_target_frames':sum(r['observed'] for r in rows), 'confirmed_target_frames':sum(r['confirmed'] for r in rows),
            'secondary_inference_frames':sum(r['secondary_called'] for r in rows), 'longest_observed_run':longest,
            'unique_track_ids':len({r['track_id'] for r in rows if r['observed']}), 'motion_commands':0}
        csv_file(output/f'{name}_frames.csv',rows)
    return summary


def aggregate(output):
    rows=[json.loads(path.read_text()) for path in sorted(output.glob('Sequence_*/summary.json'))]
    totals={'completed_videos':len(rows),'frames':sum(r['frames'] for r in rows)}
    for name in POLICIES:
        totals[name]={key:sum(r[name][key] for r in rows) for key in ('detection_frames','observed_target_frames','confirmed_target_frames','secondary_inference_frames','motion_commands','longest_observed_run','unique_track_ids')}
        totals[name]['videos_with_confirmed_target']=sum(r[name]['confirmed_target_frames']>0 for r in rows)
    data={'totals':totals,'clips':rows}
    (output/'aggregate.json').write_text(json.dumps(data,indent=2))
    flat=[]
    for r in rows:
        row={k:r[k] for k in ('video','frames','expected_frames','fps','source_crc32','source_bytes','elapsed_seconds')}
        for name in POLICIES:row.update({name+'_'+k:v for k,v in r[name].items()})
        flat.append(row)
    csv_file(output/'clip_results.csv',flat)
    print('AGGREGATE',json.dumps(totals),flush=True)
    return data


def process_video(primary,secondary,video,item,output,device):
    dest=output/video.stem
    dest.mkdir(exist_ok=True)
    mark=dest/'summary.json'
    if mark.exists():
        old=json.loads(mark.read_text())
        assert old['source_crc32']==item['crc32'] and old['source_bytes']==item['bytes']
        return
    data=replay(primary,secondary,video,dest,device)
    data.update(source_crc32=item['crc32'],source_bytes=item['bytes'])
    mark.write_text(json.dumps(data,indent=2))
    print('CLIP',video.name,data['frames'],data['budget15']['confirmed_target_frames'],data['budget8']['confirmed_target_frames'],data['adaptive960']['confirmed_target_frames'],flush=True)


def main():
    from ultralytics import YOLO
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('HydroBots'))
    p.add_argument('--device',default='0')
    a=p.parse_args()
    root=a.root.resolve()
    output=root/'experiments/flow70_v11_adaptive'
    output.mkdir(parents=True,exist_ok=True)
    scratch=Path.home()/'hydrobots_v11_adaptive_full';scratch.mkdir(exist_ok=True)
    first=root/'experiments/potato_v9/selected_bottle_mango_v9.pt'
    second=root/'experiments/capacity_v10/yolo11s_candidate.pt'
    expected={'primary_sha256':'e2c0b23f0fdd0f1d83b9f291f27a808c953693e10cd3540bac5f69a8badf020c','secondary_sha256':'e0851447ec77d171a04a3745b18953f22d785746e92fc882c7bf691189fb58d7'}
    assert digest(first)==expected['primary_sha256'] and digest(second)==expected['secondary_sha256']
    config={**expected,'primary_imgsz':960,'secondary_imgsz':960,'burst_frames':3,'weak_streak':2,'weak_confidence':.30,'policies':POLICIES,'adaptive960_abort_empty_burst':True,'source':'all native frames'}
    config_path=output/'configuration.json'
    if config_path.exists(): assert json.loads(config_path.read_text())==config
    config_path.write_text(json.dumps(config,indent=2))
    baseline=json.loads((root/'experiments/flow70_v9/aggregate.json').read_text())
    old={r['video']:r for r in baseline['clips']}
    primary=YOLO(str(first),task='detect');secondary=YOLO(str(second),task='detect')
    retained=list((root/'videos/original').glob('*.avi')) + list((Path.home()/'hydrobots_pi_opt/challenge').glob('*.avi'))
    for video in sorted(retained):
        row=old[video.name]
        crc=0
        with video.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):crc=zlib.crc32(block,crc)
        assert video.stat().st_size==row['source_bytes'] and f'{crc:08x}'==row['source_crc32']
        process_video(primary,secondary,video,{'crc32':row['source_crc32'],'bytes':row['source_bytes']},output,a.device)
    aggregate(output)
    while True:
        if len(list(output.glob('Sequence_*/summary.json')))==70:
            result=aggregate(output)
            assert result['totals']['frames']==7704 and set(x['video'] for x in result['clips'])==set(old)
            for r in result['clips']:
                for field in ('frames','expected_frames','source_crc32','source_bytes'):assert r[field]==old[r['video']][field]
            print('ADAPTIVE_FULL_COMPLETE',flush=True);break
        for batch in sorted(Path('.').glob('flow_v10_batch*.zip')):
            try:
                with zipfile.ZipFile(batch) as archive:
                    items=json.loads(archive.read('batch_manifest.json'))['items']
                    assert items and archive.testzip() is None
            except (ValueError,OSError,KeyError,zipfile.BadZipFile,AssertionError):continue
            print('PROCESSING',batch.name,flush=True)
            with zipfile.ZipFile(batch) as archive:
                for item in items:
                    clip=item['clip']; info=archive.getinfo(clip)
                    assert f'{info.CRC:08x}'==item['crc32'] and info.file_size==item['bytes']
                    assert old[clip]['source_crc32']==item['crc32'] and old[clip]['source_bytes']==item['bytes']
                    with tempfile.TemporaryDirectory(prefix='hybrid_',dir=scratch) as tmp:
                        video=Path(tmp)/clip
                        with archive.open(clip) as src,video.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
                        process_video(primary,secondary,video,item,output,a.device)
            aggregate(output);batch.unlink();print('FINISHED',batch.name,flush=True)
        time.sleep(3)

if __name__=='__main__':main()
