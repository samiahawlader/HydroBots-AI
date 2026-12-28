"""Validate higher-resolution inference as an option for small floating bottles."""
import json
from pathlib import Path
from ultralytics import YOLO
from hydrobots_tracking import replay

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'HydroBots/experiments/mango_bottle_v4'
MODEL=ROOT/'HydroBots/models/detection/selected_bottle_mango_v4.pt'
DATA=ROOT/'HydroBots/dataset/bottle_v4/external.yaml'
OLD=ROOT/'HydroBots/dataset/bottle_v3/natural.yaml'


def evaluate(data, size, split, name):
    m=YOLO(str(MODEL)).val(data=str(data), split=split, imgsz=size, batch=4,
                           device=0, workers=1, plots=False, verbose=False,
                           project=str(OUT/'resolution'), name=name, exist_ok=True)
    return dict(map50=float(m.box.map50), map50_95=float(m.box.map),
                precision=float(m.box.mp), recall=float(m.box.mr), inference_ms=float(m.speed['inference']))


def main():
    results={}
    for size in (768,960,1280):
        results[size]={'external_val':evaluate(DATA,size,'val',f'{size}_external_val'),
                       'original_val':evaluate(OLD,size,'val',f'{size}_original_val')}
        print('SIZE',size,results[size],flush=True)
    scores={s:(v['external_val']['map50_95']+v['original_val']['map50_95'])/2 for s,v in results.items()}
    best=max(scores.values())
    selected=min(size for size,score in scores.items() if score >= best-.005)
    report={'selected_imgsz':selected,'validation':results,'scores':scores}
    report['external_test']=evaluate(DATA,selected,'test','selected_external_test')
    report['original_test']=evaluate(OLD,selected,'test','selected_original_test')
    (OUT/'resolution_results.json').write_text(json.dumps(report,indent=2))
    if selected != 768:
        report['tracking_replay']=replay(MODEL,ROOT/'HydroBots/videos/original',OUT/f'tracking_{selected}',imgsz=selected)
        (OUT/'resolution_results.json').write_text(json.dumps(report,indent=2))
    print('RESOLUTION FINAL',json.dumps(report),flush=True)


if __name__=='__main__':
    main()
