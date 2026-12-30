import argparse, hashlib, json, shutil, time
from pathlib import Path
import torch, yaml
from ultralytics import YOLO
from mango_potato_v8_recovery import evaluate, prepare
p=argparse.ArgumentParser(); p.add_argument('--scratch',type=Path,required=True); a=p.parse_args()
s=a.scratch.resolve(); r=Path('HydroBots').resolve(); o=r/'experiments/potato_v9'; o.mkdir(parents=True,exist_ok=True); w=s/'refinement'; w.mkdir(exist_ok=True)
b=r/'models/detection/selected_bottle_mango_v4.pt'; v=r/'experiments/potato_v8/potato_candidate.pt'; models={'v4':b,'v8':v}; prior=r/'dataset'
def save(path,value):
 t=path.with_suffix('.tmp'); t.write_text(json.dumps(value,indent=2)); t.replace(path)
for f in (.5,.7,.85,.95):
 name=f'blend_{int(f*100)}'; dest=w/(name+'.pt'); models[name]=dest
 if not dest.exists():
  original=YOLO(str(b)).model.float().state_dict(); candidate=YOLO(str(v)); current=candidate.model.float().state_dict(); assert original.keys()==current.keys(); candidate.model.load_state_dict({k:torch.lerp(original[k],x,f) if x.is_floating_point() else x for k,x in current.items()}); candidate.save(str(dest))
val={'natural':prior/'bottle_v3/natural_val.txt','external':prior/'bottle_v4/val.txt'}; report=o/'validation.json'; results=json.loads(report.read_text()) if report.exists() else {}
def measure(name,domains):
 scores=results.setdefault(name,{})
 for domain,listing in domains.items():
  if domain not in scores: scores[domain]=evaluate(models[name],listing,'0'); save(report,results)
for name in models: measure(name,val)
print('PRIOR_VALIDATION_COMPLETE',flush=True)
while not (s/'verified.json').exists(): time.sleep(30)
data=prepare(s); val['potato']=data/'val.txt'
for name in models: measure(name,val)
old=(prior/'bottle_v4/mixed_train.txt').read_text().splitlines(); new=(data/'train.txt').read_text().splitlines(); assert old and new
mixed=data/'v9_train.txt'; mixed.write_text('\n'.join(new+old*3)+'\n'); config=data/'v9.yaml'; config.write_text(yaml.safe_dump({'path':str(data),'train':str(mixed),'val':str(data/'val.txt'),'names':{0:'bottle'}})); replay=o/'replay_candidate.pt'
if not replay.exists():
 def persist(trainer):
  for source,target in ((trainer.last,o/'replay_last.pt'),(trainer.best,o/'replay_best.pt'),(trainer.csv,o/'training_results.csv')):
   if Path(source).exists():
    tmp=target.with_suffix('.tmp'); shutil.copy2(source,tmp); tmp.replace(target)
 model=YOLO(str(v)); model.add_callback('on_model_save',persist); model.train(data=str(config),epochs=4,imgsz=768,batch=8,workers=1,device='0',optimizer='AdamW',lr0=.00005,lrf=.1,warmup_epochs=.5,seed=91,mosaic=.1,close_mosaic=2,degrees=3,hsv_h=.015,hsv_s=.25,hsv_v=.3,fliplr=.5,flipud=0,cache=False,project=str(w),name='replay',exist_ok=True,save=True,plots=False); shutil.copy2(w/'replay/weights/best.pt',replay)
models['replay']=replay; measure('replay',val)
eligible=[name for name,scores in results.items() if all(scores[d]['map50_95']>=results['v4'][d]['map50_95']-.01 for d in ('natural','external'))]; selected=max(eligible,key=lambda name:sum(results[name][d]['map50_95'] for d in val)/len(val)); chosen=o/'selected_bottle_mango_v9.pt'; shutil.copy2(models[selected],chosen); selection={'selected':selected,'eligible':eligible,'validation':results,'sha256':hashlib.sha256(chosen.read_bytes()).hexdigest(),'selection_rule':'Maximum equal-weight validation mAP50-95, both prior domains within .01 of V4.'}; save(o/'selection.json',selection)
tests={'natural':prior/'bottle_v3/natural_test.txt','external':prior/'bottle_v4/test.txt','potato':data/'test.txt'}; held={}
for name in dict.fromkeys(('v4','v8',selected)):
 held[name]={domain:evaluate(models[name],listing,'0') for domain,listing in tests.items()}; save(o/'held_out_tests.json',held)
print('FINAL_V9',json.dumps(selection),flush=True)
