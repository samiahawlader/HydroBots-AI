"""Sequential disarmed CPU proxy benchmark for both search-assistance budgets."""
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform

import torch


def main():
    module = 'hydrobots_pi_hybrid_dryrun' if Path('hydrobots_pi_hybrid_dryrun.py').exists() else 'hydrobots_pi_camera_dryrun'
    run = importlib.import_module(module).run
    root = Path('HydroBots').resolve()
    output = root/'experiments/flow70_v11_hybrid/deployment_isolated'
    output.mkdir(parents=True,exist_ok=True)
    source = root/'videos/original/Sequence_85.avi'
    with source.open('rb') as stream: source_sha=hashlib.file_digest(stream,'sha256').hexdigest()
    primary=root/'experiments/potato_v9/selected_bottle_mango_v9.pt'
    secondary=root/'experiments/capacity_v10/yolo11s_candidate.pt'
    first_ncnn=primary.with_name('selected_bottle_mango_v9_ncnn_model')
    second_ncnn=root/'experiments/flow70_v10s/deployment/yolo11s_ncnn_model'
    assert primary.is_file() and secondary.is_file() and first_ncnn.is_dir() and second_ncnn.is_dir()
    quota=Path('/sys/fs/cgroup/cpu.max')
    summary={'machine':platform.machine(),'platform':platform.platform(),'cpu_affinity_count':len(os.sched_getaffinity(0)),
             'cpu_quota':quota.read_text().strip() if quota.is_file() else None,'source_sha256':source_sha,
             'note':'Sequential CPU-only MangoLab x86_64 software proxy; Raspberry Pi hardware testing pending.', 'models':{}}
    for backend,p,s in [('pytorch',primary,secondary),('ncnn',first_ncnn,second_ncnn)]:
        for policy,gap in [('v9',None),('budget15',15),('budget8',8)]:
            name=f'{backend}_{policy}'
            dest=output/name
            torch.set_num_threads(2)
            result=run(p,dest,source=source,imgsz=960,limit=129,device='cpu',
                       secondary_model_path=s if gap else None,gap_frames=gap or 15)
            with (dest/'camera_dryrun_frames.csv').open(newline='') as stream: rows=list(csv.DictReader(stream))
            assert len(rows)==129 and result['frames']==129 and result['motion_frames']==0
            assert all(float(r['left'])==float(r['right'])==0 for r in rows)
            result['secondary_inference_frames']=result.get('secondary_inference_frames',0)
            result['measured_torch_threads']=torch.get_num_threads()
            summary['models'][name]=result
            (output/'comparison.json').write_text(json.dumps(summary,indent=2))
            print('BENCH',name,result['approximate_fps'],result['confirmed_frames'],result['secondary_inference_frames'],flush=True)
    print('ISOLATED_HYBRID_BENCH_COMPLETE',flush=True)

if __name__=='__main__':main()
