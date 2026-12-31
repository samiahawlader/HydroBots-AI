"""Matched, disarmed CPU deployment comparison after the GPU replay finishes."""
import hashlib
import json
import os
import platform
from pathlib import Path
import statistics
import csv
import math

import torch
from hydrobots_pi_camera_dryrun import run


def main():
    root = Path('HydroBots').resolve()
    result = root / 'experiments/flow70_v10s/deployment_isolated'
    result.mkdir(parents=True, exist_ok=True)
    v9 = root / 'experiments/potato_v9/selected_bottle_mango_v9.pt'
    small = root / 'experiments/capacity_v10/yolo11s_candidate.pt'
    models = {
        'v9_pytorch': v9,
        'yolo11s_pytorch': small,
        'v9_ncnn': v9.with_name('selected_bottle_mango_v9_ncnn_model'),
        'yolo11s_ncnn': root / 'experiments/flow70_v10s/deployment/yolo11s_ncnn_model',
    }
    source = root / 'videos/original/Sequence_85.avi'
    quota = Path('/sys/fs/cgroup/cpu.max')
    summary = {'platform':platform.platform(),'machine':platform.machine(),
               'cpu_affinity_count':len(os.sched_getaffinity(0)),
               'cgroup_cpu_max':quota.read_text().strip() if quota.is_file() else None,
               'source_sha256':hashlib.file_digest(source.open('rb'),'sha256').hexdigest(),
               'note':'Sequential disarmed CPU replay after GPU evaluation, MangoLab x86_64 proxy. Physical Raspberry Pi 5 testing pending.',
               'models': {}}
    for name, model in models.items():
        torch.set_num_threads(2)
        dest = result / name
        outcome = run(model, dest, source=source, imgsz=960, limit=129, device='cpu')
        with (dest / 'camera_dryrun_frames.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        times = [float(r['processing_ms']) for r in rows[1:]]
        outcome.update(p95_processing_ms=sorted(times)[math.ceil(.95*len(times))-1],
                       measured_torch_threads=torch.get_num_threads())
        assert outcome['frames'] == 129 and outcome['motion_frames'] == 0
        summary['models'][name] = outcome
        (result / 'comparison.json').write_text(json.dumps(summary,indent=2))
        print('ISOLATED_BENCH',name,json.dumps(outcome),flush=True)
    print('ISOLATED_BENCH_COMPLETE',flush=True)

if __name__ == '__main__':
    main()
