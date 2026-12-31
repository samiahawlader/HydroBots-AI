"""Run a source-matched FloW replay with the YOLO11s V10 candidate and Pi software bench."""
import argparse
import json
from pathlib import Path
import platform
import shutil
import tempfile
import time
import zipfile
import zlib

from mango_flow70_runner import batch_run, digest


def retained_batch(root, scratch, baseline):
    batch = scratch / 'retained.zip'
    records = {row['video']: row for row in baseline['clips']}
    items = []
    with zipfile.ZipFile(batch, 'w', compression=zipfile.ZIP_STORED) as target:
        for video in sorted((root / 'videos/original').glob('*.avi')):
            expected = records[video.name]
            checksum = 0
            with video.open('rb') as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    checksum = zlib.crc32(chunk, checksum)
            assert video.stat().st_size == expected['source_bytes']
            assert f'{checksum:08x}' == expected['source_crc32']
            items.append({'clip': video.name, 'bytes': expected['source_bytes'], 'crc32': expected['source_crc32']})
            target.write(video, video.name)
        target.writestr('batch_manifest.json', json.dumps({'items': items}))
    return batch


def compare(baseline, candidate, output):
    original = {r['video']: r for r in baseline['clips']}
    current = {r['video']: r for r in candidate['clips']}
    assert len(original) == 70 and set(original) == set(current)
    assert sum(r['frames'] for r in current.values()) == 7704
    for name, old in original.items():
        new = current[name]
        for key in ('source_crc32','source_bytes','frames','expected_frames'):
            assert old[key] == new[key], (name,key)
    comparisons = {}
    for policy in ('baseline','fallback'):
        totals = {}
        for key in ('detection_frames','observed_target_frames','confirmed_target_frames','motion_commands','videos_with_confirmed_target'):
            totals[key] = candidate['totals'][policy][key] - baseline['totals'][policy][key]
        comparisons[policy] = {'delta': totals,
            'new_confirmed_target_videos': [name for name in original if not original[name][policy]['confirmed_target_frames'] and current[name][policy]['confirmed_target_frames']],
            'lost_confirmed_target_videos': [name for name in original if original[name][policy]['confirmed_target_frames'] and not current[name][policy]['confirmed_target_frames']],
            'v9_longest_observed_runs_sum': sum(r[policy]['longest_observed_run'] for r in original.values()),
            'yolo11s_longest_observed_runs_sum': sum(r[policy]['longest_observed_run'] for r in current.values()),
            'v9_unique_observed_track_ids_sum': sum(r[policy]['unique_track_ids'] for r in original.values()),
            'yolo11s_unique_observed_track_ids_sum': sum(r[policy]['unique_track_ids'] for r in current.values())}
    result = {'matched_recordings':70, 'decoded_frames':7704, 'v9':baseline['totals'], 'yolo11s':candidate['totals'], 'comparison':comparisons}
    (output / 'matched_comparison.json').write_text(json.dumps(result,indent=2))
    return result


def deployment(root, output, small):
    import torch
    from ultralytics import YOLO
    from hydrobots_pi_camera_dryrun import run
    torch.set_num_threads(2)
    bench = output / 'deployment'
    bench.mkdir(exist_ok=True)
    v9 = root / 'experiments/potato_v9/selected_bottle_mango_v9.pt'
    ncnn_v9 = v9.with_name('selected_bottle_mango_v9_ncnn_model')
    video = root / 'videos/original/Sequence_85.avi'
    export = bench / 'yolo11s_ncnn_model'
    if not export.exists():
        exported = Path(YOLO(str(small)).export(format='ncnn', imgsz=960, half=False, device='cpu'))
        shutil.move(str(exported),str(export))
    summary = {'platform':platform.platform(), 'machine':platform.machine(), 'torch_threads':torch.get_num_threads(),
               'note':'MangoLab x86 CPU software proxy, disarmed; actual Raspberry Pi 5 timing and physical hardware tests pending.', 'models':{}}
    for name, weights in (('v9_pytorch', v9), ('yolo11s_pytorch', small), ('v9_ncnn', ncnn_v9), ('yolo11s_ncnn', export)):
        destination = bench / name
        marker = destination / 'camera_dryrun_summary.json'
        if marker.exists():
            result = json.loads(marker.read_text())
        else:
            result = run(weights, destination, source=video, imgsz=960, limit=129, device='cpu')
        assert result['frames'] == 129 and result['motion_frames'] == 0
        summary['models'][name] = result
        (bench / 'deployment_comparison.json').write_text(json.dumps(summary,indent=2))
        print('BENCH',name,json.dumps(result),flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('HydroBots'))
    p.add_argument('--scratch', type=Path, default=Path.home() / 'hydrobots_flow_v10')
    p.add_argument('--mode', choices=['replay','deployment'], default='replay')
    args = p.parse_args()
    root = args.root.resolve()
    output = root / 'experiments/flow70_v10s'
    output.mkdir(parents=True, exist_ok=True)
    scratch = args.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    weights = root / 'experiments/capacity_v10/yolo11s_candidate.pt'
    assert digest(weights) == 'e0851447ec77d171a04a3745b18953f22d785746e92fc882c7bf691189fb58d7'
    if args.mode == 'deployment':
        deployment(root, output, weights)
        return
    baseline = json.loads((root / 'experiments/flow70_v9/aggregate.json').read_text())
    batch = retained_batch(root, scratch, baseline)
    batch_run(weights, batch, output, '0', scratch)
    batch.unlink()
    while True:
        completed = len(list(output.glob('Sequence_*/summary.json')))
        if completed == 70:
            result = compare(baseline,json.loads((output/'aggregate.json').read_text()),output)
            print('FLOW70_V10_COMPLETE',json.dumps(result),flush=True)
            break
        for batch in sorted(Path('.').glob('flow_v10_batch*.zip')):
            try:
                with zipfile.ZipFile(batch) as archive:
                    items = json.loads(archive.read('batch_manifest.json'))['items']
                    assert items and archive.testzip() is None
            except (ValueError,OSError,KeyError,zipfile.BadZipFile,AssertionError):
                continue
            print('PROCESSING', batch.name,flush=True)
            batch_run(weights,batch,output,'0',scratch)
            batch.unlink()
            print('FINISHED',batch.name,flush=True)
        time.sleep(3)


if __name__ == '__main__':
    main()
