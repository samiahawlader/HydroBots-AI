"""Inventory or replay the original FloW ZIPs one video at a time.

The source videos are unlabelled. Replay summaries measure detector/tracker
coverage, not accuracy or physical collection. Motion remains disarmed.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile


def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_fingerprint(path):
    if path.is_file(): return sha256(path)
    digest=hashlib.sha256()
    for p in sorted(path.rglob('*')):
        if p.is_file():
            digest.update(str(p.relative_to(path)).replace('\\','/').encode())
            digest.update(sha256(p).encode())
    return digest.hexdigest()


def inventory(archives):
    rows=[]
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            for info in sorted(z.infolist(),key=lambda entry:entry.filename):
                if not info.is_dir() and PurePosixPath(info.filename).suffix.lower()=='.avi':
                    rows.append(dict(archive=archive.name,member=info.filename,clip=PurePosixPath(info.filename).name,
                                     bytes=info.file_size,crc32=f'{info.CRC:08x}'))
    return rows


def write_csv(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(archives,model,output,imgsz,device):
    from hydrobots_autonomy_v5 import replay
    output.mkdir(parents=True,exist_ok=True)
    catalog=inventory(archives)
    write_csv(output/'video_inventory.csv',catalog)
    identity=dict(imgsz=imgsz,model_sha256=model_fingerprint(model),
                  archives={a.name:sha256(a) for a in archives})
    config_path=output/'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=identity:
        raise RuntimeError('Existing replay has different input data/model. Use another output directory.')
    config_path.write_text(json.dumps(identity,indent=2))
    lookup={a.name:a for a in archives}
    summaries=[];errors=[]
    for ordinal,item in enumerate(catalog,1):
        run_dir=output/f'{ordinal:03d}_{Path(item["clip"]).stem}'
        run_dir.mkdir(exist_ok=True)
        marker=run_dir/'replay_summary.json'
        try:
            if marker.exists():
                summary=json.loads(marker.read_text())[0]
            else:
                with tempfile.TemporaryDirectory(prefix='hydrobots-flow-') as temp:
                    destination=Path(temp)/(Path(item['clip']).stem+'.avi')
                    with zipfile.ZipFile(lookup[item['archive']]) as z, z.open(item['member']) as source, destination.open('wb') as sink:
                        shutil.copyfileobj(source,sink,1024*1024)
                    summary=replay(model,Path(temp),run_dir,device=device,imgsz=imgsz)[0]
            summaries.append({**item,**summary})
            print(f'{ordinal}/{len(catalog)} {item["clip"]}: {summary["confirmed_target_frames"]} confirmed frames',flush=True)
        except Exception as exc:
            errors.append({**item,'error':str(exc)})
            print(f'FAILED {item["clip"]}: {exc}',flush=True)
        (output/'batch_summary.json').write_text(json.dumps(dict(total=len(catalog),completed=len(summaries),results=summaries,errors=errors),indent=2))
    write_csv(output/'batch_replay_results.csv',summaries)
    return not errors


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archives',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path)
    p.add_argument('--imgsz',type=int,default=960)
    p.add_argument('--device',default='0')
    p.add_argument('--list-only',action='store_true')
    a=p.parse_args()
    if len({x.name for x in a.archives})!=len(a.archives):p.error('archive filenames must be unique')
    if a.list_only:
        items=inventory(a.archives);write_csv(a.output/'video_inventory.csv',items);print(f'{len(items)} AVI clips inventoried')
    else:
        if a.model is None:p.error('--model is required for replay')
        raise SystemExit(0 if run(a.archives,a.model,a.output,a.imgsz,a.device) else 1)
