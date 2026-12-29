"""Resumable, bounded download of the official PoTATO archive for MangoLab."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

import requests

URL='https://zenodo.org/records/17117218/files/potato.tgz?download=1'
SIZE=16084835869
MD5='0d02d1695160025bc39caa088acd728a'
CHUNK=64*1024*1024


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    args.directory.mkdir(parents=True,exist_ok=True)
    archive=args.directory/'potato.tgz'
    state=args.directory/'download_state.json'
    if state.exists():
        saved=json.loads(state.read_text())
        if saved['size']!=SIZE or saved['md5']!=MD5: raise RuntimeError('Unexpected archive identity')
        complete=set(saved['complete'])
    else:
        prefix=archive.stat().st_size if archive.exists() else 0
        if prefix>SIZE: raise RuntimeError('Archive exceeds publisher size')
        complete=set(range(prefix//CHUNK))
    count=(SIZE+CHUNK-1)//CHUNK
    fd=os.open(archive,os.O_RDWR|os.O_CREAT,0o644)
    os.ftruncate(fd,SIZE)
    def save():
        tmp=state.with_suffix('.tmp')
        tmp.write_text(json.dumps({'size':SIZE,'md5':MD5,'complete':sorted(complete)}))
        tmp.replace(state)
    save()
    def transfer(index):
        start=index*CHUNK
        end=min(SIZE,start+CHUNK)-1
        for attempt in range(4):
            try:
                with requests.get(URL,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(25,60)) as response:
                    response.raise_for_status()
                    if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{SIZE}':
                        raise RuntimeError(f'Unexpected range response {response.status_code}')
                    offset=start
                    for block in response.iter_content(1024*1024):
                        if not block:continue
                        if offset+len(block)>end+1:raise RuntimeError('Range exceeds expected length')
                        written=os.pwrite(fd,block,offset)
                        if written!=len(block):raise IOError('Short file write')
                        offset+=written
                    if offset!=end+1:raise IOError('Incomplete range')
                return index
            except (requests.RequestException, OSError, RuntimeError) as exc:
                if attempt==3: raise RuntimeError(f'Range {index} failed') from exc
                time.sleep(3*(attempt+1))
        raise RuntimeError('Unexpected retry state')
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            work={pool.submit(transfer,i):i for i in range(count) if i not in complete}
            for future in as_completed(work):
                complete.add(future.result())
                save()
                print(f'Completed {len(complete)}/{count} chunks ({100*len(complete)/count:.1f}%)',flush=True)
        os.fsync(fd)
    finally:
        os.close(fd)
    digest=hashlib.md5()
    with archive.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    if digest.hexdigest()!=MD5:raise RuntimeError('Publisher checksum mismatch')
    (args.directory/'verified.json').write_text(json.dumps({'bytes':SIZE,'md5':MD5,'url':URL},indent=2))
    print('POTATO_DOWNLOAD_VERIFIED',flush=True)


if __name__=='__main__':main()
