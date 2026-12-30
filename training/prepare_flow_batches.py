"""Create one source-verified FloW upload batch at a time from original ZIPs."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=0, help='Zero lists the transfer plan')
    parser.add_argument('--max-mib', type=int, default=175)
    args = parser.parse_args()
    with args.inventory.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row['bytes'] = int(row['bytes'])
    assert len(rows) == len({row['clip'] for row in rows}) == 70
    batches = []
    for row in sorted(rows, key=lambda item: item['bytes'], reverse=True):
        target = next((batch for batch in batches if sum(item['bytes'] for item in batch) + row['bytes'] <= args.max_mib * 1024**2), None)
        if target is None:
            target = []
            batches.append(target)
        target.append(row)
    if not args.batch:
        for index, batch in enumerate(batches, 1):
            print(index, len(batch), sum(row['bytes'] for row in batch), ', '.join(row['clip'] for row in batch))
        return
    if args.batch < 1 or args.batch > len(batches):
        parser.error(f'Batch must be 1–{len(batches)}')
    batch = batches[args.batch - 1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, 'x', compression=zipfile.ZIP_STORED) as destination:
        for record in batch:
            with zipfile.ZipFile(args.archives / record['archive']) as original:
                info = original.getinfo(record['member'])
                if info.file_size != record['bytes'] or f'{info.CRC:08x}' != record['crc32']:
                    raise RuntimeError(f'Original source does not match inventory: {record["clip"]}')
                with original.open(info) as source, destination.open(record['clip'], 'w') as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
        destination.writestr('batch_manifest.json', json.dumps({'items': batch}, indent=2))
    with zipfile.ZipFile(args.output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Transfer batch CRC check failed')
    print(f'Prepared {len(batch)} verified recordings in {args.output}')


if __name__ == '__main__':
    main()
