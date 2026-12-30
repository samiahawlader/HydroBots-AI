"""Compare matched full-frame FloW replay outputs by source CRC and frame count."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    previous = json.loads(args.baseline.read_text())
    current = json.loads(args.candidate.read_text())
    baseline = {row['video']: row for row in previous['clips']}
    candidate = {row['video']: row for row in current['clips']}
    if len(baseline) != 70 or set(baseline) != set(candidate):
        raise RuntimeError('Replay archives do not contain the same 70 recordings')
    if sum(row['frames'] for row in candidate.values()) != 7704:
        raise RuntimeError('Unexpected total decoded frame count')
    for name, original in baseline.items():
        updated = candidate[name]
        for key in ('source_crc32', 'source_bytes', 'frames', 'expected_frames'):
            if original[key] != updated[key]:
                raise RuntimeError(f'{name}: differing source identity or decoded length ({key})')
    comparisons = {}
    for policy in ('baseline', 'fallback'):
        new_locks = [name for name in baseline if not baseline[name][policy]['confirmed_target_frames'] and candidate[name][policy]['confirmed_target_frames']]
        lost_locks = [name for name in baseline if baseline[name][policy]['confirmed_target_frames'] and not candidate[name][policy]['confirmed_target_frames']]
        comparisons[policy] = {'new_confirmed_target_videos': new_locks, 'lost_confirmed_target_videos': lost_locks,
                               'delta_confirmed_target_frames': current['totals'][policy]['confirmed_target_frames'] - previous['totals'][policy]['confirmed_target_frames'],
                               'delta_confirmed_target_videos': current['totals'][policy]['videos_with_confirmed_target'] - previous['totals'][policy]['videos_with_confirmed_target']}
    report = {'matched_recordings': len(baseline), 'decoded_frames': 7704, 'v4': previous['totals'], 'v9': current['totals'], 'comparison': comparisons}
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
