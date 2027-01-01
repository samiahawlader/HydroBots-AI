"""Verify and compare the full matched V9, V11 and adaptive V11 FloW replays."""
import argparse
import csv
import json
from pathlib import Path


METRICS = ('detection_frames', 'observed_target_frames', 'confirmed_target_frames',
           'longest_observed_run', 'secondary_inference_frames', 'motion_commands')


def load(root, name):
    data = json.loads((root / name / 'aggregate.json').read_text())
    entries = {clip['video']: clip for clip in data['clips']}
    assert len(entries) == len(data['clips']) == 70
    assert sum(clip['frames'] for clip in entries.values()) == 7704
    return entries


def verify_frames(root, clip, policy):
    filename = root / 'flow70_v11_adaptive' / Path(clip['video']).stem / f'{policy}_frames.csv'
    with filename.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == clip['frames']
    assert [int(row['frame']) for row in rows] == list(range(len(rows)))
    counts = {'detection_frames': sum(int(row['detection_count']) > 0 for row in rows),
              'observed_target_frames': sum(int(row['observed']) for row in rows),
              'confirmed_target_frames': sum(int(row['confirmed']) for row in rows),
              'secondary_inference_frames': sum(int(row['secondary_called']) for row in rows),
              'motion_commands': sum(int(row['motion_commands']) for row in rows)}
    assert counts['motion_commands'] == 0
    for metric, value in counts.items():
        assert value == clip[policy][metric], (clip['video'], policy, metric)
    if policy == 'adaptive960':
        calls = [int(row['secondary_called']) for row in rows]
        assert all(sum(calls[index:index+15]) <= 3 for index in range(len(calls)))


def total(clips, policy):
    values = {field: sum(clip[policy].get(field, 0) for clip in clips.values()) for field in METRICS}
    values['videos_with_confirmed_target'] = sum(clip[policy]['confirmed_target_frames'] > 0 for clip in clips.values())
    values['secondary_rate'] = values['secondary_inference_frames'] / 7704
    return values


def compare(root):
    v9 = load(root, 'flow70_v9')
    old = load(root, 'flow70_v11_hybrid')
    new = load(root, 'flow70_v11_adaptive')
    assert set(v9) == set(old) == set(new)
    discrepancies = []
    per_clip = []
    for name in sorted(new):
        a, b, c = v9[name], old[name], new[name]
        for field in ('frames', 'expected_frames', 'source_crc32', 'source_bytes'):
            assert a[field] == b[field] == c[field], (name, field)
        for policy in ('budget15', 'budget8', 'adaptive960'):
            verify_frames(root, c, policy)
        for policy in ('budget15', 'budget8'):
            for field in METRICS:
                if b[policy][field] != c[policy][field]:
                    discrepancies.append(dict(video=name, policy=policy, field=field,
                                              original=b[policy][field], rerun=c[policy][field]))
        per_clip.append(dict(video=name, frames=c['frames'], source_crc32=c['source_crc32'],
                             source_bytes=c['source_bytes'], v9=a['baseline'], original_v11=c['budget15'],
                             aggressive_v11=c['budget8'], adaptive_v11=c['adaptive960']))
    totals = {'v9':total(v9, 'baseline'), 'original_v11':total(new, 'budget15'),
              'aggressive_v11':total(new, 'budget8'), 'adaptive_v11':total(new, 'adaptive960')}
    comparisons = {}
    for reference in ('v9','original_v11','aggressive_v11'):
        gained = [row['video'] for row in per_clip if row['adaptive_v11']['confirmed_target_frames'] and not row[reference]['confirmed_target_frames']]
        lost = [row['video'] for row in per_clip if row[reference]['confirmed_target_frames'] and not row['adaptive_v11']['confirmed_target_frames']]
        comparisons[reference] = dict(gained_videos=gained, lost_videos=lost,
                                      delta_confirmed_frames=totals['adaptive_v11']['confirmed_target_frames']-totals[reference]['confirmed_target_frames'],
                                      delta_observed_frames=totals['adaptive_v11']['observed_target_frames']-totals[reference]['observed_target_frames'],
                                      delta_secondary_calls=totals['adaptive_v11']['secondary_inference_frames']-totals[reference]['secondary_inference_frames'])
    return dict(matched_videos=70, decoded_frames=7704, original_hybrid_rerun_discrepancies=discrepancies,
                totals=totals, comparisons=comparisons, clips=per_clip)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True, help='Folder containing the three replay result directories')
    args = parser.parse_args()
    result = compare(args.root)
    dest = args.root / 'flow70_v11_adaptive' / 'matched_comparison.json'
    dest.write_text(json.dumps(result, indent=2))
    print(json.dumps({key:value for key,value in result.items() if key not in ('clips','original_hybrid_rerun_discrepancies')}, indent=2))
    print('Original-policy metric discrepancies:', len(result['original_hybrid_rerun_discrepancies']))


if __name__ == '__main__':
    main()
