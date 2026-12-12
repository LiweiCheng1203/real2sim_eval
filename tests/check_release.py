"""Check the portable result bundle, including recalculation from per-frame ledgers."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def verify(folder):
    def read(name):
        with (folder / (name + '.csv')).open(newline='') as f:
            return list(csv.DictReader(f))

    keys = list(read('metrics_by_view')[0])[5:13]
    totals = defaultdict(int)
    episodes = defaultdict(list)
    digests = defaultdict(set)
    meta_paths = sorted(folder.glob("streams/*/*/*/verified.json"))
    assert len(meta_paths) == 180
    for path in meta_paths:
        m = json.loads(path.read_text())
        t, c, view = m['task'], m['case'], m['cam']
        assert path.parts[-4:-1] == (t, c, view)
        assert len(m['result_sha256']) == 4
        for name, expected in m['result_sha256'].items():
            assert hashlib.sha256((path.parent / name).read_bytes()).hexdigest() == expected, path
        for ver in ['v1', 'mujoco']:
            src = m['sim'][ver]['provenance']
            h = src.get('action_sha256', src.get('recorded_actions_sha256'))
            assert len(h) == 64
            digests[t, c].add(h)
            with gzip.open(path.parent / (ver + '.csv.gz'), 'rt') as f:
                frames = list(csv.DictReader(f))
            assert len(frames) == m['n'] > 0
            assert all(int(r['frame']) == i for i, r in enumerate(frames))
            totals[t, ver] += len(frames)
            for k in keys:
                episodes[t, c, ver, k].append(statistics.fmean(float(r[k]) for r in frames))
    assert len(digests) == 60 and all(len(s) == 1 for s in digests.values())
    assert len(set.union(*digests.values())) == 60
    for ver in ['v1', 'mujoco']:
        for t, n in [('shiguan', 63676), ('grind_solid', 33137), ('align', 67245)]:
            assert totals[t, ver] == n
    table = [r for r in read('metrics_by_view') if r['view'] == 'three_equal']
    assert len(table) == 6
    for r in table:
        for k in keys:
            batch = [obs for (t, c, v, name), obs in episodes.items()
                     if (t, v, name) == (r['task'], r['engine'], k)]
            assert len(batch) == 20 and all(len(obs) == 3 for obs in batch)
            mean = statistics.fmean(map(statistics.fmean, batch))
            assert math.isclose(mean, float(r[k]), abs_tol=1e-12)
    objects = read('physics_objects')
    assert len(objects) == 739 and len(read('physics_unstable')) == 19
    groups = read('physics_summary')
    assert len(groups) == 12
    for row in groups:
        subset = [r for r in objects if r['engine'] == row['engine'] and r['task'] == row['task']
                  and (row['group'] == 'dynamic' or r['shared'] == '1')]
        assert len(subset) == int(row['n'])
        stable = sum(float(r['displacement_mm']) < 10 and float(r['rotation_deg']) < 5 for r in subset)
        assert stable == int(row['stable'])
        by_case = defaultdict(list)
        for r in subset:
            by_case[r['case']].append(math.exp(-float(r['initial_penetration_mm'])))
        assert len(by_case) == 20
        score = statistics.fmean(map(statistics.fmean, by_case.values()))
        assert math.isclose(score, float(row['penetration_proxy']), abs_tol=1e-12)
    independent = json.loads((folder / 'independent_checks.json').read_text())
    assert len(independent) == 18 and all(r['csv_checked'] for r in independent)
    assert len(list((folder / 'examples').glob('*.jpg'))) == 27
    print('PASS: 60 action hashes, 360 streams, 328116 frames, 48 means, '
          '739 bodies, 12 groups, 18 reference checks and 27 example panels.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path, nargs='?', default=Path(__file__).resolve().parents[1] / 'results')
    verify(ap.parse_args().folder)
