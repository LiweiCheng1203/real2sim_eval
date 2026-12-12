"""Recompute all paired summaries, compare FK against native MuJoCo, bootstrap case differences."""

import mujoco as mj
from response import O, E, SIDES, csv, j, np, write, fk, json, Path, sha

tasks = ['shiguan', 'grind_solid', 'align']
metrics = ['tcp_mm', 'width_mm']
versions = ['V1', 'MuJoCo', 'command']


def fk_check(task, case):
    meta = j(E / 'results/streams' / task / case / 'base_0/verified.json')['sim']['mujoco']['provenance']
    p = Path(meta['source'])
    path = p / 'scene.xml'
    assert sha(path) == meta['xml_sha256']
    model = mj.MjModel.from_xml_path(str(path))
    d = mj.MjData(model)
    with np.load(p / 'trajectory.npz') as z:
        poses = z['qpos']
        q = poses[np.linspace(0, len(poses) - 1, 16).astype(int)]
    native = []
    for frame in q:
        d.qpos[:] = frame
        mj.mj_kinematics(model, d)
        native.append([d.body(side + '_eef_link').xpos.copy() for side in SIDES])
    native = np.array(native)
    pos = np.stack([fk(q[:, 8 * i:8 * i + 6], side) for i, side in enumerate(SIDES)], axis=1)
    maximum_mm = float(np.linalg.norm((pos - pos[:1]) - (native - native[:1]), axis=2).max() * 1000)
    return dict(case=case, max_mm=maximum_mm, poses=len(q))


def clock_sensitivity(task, case):
    # Keep t0 fixed. Compare the real sample i with both simulated samples i + k.
    arms = []
    with np.load(O / 'traces' / task / (case + '.npz')) as z:
        for side in SIDES:
            t = z[side + '_time']
            w = z[side + '_width']
            x = z[side + '_tcp']
            idx = np.flatnonzero(z[side + '_active'])
            idx = idx[(idx > 0) & (idx < len(t) - 1)]
            np.testing.assert_allclose(t[idx+1] - t[idx], 1/30, atol=1e-5, rtol=0)
            np.testing.assert_allclose(t[idx] - t[idx-1], 1/30, atol=1e-5, rtol=0)
            if not len(idx):
                continue
            shifts = []
            for k in [-1, 0, 1]:
                e = np.linalg.norm(x[idx + k, 1:3] - x[idx, :1], axis=2).mean(axis=0)
                g = np.abs(w[idx + k, 1:3] - w[idx, :1]).mean(axis=0)
                shifts.append(np.stack([e, g], axis=1))
            arms.append(np.stack(shifts))
    assert arms
    return np.mean(arms, axis=0)


def recompute(task, case):
    with np.load(O / 'traces' / task / (case + '.npz')) as z:
        parts = []
        missing = []
        n = 0
        for side in SIDES:
            t = z[side + '_time']
            w = z[side + '_width']
            x = z[side + '_tcp']
            ok = z[side + '_elapsed'] & ((z[side + '_real_open'] < 75) | (z[side + '_cmd_open'] < 75))
            assert np.array_equal(ok, z[side + '_active'])
            assert np.all(np.diff(t) > 0)
            assert np.all(x[0] == 0) and np.all(w[0] == 0)
            if not ok.any():
                missing.append(case + '/' + side)
                continue
            n += int(ok.sum())
            e = np.sqrt(((x[ok, 1:] - x[ok, :1]) ** 2).sum(axis=2))
            g = np.abs(w[ok, 1:] - w[ok, :1])
            parts.append(np.stack([e.mean(axis=0), g.mean(axis=0)], axis=1))
        assert parts
        return np.mean(parts, axis=0), missing, n


if __name__ == '__main__':
    seed = 20261212
    rng = np.random.default_rng(seed)
    boot = 20000
    cases = {(r['task'], r['case'], r['version']): r for r in csv.DictReader((O / 'phys_cases.csv').open())}
    summary = {(r['task'], r['version']): r for r in csv.DictReader((O / 'phys_summary.csv').open())}
    assert len(cases) == 180 and len(summary) == 9
    results = []
    timing = []
    verification = dict(seed=seed, bootstraps=boot, checks={})
    for t in tasks:
        names = sorted(set(c for task, c, _ in cases if t == task))
        assert len(names) == 20
        cross = fk_check(t, names[0])
        print(t, cross, flush=True)
        assert cross['max_mm'] < 0.01
        clock = np.mean([clock_sensitivity(t, c) for c in names], axis=0)
        for idx, k in enumerate([-1, 0, 1]):
            for i, metric in enumerate(metrics):
                a, b = clock[idx, :, i]
                timing.append(dict(task=t, metric=metric, n=len(names), shift_frames=k, shift_ms=k*1000/30,
                                   V1=a, MuJoCo=b, V1_minus_MJ=a-b))
        rows, ns, excluded = [], 0, []
        for c in names:
            measured, skip, n = recompute(t, c)
            rows.append(measured)
            excluded.extend(skip)
            ns += n
            ref = [[float(cases[t, c, v][k]) for k in metrics] for v in versions]
            np.testing.assert_allclose(ref, measured, rtol=0, atol=1e-8)
        checks = dict(fk=cross, cases=len(names), arms_active=len(names) * 2 - len(excluded),
                      samples_active=ns, no_active_arm=excluded)
        verification['checks'][t] = checks
        y = np.stack(rows)
        ref = [[float(summary[t, v][k]) for k in metrics] for v in versions]
        np.testing.assert_allclose(ref, y.mean(axis=0), rtol=0, atol=1e-8)
        indices = rng.integers(0, len(names), (boot, len(names)))
        for i, k in enumerate(metrics):
            delta = y[:, 0, i] - y[:, 1, i]
            low, high = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
            results.append(dict(task=t, metric=k, n=len(names), V1=y[:, 0, i].mean(),
                                MuJoCo=y[:, 1, i].mean(), command=y[:, 2, i].mean(),
                                V1_minus_MJ=delta.mean(), ci025=low, ci975=high,
                                V1_wins=int(sum(delta < 0)), MJ_wins=int(sum(delta > 0)),
                                ties=int(sum(delta == 0))))
    print(verification)
    write('phys_verified.csv', results)
    write('timing.csv', timing)
    (O / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
