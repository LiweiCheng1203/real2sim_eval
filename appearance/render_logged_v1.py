"""Camera-only overrides in the original three native viewers. Original traces never modified."""

import sys
import os
import numpy as np
from v1_common import E, O, Wrist, lens_at


def align(c):
    sys.path.insert(0, str(E / "adapters/v1_align"))
    import host

    host.HERE = E / "appearance"
    rows, merged, audit = host.released()
    host.process(rows[c], merged, audit, int(os.getenv("GPU", "1")), True)


def tube(c):
    sys.path.insert(0, str(E / "adapters/v1_shiguan"))
    import inspect_frozen as f

    def read(ctx, reader, row, refs, prov, smoke):
        track = ctx["track"]
        g = reader.gpu
        basis = g.basis
        selected = None
        count = 0

        def override(scene, lens, visual, poses):
            nonlocal count
            if selected is not None:
                assert g.camera_ids[id(lens.k)] == view
                lens = lens_at(lens, selected)
                count += 1
            return basis(scene, lens, visual, poses)

        g.basis = override
        for k in (1, 2):
            w = Wrist("shiguan", c, k)
            view = w.cam[:-2]
            per = ctx["per_view_union"][view]
            for i, j in enumerate(w.ix):
                assert (
                    abs(ctx["camdata"][view]["epoch_ms"][j] * 1e6 - float(w.ns[i]))
                    < 1000
                )
                for new in (False, True):
                    selected = w.poses[i] if new else None
                    reader.current.clear()
                    (frame,) = track.rgb(int(per[j]), views=[view])
                    rgb = frame[:, :, ::-1]
                    z, _ = reader.current[view]
                    (w.add if new else w.test)(i, rgb, z)
            w.save()
        assert count == 8

    f.analyze = read
    sys.argv = ["inspect_frozen.py", c, "--smoke", "1"]
    f.main()


def grind(c):
    sys.path.insert(0, str(E / "adapters/v1_grind"))
    import diagnostic as f

    def render(engine, output, clocks, indices, fps, t_grid=None, *, p, probe):
        backend = engine.base._v2_backend
        render_fn = backend.render

        def refilm(M_all, M_cam, light_cam, parcels, policy_size):
            if selected is not None:
                old = np.eye(4)
                old[:3] = M_cam[k].reshape(3, 4)
                change = np.linalg.inv(selected) @ np.linalg.inv(old)
                u = M_all[k].reshape(-1, 3, 4)
                u[:] = change[:3, :3] @ u
                u[:, :, 3] += change[:3, 3]
                M_cam[k] = np.linalg.inv(selected)[:3].reshape(12)
                light_cam[k] = change[:3, :3] @ light_cam[k]
            return render_fn(M_all, M_cam, light_cam, parcels, policy_size)

        backend.render = refilm
        # In chronological order to keep native powder animation causal.
        wrists = {k: Wrist("grind_solid", c, k) for k in (1, 2)}
        schedule = sorted(
            (float(np.clip(clocks[k][j], engine.times[0], engine.times[-1])), k, i)
            for k, w in wrists.items()
            for i, j in enumerate(w.ix)
        )
        from pairing import poses_at

        order = engine.render.__func__.__globals__["POSE_ORDER"]
        for t, k, i in schedule:
            w = wrists[k]
            q = np.array(
                [np.interp(t, engine.times, x) for x in engine.data["q14"].T], dtype="f"
            )
            wr = poses_at(engine.times, engine.data["hand_terminal"], t).astype("f")
            hand = poses_at(engine.times, engine.data["finger_body"], t).astype("f")
            obj = poses_at(engine.times, engine.data["objects"], t)[
                [engine.names.index(n) for n in order], :
            ].astype("f")
            assert engine.powder_gap_starts_s is None
            powder = engine.positions_at(t)
            for new in (False, True):
                selected = w.poses[i] if new else None
                backend.order = [k]
                backend.compare = False
                img, _ = engine.base.render_batch(
                    q[None], wr[None], hand[None], obj[None], powder
                )
                rgb = img[0, k].cpu().numpy()
                z = backend.native_z[k].cpu().numpy()
                (w.add if new else w.test)(i, rgb, z)
        for w in wrists.values():
            w.save()
        return [0, 4, 4]

    f.render_stream = render
    sys.argv = ["diagnostic.py", "--probe", str(O / "diagnostic"), c]
    f.main()


if __name__ == "__main__":
    {"align": align, "grind_solid": grind, "shiguan": tube}[sys.argv[1]](sys.argv[2])
