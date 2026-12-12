"""Read real jaw aperture (minimum of the live value and latest command), synchronised to the existing exposures."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pickle
import numpy as np
from measure import F, DATA, sha

OUT = Path(__file__).resolve().parent


def extract(f):
    t, c = f.parent.name, f.stem
    p = DATA / "raw" / t / "val" / c
    z = np.load(f)
    with (p / "robot_state_dict.pkl").open("rb") as h:
        obs = pickle.load(h)
    a = p / "action_traces.pkl"
    assert sha(a) == str(z["action"])
    with a.open("rb") as h:
        actions = pickle.load(h)
    at = np.array([x["metadata"]["wall_time_ns"] for x in actions], np.int64)
    tm = z["ts"] * 1000000
    k = np.searchsorted(at, tm, "right") - 1
    grip = np.array([x["action"] for x in actions], float)[k.clip(min=0)][:, [6, 13]]
    for q, side in enumerate(["left", "right"]):
        state = obs[side]
        y = np.interp(
            (tm - tm[0]) / 1e9,
            (np.array(state["timestamps"], np.int64) * 1000000 - tm[0]) / 1e9,
            np.array(state["joint"])[:, 6],
        )
        grip[:, q] = np.minimum(y, grip[:, q])
    grip[k < 0] = np.inf
    assert np.array_equal(grip < 0.075, z["active"])
    return t + "_" + c, grip


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        res = dict(pool.map(extract, sorted((F / "samples").glob("*/*.npz"))))
    assert len(res) == 60
    np.savez_compressed(OUT / "grip.npz", **res)
