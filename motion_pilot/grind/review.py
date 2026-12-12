"""Check all recovered masks against actual base images. Run on pro5000 from framework PYTHONPATH."""

from pathlib import Path
import numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
from measure import DATA, source
from evaluate import BASE

CASES = ("G104", "G116", "G148", "G183")


def job(case):
    z = dict(np.load(BASE / f"samples/grind_solid/{case}.npz"))
    d = Path("grind_solid/val") / case
    rp = DATA / "raw" / d / "base_0_rgb.mp4"
    mp = DATA / "masks" / d / "base_0_masks.mkv"
    ix = z["ix"]
    lut = {n: i for i, n in enumerate(ix)}
    ids = z["ids"][z["prompts"] == "white bowl"]
    frames = []
    nos = []
    for (a, r), (b, m) in zip(
        source(rp, set(ix), ix[-1] + 1, "rgb24"),
        source(mp, set(ix), ix[-1] + 1, "gray"),
        strict=True,
    ):
        assert a == b
        i = lut[a]
        if not (i == 0 or z["active"][i, 1]):
            continue
        v = cv2.cvtColor(r, cv2.COLOR_RGB2BGR)
        for id_ in ids:
            mm = (m == id_).astype("u1")
            yy, xx = np.nonzero(mm)
            if not len(xx):
                continue
            color = (
                (0, 230, 0)
                if id_ == 3
                else (0, 165, 255)
                if id_ == 4
                else (255, 255, 0)
            )
            contours, _ = cv2.findContours(
                mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(v, contours, -1, color, 1)
            cv2.putText(
                v,
                str(id_),
                (int(xx.mean()) + 4, int(yy.mean()) - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                3,
            )
            cv2.putText(
                v,
                str(id_),
                (int(xx.mean()) + 4, int(yy.mean()) - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
        v = v[105:310, 230:550].copy()
        cv2.rectangle(v, (0, 0), (95, 22), (0, 0, 0), -1)
        cv2.putText(
            v,
            case + " i" + str(i),
            (2, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        frames.append(v)
        nos.append(i)

    def save(frames, suffix, width=4):
        x = list(frames)
        while len(x) % width:
            x.append(np.zeros_like(x[0]))
        vv = np.vstack([np.hstack(x[k : k + width]) for k in range(0, len(x), width)])
        cv2.imwrite(case + "_" + suffix + ".jpg", vv, [cv2.IMWRITE_JPEG_QUALITY, 92])

    save(frames, "all", 6)
    subset = np.rint(np.linspace(0, len(frames) - 1, 8)).astype(int)
    save([frames[i] for i in subset], "sample")
    return case, len(frames)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        print(list(pool.map(job, CASES)))
