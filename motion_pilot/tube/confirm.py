from measure import *
import csv

c = "P063"
t = "shiguan"
with open("association.csv") as f:
    rows = [
        r
        for r in csv.DictReader(f)
        if r["case"] == c
        and r["new_ref"] == "1"
        and r["method"] == "id_continuity"
        and r["active"] == "1"
    ]
sel = {int(r["video_frame"]) for r in rows}
p = Path(t) / "val" / c
n = J(E / "results/streams" / t / c / CAM / "verified.json")["n"]
files = [
    (DATA / "raw" / p / "base_0_rgb.mp4", "rgb24"),
    (DATA / "masks" / p / "base_0_masks.mkv", "gray"),
]
sources = [source(path, sel, n, fmt) for path, fmt in files]
tiles = []
for r, (a, b) in zip(rows, zip(*sources, strict=True), strict=True):
    assert a[0] == b[0] == int(r["video_frame"])
    rgb = a[1][:, :, ::-1].copy()
    m = (b[1] == int(r["sam_id"])).astype("u1")
    y, x = np.nonzero(m)
    u = int(x.mean())
    v = int(y.mean())
    cv2.drawContours(
        rgb,
        cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        -1,
        (40, 240, 255),
        1,
    )
    patch = rgb[v - 90 : v + 90, u - 95 : u + 95].copy()
    cv2.putText(patch, r["i"], (5, 23), 0, 0.60, (244, 255, 255), 2)
    tiles.append(patch)
cv2.imwrite(
    "P063_added.jpg",
    np.vstack([np.hstack(tiles[l : l + 5]) for l in range(0, len(tiles), 5)]),
)
