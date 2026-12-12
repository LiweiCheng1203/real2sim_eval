from quality import read, root
from collections import defaultdict
from pathlib import Path
import json


def build():
    rows = defaultdict(dict)
    for r in read("windows.csv"):
        if r["mode"] in ("old", "strict", "head"):
            key = "/".join((r["task"], r["case"], r["object"]))
            rows[key][r["mode"]] = {
                k: r[k]
                for k in [
                    "ref",
                    "n",
                    "truth",
                    "late",
                    "late_n",
                    "eligible",
                    "V1_hit50",
                    "MJ_hit50",
                ]
            }
    for r in read("trajectories.csv"):
        if r["mode"] != "strict":
            continue
        key = "/".join((r["task"], r["case"], r["object"]))
        rows[key].setdefault("trace", []).append(
            [
                r["i"],
                r["elapsed_s"],
                int(r["old_valid"]),
                int(r["head_valid"]),
                {"missing": 0, "head": 1, "wrist": 2}[r["source"]],
                *[
                    round(float(r[k]), 1) if r[k] else None
                    for k in ["real_mm", "V1_mm", "MJ_mm"]
                ],
            ]
        )
    for k, r in rows.items():
        t, c, o = k.split("/")
        images = []
        if t == "align":
            images = [
                (
                    "主相机复核 · 续接后，跨视角筛查前",
                    "align/review/" + c + "_" + o[0].upper() + ".jpg",
                ),
                (
                    "对应腕部 · 12 个时刻",
                    ("wrist/" if o == "right" else "wrist_left/") + c + ".jpg",
                ),
            ]
        elif t == "grind_solid" and o == "mortar":
            images = [("真机研钵 · 青色为其他实例", "grind/" + c + "_sample.jpg")]
        elif t == "shiguan":
            images = [("试管 · 真机主视角", "tube/" + c + "_0.jpg")]
        r["imgs"] = [[a, b] for a, b in images if (root / b).exists()]
    assert len(rows) == 91
    s = Path(__file__).with_name("page.html").read_text()
    (root / "index.html").write_text(
        s.replace(
            "/*DATA*/", json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
        )
    )


if __name__ == "__main__":
    build()
