"""Generate a local pairing dashboard without remote requests."""

import csv
import json
import os
from pathlib import Path

base = Path(os.environ.get("F", Path(__file__).resolve().parent))


def read(f):
    with (base / (f + ".csv")).open(encoding="utf8", newline="") as h:
        return list(csv.DictReader(h))


def pick(row, keys):
    return {k: row[k] for k in keys.split()}


def build():
    shared = "task version gate ids_ssim ids_rgb_mae ids_f5 ids_f10 ids_f20 ssim z10 z20 tcp_mm obj_hit50 obj_ade_mm same"
    cases = [
        pick(
            r,
            shared
            + " case truth sim paired rotation_deg drift_mm overlap_mm obj_n problem",
        )
        for r in read("cases")
    ]
    summary = [
        pick(
            r,
            shared
            + " active_windows observed_windows observed_episodes obj_static obj_lag obj_visible",
        )
        for r in read("summary")
    ]
    sem = [r for r in read("semantics/semantic_summary") if r["scope"] == "paired"]
    ci = read("paired_ci")
    data = json.dumps(
        dict(cases=cases, summary=summary, sem=sem, ci=ci), ensure_ascii=False
    ).replace("</", "<\\/")
    page = Path(__file__).with_name("template.html").read_text(encoding="utf8")
    (base / "index.html").write_text(page.replace("/*DATA*/", data), encoding="utf8")


if __name__ == "__main__":
    build()
