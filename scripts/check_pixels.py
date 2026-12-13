"""CPU spot check of RGB and instance measurements against the frozen GPU ledgers."""

import csv
import gzip
from contextlib import closing
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from eval_sink import CAMS, DATA, frames, loc, read_json
from metrics import Visual, calibration, objects, registered

ROOT = Path(__file__).resolve().parents[1] / "results/streams"
EXAMPLES = {"shiguan": "P010", "grind_solid": "G103", "align": "P001"}


def image(path, fmt):
    with av.open(str(path)) as f:
        frame = next(f.decode(video=0))
        if fmt != "rgb24" and frame.format.name != fmt:
            raise ValueError(f"Unexpected pixel format in {path}")
        return frame.to_ndarray(format=fmt)


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    visual = Visual(device="cpu")
    diffs = []
    for task, case in EXAMPLES.items():
        rel = Path(task) / "val" / case
        for cam in CAMS:
            root = ROOT / task / case / cam
            meta = read_json(root / "verified.json")
            rgb = image(DATA / "raw" / rel / f"{cam}_rgb.mp4", "rgb24")
            depth = registered(cam, image(DATA / "depth" / rel / f"{cam}_depth.mkv", "gray16le"))
            mask = image(DATA / "masks" / rel / f"{cam}_masks.mkv", "gray")
            lut = np.zeros(256, dtype=np.uint8)
            for k, label in meta["sam_labels"].items():
                if label != "robot arm":
                    lut[int(k)] = int(k)
            truth = cv2.LUT(mask, lut)
            for engine in ("v1", "mujoco"):
                with closing(frames(loc(engine, task, case, cam))) as stream:
                    sim, z, ids = next(stream)
                with gzip.open(root / (engine + ".csv.gz"), "rt", newline="") as f:
                    ref = next(csv.DictReader(f))
                if int(ref["frame"]) != 0:
                    raise ValueError(f"{root}: expected frame 0")
                pred = visual(torch.from_numpy(np.stack([rgb, sim])[None]))[0].numpy()
                gold = [float(ref[k]) for k in ("psnr_db", "ssim", "lpips_alex")]
                np.testing.assert_allclose(pred, gold, rtol=0, atol=2e-4, err_msg=str(root))
                diffs.append(abs(pred - gold))
                cap = max(map(int, meta["sim"][engine]["ids"]))
                counts, _, _ = objects(calibration(cam)[0], depth, z, truth, ids, cap)
                np.testing.assert_array_equal(
                    counts[:3], [float(ref[k]) for k in ("n_ref", "n_sim", "tp")]
                )
    print(
        f"{len(diffs)} first-frame pairs, exact instance counts. Max RGB deltas (PSNR/SSIM/LPIPS)",
        np.max(diffs, axis=0),
    )


if __name__ == "__main__":
    main()
