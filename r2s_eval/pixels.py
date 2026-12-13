"""Visual measurements from synchronized arrays, with no camera or simulator SDK.

Each function returns fields for one row of the stream or task-region tables.
Only RGBMetrics needs torch, torchvision and torchmetrics.
"""

import numpy as np


def _rgb_pair(real, sim):
    a, b = np.asarray(real), np.asarray(sim)
    if a.shape != b.shape or not a.size or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("Expected matching H x W x 3 RGB images")
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("RGB images must be uint8")
    return a, b


class RGBMetrics:
    """Construct once, then evaluate one uint8 image pair per call."""

    def __init__(self, device="cpu"):
        from torchmetrics.functional.image.lpips import _NoTrainLpips

        self.device = device
        self.alex = _NoTrainLpips(net="alex").to(device).eval()

    def __call__(self, real_rgb, sim_rgb):
        import torch
        from torchmetrics.functional.image import (
            peak_signal_noise_ratio,
            structural_similarity_index_measure,
        )

        images = np.stack(_rgb_pair(real_rgb, sim_rgb))
        with torch.inference_mode():
            batch = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
            a, b = (batch.to(self.device, dtype=torch.float32) / 255).split(1)
            psnr = peak_signal_noise_ratio(a, b, data_range=1.0, dim=(1, 2, 3), reduction="none")
            ssim = structural_similarity_index_measure(a, b, data_range=1.0, reduction="none")
            lpips = self.alex(a, b, normalize=True)
        return {"psnr_db": psnr.item(), "ssim": ssim.item(), "lpips_alex": lpips.item()}


def instance_metrics(real_ids, sim_ids):
    """One-to-one IoU >= 0.5 on disjoint instance labels. Zero is background."""
    a, b = np.asarray(real_ids), np.asarray(sim_ids)
    if a.shape != b.shape or not a.size or a.ndim != 2:
        raise ValueError("Expected matching H x W instance maps")
    if any(x.dtype.kind not in "iu" or np.any(x < 0) for x in (a, b)):
        raise ValueError("Use nonnegative integer instance IDs")

    # Compact sparse labels independently, reserving index zero for background.
    def compact(labels):
        ids, inverse, counts = np.unique(labels.ravel(), return_inverse=True, return_counts=True)
        if ids[0] != 0:
            return inverse + 1, np.r_[0, counts]
        return inverse, counts

    x, ar = compact(a)
    y, bs = compact(b)
    shared = (x != 0) & (y != 0)
    codes, hits = np.unique(x[shared] * len(bs) + y[shared], return_counts=True)
    left, right = np.divmod(codes, len(bs))
    union = ar[left] + bs[right] - hits
    # With disjoint masks two qualifying edges can meet only at an exact half split.
    used_left, used_right = set(), set()
    for i in np.flatnonzero(2 * hits >= union):
        if left[i] not in used_left and right[i] not in used_right:
            used_left.add(left[i])
            used_right.add(right[i])
    nr, ns, tp = len(ar) - 1, len(bs) - 1, len(used_left)
    f1 = 2 * tp / (nr + ns) if nr + ns else float("nan")
    return {"n_ref": nr, "n_sim": ns, "tp": tp, "object_f1": f1}


def _box7(x):
    # Mirror including the boundary pixel. Use a summed-area table for 7 x 7 means.
    padded = np.pad(x, 3, mode="symmetric")
    s = np.pad(padded, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    return (s[7:, 7:] + s[:-7, :-7] - s[:-7, 7:] - s[7:, :-7]) / 49


def roi_metrics(real_rgb, sim_rgb, real_mask):
    """Average full-image gray SSIM at real mask centers and RGB MAE in [0, 255]."""
    a, b = _rgb_pair(real_rgb, sim_rgb)
    mask = np.asarray(real_mask)
    if mask.dtype != np.bool_ or mask.shape != a.shape[:2] or not mask.any():
        raise ValueError("Expected a nonempty H x W boolean reference region")
    x, y = a.mean(axis=2), b.mean(axis=2)
    u, v = _box7(x), _box7(y)
    luminance = (2 * u * v + 2.55**2) / (u * u + v * v + 2.55**2)
    contrast = (2 * (_box7(x * y) - u * v) + 7.65**2) / (
        _box7(x * x) - u * u + _box7(y * y) - v * v + 7.65**2
    )
    return {
        "roi_pixels": int(mask.sum()),
        "ssim": float((luminance * contrast)[mask].mean()),
        "rgb_mae": float(np.abs(a[mask].astype(float) - b[mask]).mean()),
    }


def visible_cloud(depth_m, rays_xy, mask):
    """Back-project registered optical-axis depth (m) using (X/Z, Y/Z) rays. Return XYZ in mm."""
    z, rays, keep = np.asarray(depth_m, float), np.asarray(rays_xy, float), np.asarray(mask)
    if z.ndim != 2 or rays.shape != (*z.shape, 2) or keep.shape != z.shape or keep.dtype != np.bool_:
        raise ValueError("Expected aligned H x W depth, H x W x 2 rays and a boolean H x W mask")
    valid = keep & np.isfinite(z) & (z > 0) & (z < 50)
    if not np.isfinite(rays[valid]).all():
        raise ValueError("Invalid camera ray")
    return np.c_[rays[valid] * z[valid, None], z[valid]] * 1000


def _hit_rate(source, target):
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        # Exact fallback for small examples with bounded temporary memory.
        seen = np.zeros(len(source), dtype=bool)
        for i in range(0, len(source), 256):
            block = source[i : i + 256]
            for j in range(0, len(target), 512):
                diff = block[:, None] - target[j : j + 512]
                seen[i : i + 256] |= (np.sum(diff**2, axis=2) < 100).any(axis=1)
        return float(seen.mean())
    return float((cKDTree(target).query(source)[0] < 10).mean())


def surface_metrics(real_xyz_mm, sim_xyz_mm):
    """Bidirectional visible-surface F1 at a strict 10 mm threshold in one camera frame."""
    ref, sim = np.asarray(real_xyz_mm, float), np.asarray(sim_xyz_mm, float)
    for points in (ref, sim):
        if points.ndim != 2 or points.shape[1] != 3 or not points.size or not np.isfinite(points).all():
            raise ValueError("Expected nonempty finite N x 3 points in mm")
    p, r = _hit_rate(sim, ref), _hit_rate(ref, sim)
    return {
        "ref_points": len(ref),
        "sim_points": len(sim),
        "p10": p,
        "r10": r,
        "f10": 2 * p * r / (p + r) if p + r else 0.0,
    }
