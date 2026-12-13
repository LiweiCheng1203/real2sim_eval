# 从 RGB、实例和深度计算视觉指标

[像素接口](../r2s_eval/pixels.py) 接收同步、同分辨率的 NumPy 数组。可直接调用，也可以将返回的字典写入[视觉汇总程序](../r2s_eval/visual.py)使用的两类表。接入者负责时间对齐、相机标定、深度配准和任务物体筛选。

实例、区域、点云接口只需 NumPy。完整图像测量依赖 PyTorch、TorchVision 和 TorchMetrics。安装可选依赖还会启用 SciPy 的 KD 树，适合大规模点云。

```bash
python -m pip install '.[pixels]'
```

### 每个视角的每帧

使用 `uint8`、形状为 `(H, W, 3)` 的 RGB 图像。整图保留机械臂和背景。另准备两张形状为 `(H, W)` 的非负整数实例图。将背景、机械臂等不参与实例匹配的像素置零。同一实例的可见部分使用同一个正整数，两图之间无需共用编号。

```python
from r2s_eval.pixels import RGBMetrics, instance_metrics

# 整次评测共用一份 AlexNet。也可以传入 "cuda"。
measure = RGBMetrics(device="cpu")

def frame_row(i, exposure_ms, sim_time_ms, real_rgb, sim_rgb, real_ids, sim_ids):
    return {
        "frame": i,
        "exposure_ms": exposure_ms,
        "sim_minus_rgb_ms": sim_time_ms - exposure_ms,
        **measure(real_rgb, sim_rgb),
        **instance_metrics(real_ids, sim_ids),
    }
```

- `measure` 将 RGB 转换为 [0, 1] 浮点数，计算 `psnr_db`、`ssim` 和 `lpips_alex`。首次初始化 AlexNet 可能下载预训练权重。离线使用请预先准备 TorchVision 缓存。两图完全相同时 PSNR 为正无穷，汇总表要求整图指标有限，写入前应核查图像来源。
- `instance_metrics` 返回 `n_ref`、`n_sim`、`tp` 和 `object_f1`。按 IoU ≥ 0.5 做一对一匹配。两侧都空时 F1 为 NaN，该帧不进入实例均值。
- 对每个引擎从第 0 帧按曝光时间顺序写入带表头的 `streams/<task>/<case>/<view>/<engine>.csv.gz`。文件关闭后计算压缩文件的 SHA-256，将摘要与来源、曝光时间、帧数写入同目录的 `verified.json`。格式示意见 [demo.py](../r2s_eval/demo.py)。

### 主视角的首帧

两个掩膜均为形状 `(H, W)` 的布尔数组。二维评价使用真机区域内的像素。三维评价对真机、仿真各自的任务物体掩膜分别反投影。深度单位为米，取 RGB 相机坐标系的光轴 Z 分量。每像素射线 `rays_xy` 的形状为 `(H, W, 2)`，保存校正畸变后的 `(X/Z, Y/Z)`。若两侧内参不同，各自生成射线并确保点云位于相同物理坐标系。

```python
from r2s_eval.pixels import roi_metrics, surface_metrics, visible_cloud

def region_row(task, case, engine, real_rgb, sim_rgb, real_z, sim_z,
               real_mask, sim_mask, rays_xy):
    real_xyz = visible_cloud(real_z, rays_xy, real_mask)
    sim_xyz = visible_cloud(sim_z, rays_xy, sim_mask)
    return {
        "task": task, "case": case, "engine": engine, "support": "ids",
        **roi_metrics(real_rgb, sim_rgb, real_mask),
        **surface_metrics(real_xyz, sim_xyz),
    }
```

将每个任务、轨迹、引擎的首帧各写一行到 `observations/surfaces.csv`。两版共用同一个真机区域和真机点云。

- `roi_metrics` 对整图的 RGB 通道均值计算 7×7 方窗 SSIM，边缘对称填充。取中心落在真机掩膜内的窗口平均，同时计算 0–255 标度的 RGB MAE。返回 `roi_pixels`、`ssim` 和 `rgb_mae`，汇总时区域相似度记作 `roi_ssim`。
- `visible_cloud` 保留掩膜内有限且满足 0 < Z < 50 m 的深度，每个像素生成一个 **毫米** 三维点。已有同坐标系的可见表面点云时，可直接向 `surface_metrics` 传入两组 `(N, 3)` 毫米坐标，两组点数可以不同。
- `surface_metrics` 要求两边各有至少一个有效点。最近邻距离严格小于 10 mm 算命中，返回 `ref_points`、`sim_points`、`p10`、`r10` 和 `f10`。汇总表将双向命中比例的调和均值记作 `surface_f1_10mm`。

### 原生实现参考

[native/objects.cc](../native/objects.cc) 保留稠密标签图的一对一匹配实现。[native/surface.cu](../native/surface.cu) 是固定 640×480 输入的全画面可见点近邻查询，使用真机有效深度作为共同投影范围。它与任务区域使用独立掩膜的点云范围不同。默认命令行和 Python 接口均不需要编译这两个文件。
