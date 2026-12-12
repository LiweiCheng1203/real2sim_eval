# Real2Sim 场景质量评测

在 wujie-pro5000 上按 [Real2Worlds2Real 附录 D.1](https://arxiv.org/pdf/2611.31098v2#page=16) 对比三任务的 V1 和 MuJoCo。这里将参考视角公式用于原始动作的逐帧回放，属于本数据集的离线诊断。真实深度和分割来自模型估计。部分视角也用于初始化，VAL 曾用于场景诊断。不要用这些数值替代独立测试、动作成功率或发布验收。

## 2026-12-12 验证结果

每个任务完整 20 条 VAL，三视角按相机真实曝光时间取样。每版 164,058 帧，两个版本共 360 路、328,116 帧。每台相机先取帧均值，每条轨迹再等权平均三台相机，最后等权平均 20 条轨迹。LPIPS 越低越好，其他主指标越高越好。

|任务|版本|PSNR dB|SSIM|LPIPS|物体 F1|深度质量|位置质量|表面 F@1cm|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|shiguan|V1|15.28|0.5699|0.5369|0.4806|0.2004|0.2406|0.4092|
|shiguan|MuJoCo|13.50|0.4651|0.5695|0.3834|0.1419|0.1723|0.3858|
|grind_solid|V1|14.06|0.5692|0.5496|0.2719|0.1017|0.1155|0.5324|
|grind_solid|MuJoCo|11.85|0.4713|0.5836|0.4503|0.1741|0.2069|0.3583|
|align|V1|16.67|0.6476|0.4980|0.3392|0.1300|0.1677|0.4850|
|align|MuJoCo|18.99|0.6664|0.4247|0.3238|0.1384|0.1640|0.4511|

- shiguan 在每条轨迹的三视角平均上，V1 七项均占优。只看主视角，V1 表面 F 为 0.2044，MuJoCo 为 0.2217。
- grind_solid 的整图外观与可见表面均偏向 V1，但三个实例指标均偏向 MuJoCo。按真机 SAM 标签事后分组，主相机中 bottle 匹配召回率按轨迹平均为 13.3% 与 93.3%，yellow test tube rack 为 0 与 26.6%。这描述可见轮廓匹配，不是类别识别正确率。
- align 的 MuJoCo 外观更接近真机，V1 的实例 F1 和表面 F 更高。位置质量差的配对 95% 区间为 [−0.00394, 0.01169]。两版的场景实例拆分不同，例如 MuJoCo 没有为数字提供单独的可见几何 ID。主相机七项均值都偏向 MuJoCo。

### 单列的代理分

|任务|版本|全部动态对象通过|共有动态对象通过|穿透分（全部）|穿透分（共有）|可见体素 IoU|
|---|---|---:|---:|---:|---:|---:|
|shiguan|V1|179/180|98/99|0.999993|0.999995|0.04292|
|shiguan|MuJoCo|99/99|99/99|1.000000|1.000000|0.03940|
|grind_solid|V1|68/80|68/80|0.968069|0.968069|0.08165|
|grind_solid|MuJoCo|79/80|79/80|0.946546|0.946546|0.04033|
|align|V1|120/120|40/40|0.918592|1.000000|0.08731|
|align|MuJoCo|175/180|35/40|1.000000|1.000000|0.07222|

独立静置试验不执行原动作，保持机械臂初始驱动目标。两版均以 960 Hz 求解 1,200 步，保留各自原生接触和重力。终点相对初态位移严格小于 10 mm、完整转角严格小于 5° 才计通过。穿透取每物体最大负分离深度 p（米，下限为 0），得分 exp(−p / 0.001)。V1 取 PhysX 首步接触，MuJoCo 取初态 mj_forward，接触未报告时计 0 穿透。V1 另有初态 FCL 几何复核，三任务中最大逐物体差 0.356 mm。接触求解器和几何离散化可影响结果。

按功能选两版都有的自由刚体。shiguan 取三管、白架和杯（P090 的 MuJoCo 无杯，双方均剔除该杯），grind_solid 取研钵、研杵、小碗、托盘，align 取两件散块。计数累加，分数和稳定率按轨迹等权。排除液体、料粒、固定件和受约束的立柱。共有集仅约束物理对象，体素分使用全部可见表面。

首次 19 个超限记录全是转角超限。V1 试管 P023 的 tube_2 首次为 6.760°，再次独立运行两次为 1.781° 和 1.786°，局部 Z 轴倾角均小于 1.8°。保留首次结果，详见 `results/physics/v1/shiguan/P023_repeatability.csv`。研磨 13 个超限对象全是研杵。插板 5 个超限对象为 MuJoCo 散块，P047 最大转角 40.48°。

缺少真实物体的独立、有向支撑标注，不能计算 Support recall。模拟接触不能提供真机真值。物理两项没有统一 PyBullet 240 Hz 环境、完整的已核验物体和支撑端点标注，也未按论文 S1 归一化。相机可见体素无法覆盖背面和遮挡部分，不能给出完整 Surface occupancy IoU。三项代理与主表分开，不合成总分。

## 数据绑定

- 最新版以 `/mnt/data/clw/scenes/POLICY_ROLLOUT_CURRENT.json` 的 `whole_scene_three_view_v1_20261211` 为准，使用 `POLICY_ROLLOUT_V1_MERGED_FIT_VAL_20261212.json` 合并记录。两文件 SHA-256 分别为 `d3a9e5e9dbe73edec8266815cee903c78fb1a54684c7a2f4c36dd04af0474583`、`040e067be43298dfb7e0ac637aac7f3361c7cad1dccc3e889cb8c2faceeb0da9`。align 的 P027、P029、P034、P038、P041、P047 和 grind_solid 的 G148、G183 使用确认改位后的轨迹，其他 52 条沿用同版原位回执。未改发布文件或准入。shiguan 仅 P037 有正式许可，另 19 条视觉审查待定。align 原审查有 18 条待定、2 条未通过，grind_solid 仍有 18 条原位证据不足。
- MuJoCo 4.0.1 使用独立目录 `/mnt/data/clw/scenes_mujoco4`。shiguan 为 `shiguan/refinement_03/experiments/rack_pegs`，grind_solid 为 `grind_solid/iteration_01/runs`（MU_half），align 为 `align_v3/runs`（offset_y2）。
- 逐帧渲染使用两版封存的原动作求解轨迹，逐条核对 `action_traces.pkl` SHA-256。未逐条重新求解所有动作。V1 用原生轨迹插值及边界保持，MuJoCo 取 960 Hz 轨迹最近状态。真机 `/mnt/data/clw/datasets/real2sim_5tasks/{raw,masks,depth}`。逐视频核对 RGB、左右 IR 时间戳和实际解码帧数。主相机和左右腕分别为 `base_0`、`left_wrist_0`、`right_wrist_0`。
- 83 个曝光的 V1 边界时差超过 1 ms，最大 33 ms。两版同步剔除后，所有视角汇总的 PSNR 变动小于 0.00115 dB，其余分数变动均小于 0.00030。参见 `metrics_all_stages.csv` 中的 `timing_le_1ms`。

## 实现

本机 `/mnt/data/clw/project/real2worlds2real` 在 `789c25a7978f16bcf15826f52f3e142a93f0dabb` 下未提供适配本场景的 D.1 完整评分入口。直接导入 `real2sim/src/calibrated_scene_reconstruction/core/geometry` 的 `mask_iou` 校验每路首、中、末帧的匹配以及独立检验。外观沿用 `real2sim/third_party/3dgrut/threedgrut/render.py` 的 TorchMetrics 及 [0,1] 范围，LPIPS 按 D.1 使用 AlexNet。新实现位于本仓库。

1. `render_mj.py` 和 `adapters/` 接入原生渲染器，取 640×480 RGB、最近可见光轴 Z、几何到实例编号。MuJoCo RGB 保留材质，ID 和深度以透明体的前表面为准。原生相机畸变映射后，几何按最近邻采样。按名称合并同一物体的子部件。保留增高木台。只从实例匹配排除机械臂和背景，整图指标和点云仍包括它们。
2. `metrics.py` 把 FoundationStereo ViT-L 校正左红外深度读成 uint16（每单位 0.1 mm，0 无效）。逆 Brown 模型求各 RGB 像素光线，再按 `camera_alignment.json` 逆单应矩阵采样深度并旋转校正光轴分量。未对仿真结果额外拟合位姿或尺度。估计深度尤其可能透过透明器皿，SAM 3 可能漏检或粘连。两套 SAM 配置相互一致不代表人工标注精度。
3. `objects.cc` 按可见实例轮廓 IoU ≥ 0.5，一对一逐帧匹配，不依赖文本类别或跨帧编号。F1 为 2TP/(真机实例数+预测实例数)。在真机实例内全部有效深度像素上计算深度分，只有命中配对前表面且深度有效的像素贡献 exp(−|ΔZ|/0.05 m)。位置分用两边可见点各自逐坐标中位数的欧氏距离，按 5 cm 指数衰减。未匹配或无法验证的对象贡献零，深度和位置分母均为真机实例数加误检数。
4. `surface.cu` 在真机有效深度范围内将两侧有效深度按相同的 RGB 相机光线反投影。用 1 cm 网格加速双向精确距离 < 1 cm 查询，不下采样。计算精确率、召回率的调和平均。额外取相机坐标中 floor(xyz / 0.01 m) 的占据体素交并比，只包含该视角可见点。
5. `tests/check_metrics.py` 用合成边界、SciPy KD 树与线性分配、NumPy 集合和独立 TorchMetrics 模块验证 18 个组合样本。`aggregate.py` 对完整压缩逐帧记录重新验证哈希、帧序、面积、匹配唯一性、分母及场景得分。`tests/check_release.py` 仅用 Python 标准库，从打包数据重新计算全程均值和静置计数。

## 复现

在 wujie-pro5000 的 Bash 下执行，保留 Python 断言。无需修改原场景。只查结果可直接打开 `results/report.html` 或 `benchmarks/20261212`。本次快照的报告和验收脚本固定了样本规模与诊断文本，换数据集时须同步更新。

```bash
cd /mnt/data/clw/project/real2sim_eval
python3 tests/check_release.py results
python3 build_report.py results
```

完整复算需要已经挂载的真机数据、发布版运行库、封存轨迹、四张 GPU、CUDA、C++17 和 liblz4。打分用 `env.sh` 指向的 Python 3.11。测试环境为 torch 2.15.0、torchvision 0.29.2、NumPy 2.4.6、SciPy 1.17.1、PyAV 18.1.1、opencv-python-headless 5.1.0.95。以下步骤用于恢复依赖，已安装时可跳过。

```bash
cd /mnt/data/clw/project/real2sim_eval
if [ ! -d /dev/shm/sam3_env ]; then
    tar xf /mnt/data/clw/inference/real2sim_5tasks_masks_20261211/sam3_env.tar -C /dev/shm
fi
(
    source env.sh
    uv pip install --python "$PY" --target .deps --no-deps torchmetrics==1.6.3 lightning-utilities==0.15.3 packaging==26.4
    mkdir -p "$TORCH_HOME/hub/checkpoints"
    cd "$TORCH_HOME/hub/checkpoints"
    file=alexnet-owt-7be5be79.pth
    test -s "$file" || curl -fLO "https://download.pytorch.org/models/$file"
    echo "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02  $file" | sha256sum -c -
)
bash scripts/build.sh
```

完整重算建议在新的工作副本运行。各适配器和打分脚本按相机检查 `meta.json` 和 `verified.json` 断点续跑。如果更换程序、数据或参数，请同时使用独立的新 `results` 和新环境变量 `EVAL_CACHE` 指向的空缓存目录，避免复用旧结果。本次保留的 LZ4 缓存在 `/mnt/data/clw/inference/real2sim_eval_20261212/cache`，占用约 235 GiB。

分别按 [shiguan](adapters/v1_shiguan/README.md)、[grind_solid](adapters/v1_grind/README.md)、[align](adapters/v1_align/README.md) 的命令渲染 V1 并运行独立静置和碰撞复核。各适配器用独立 shell，避免运行库混用。然后在仓库根目录运行以下步骤。

```bash
bash scripts/render_mj.sh
(
    M=/mnt/data/clw/scenes_mujoco4
    source "$M/env.sh"
    "$M/.venv/bin/python" physics_mj.py
)
(
    source env.sh
    "$PY" evaluate.py --only shiguan/P010/base_0 --limit 3
)
WORKERS=16 bash scripts/evaluate.sh
( source env.sh && "$PY" evidence.py )
bash scripts/verify.sh
```

## 输出索引

|results 下的文件|内容|
|---|---|
|report.html|自包含交互报告，含全程曲线、配对区间和 27 张对照图|
|metrics_by_view.csv、metrics_all_stages.csv|分视角与三视角平均，全程、首帧、末帧和时差筛选|
|metrics_by_episode.csv、metrics_over_time.csv|分轨迹与按曝光时间划分的 20 个区间|
|paired_bootstrap.csv|V1 减 MuJoCo，按 20 条轨迹配对抽样 10,000 次，种子 20261212，未校正多重比较|
|stream_audit.csv、independent_checks.json|逐路帧数、时钟、哈希及独立抽检|
|prompt_diagnostics.csv|按真机 SAM 提示词回看匹配率及匹配项表现|
|physics_summary.csv、physics_by_episode.csv、physics_objects.csv、physics_unstable.csv|代理指标、逐轨迹、逐物体和不稳定项|
|physics/|每个原生引擎的静置与接触原始记录|
|streams/任务/样本/视角/|两版 csv.gz 逐帧结果、npz 匹配明细及 verified.json 回执|

NPZ 的 `areas` 每行对应一帧，前 256 列按真机 SAM ID 索引，余下按仿真实例 ID 索引。`pairs` 各列依次为帧号、真机 ID、仿真 ID、轮廓 IoU、两侧有效深度像素数、该对深度分、位置分、距离（米，无效为 −1）。两侧没有可见实例的帧会记缺失，本轮这样的帧为 0。
