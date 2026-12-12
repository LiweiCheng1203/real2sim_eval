# shiguan 的 policy_rollout_v1 评测适配器

## 版本与范围

在 wujie-pro5000 上读取 /mnt/data/clw/scenes 里的 POLICY_ROLLOUT_CURRENT.json、POLICY_ROLLOUT_V1_MERGED_FIT_VAL_20261212.json 和 policy_rollout_v1_20261211_whole_scene_native。20 条验证轨迹均复用原始 shiguan_servo_fit 布局及已封存的物理状态。每条检查初始世界、求解器姿态、原始动作哈希、相机标定、轨迹和渲染回执。

这些结果仅供离线诊断。20 条的求解器初态均通过，P037 已获正式回放许可，其余 19 条视觉验收待定。代码保留原来的验收状态，未提交正式回放或改写原始场景、动作、准入规则及回执。静置试验另行加载初始 USD，不参与封存轨迹的渲染。

## 依赖与命令

使用该服务器的 Linux x86-64 环境、GPU 0、liblz4.so.1、共享模型和数据挂载。编译需要 build.sh 中的 CUDA 12.8 nvcc 和发布版 renderer.cu、shiguan_v2.cu。运行时使用共享包的 Python 3.12、NumPy 2.3.1、SciPy 1.17.0、OpenCV 5.0.0、USD、Isaac Sim 6.2.0 和 physics_postsolve.py 自带的 python-fcl 0.7.0.11。原始动作、相机视频及预计算的真实掩膜和深度位于 /mnt/data/clw/datasets/real2sim_5tasks，封存的求解器输入和三视角审查证据位于 /mnt/data/zyc。

以下命令从评测仓库进入适配器目录后执行。共享缓存若随服务器重启丢失，可通过发布包自带的 prepare 恢复。缓存键对应 PACKAGES.json 的 SHA-256 前 16 位。

```bash
cd /mnt/data/clw/project/real2sim_eval/adapters/v1_shiguan
if ! test -f /dev/shm/arx2-real2sim-cache/3113604f7d890a48/ready.json
then
    python3 -B /mnt/oss_data-yuyan-bj/arx2/zyc/real2sim/real2sim.py prepare --cache /dev/shm/arx2-real2sim-cache
fi
bash build.sh
WORKERS=5 python3 -B batch.py
bash run.sh verify_cache.py
bash run.sh verify_platform.py
bash run.sh physics.py
```

batch.py 可追加 P010 等样本号，默认运行全部验证集并跳过完整缓存。默认缓存位于 /mnt/data/clw/inference/real2sim_eval_20261212/cache/v1/shiguan。需要从头复现时先将 EVAL_CACHE 导出到新的空目录，再运行 batch.py 和两项检查。运行日志可通过 EVAL_LOG 指定目录。

physics.py 按缺失项执行独立的几何检查和静置试验，再验证原始数值并重建汇总。默认输出目录为仓库下 results/physics/v1/shiguan。以下命令分别用于重验现有证据，以及把全新试验隔离到单独目录。

```bash
bash run.sh physics.py --verify-only
bash run.sh physics.py --out /mnt/data/clw/inference/real2sim_eval_20261212/shiguan_hold_recheck
```

## 图像与时钟

inspect_frozen.py 在进程内调用原生 render_v1.tube，接入视频编码前的 RGB 和 CUDA 渲染缓存。capture.cu 读取距相机最近的不透明面、透明面和液面，用原生畸变映射的最近邻采样深度与实例。深度是光轴 z，单位为米，0 表示无有效表面。每帧 RGB 为 640×480，保留原始相机各自的曝光时间和帧数。物理步频为 960 Hz，封存刚体和液体状态分别以 30 Hz 和 12 Hz 存储，按原生时钟插值。

| 实例 ID | 名称 | 是否计入动态刚体 |
|---|---|---|
| 0 | 背景、机器人、桌面、黑色底座、自由液面等，仍保留有效深度 | 否 |
| 1 | platform，只取 registered_board 棕色木板 | 否 |
| 2、3 | white_rack、yellow_rack | 是 |
| 4 | cup | 是 |
| 5、6、7 | spout_bottle、white_bottle、orange_bottle | 是 |
| 8、9、10 | tube_1、tube_2、tube_5 | 是 |

blue_beaker 与 graduated_cylinder 在交付场景未启用。每个相机的 meta.json 保存数据和代码哈希、原始动作关联、审核状态、标定、实际曝光时钟误差和实例列表。

本次验证完整解码 60 路、63,676 帧，逐路核对 SHA-256、相机内参、真实掩膜和深度帧数，并检查每个正实例像素深度有效。模拟插值时刻与曝光的最大差为 0 ms。37 路首帧逐像素等同于交付预览，60 路中首帧 RGB 平均绝对误差最大为 0.000462 个 8 位灰度级。verify_platform.py 把主相机首帧木板 ID 的深度反投影到世界坐标，20 条中高度绝对误差中位数的最大值为 1.27×10⁻⁸ m。木板包含侧面，约 90% 至 91% 的对应像素与冻结顶面相差不足 0.1 mm。这项自检只核对轴向深度和坐标转换。

## 物理代理及证据

- 每条从已封存 INITIAL_WORLD.usda 导入匿名 USD 层，读取 PhysX 刚体初态并核对 SOLVER_T0.json 和初始液体粒子。独立静置 1200 步，步长 1/960 秒，保留 PBD 和 60 Hz 的原始液体载荷反馈。期间无操作指令，检查机器人与物体间无接触。位移为刚体原点变化，转角为四元数相对旋转的最短角。严格要求位移小于 10 mm 且转角小于 5°。局部 Z 轴偏转另列，圆柱绕自身旋转仍计入完整角差。
- objects.csv 中 penetration_m 为 PhysX 首步所有接触对的最大负分离量，截断下界为 0。第二步结果另列。前两步最大值与原始 COMPLETE.json 的 initial_contact_depth_mm 独立比对。fcl_t0_penetration_m 是精确初始时刻的独立几何代理。fcl_t0.py 在每场 1,052 个启用的刚体碰撞几何中，按 USD 显式过滤关系排除禁碰对，经 1 µm 宽相位余量，再用 FCL 核验涉及 9 个动态物体的候选形状对。模型包括立方体、圆柱及凸包，几何代理不含液体粒子和求解器接触余量。
- 各 Pxxx.json 保存物理输入路径、哈希、位姿、接触点及回执差异，fcl/Pxxx.json 保存几何最深对及 5 mm 重叠校验结果。contact_pairs.csv 仅记录无方向接触和末 32 步 Z 向冲量绝对值。休眠物体可能没有持续报告，无法据此取得真机支撑真值。
- original_ 字段仅作对照。按条核对原始 14 维命令和纳秒时间戳，首指令在 0.512 至 1.570 s，18 条在 1.25 s 前发出。原动作轨迹位姿在第 37 和第 38 个采样间插值。before_action 字段比较首次指令前且位于静置时段内的最后一个 30 Hz 采样。前 6 条的代码保存时未显式限制这个对照时刻，均已在窗口内。其余采用相同逻辑并加上时间上限，以覆盖 P034 和 P063。汇总脚本对早期版本验证源码哈希和时刻等价性，所有样本的重力步数和字段一致。
- 本试验是原生引擎独立代理，不能直接复现统一 PyBullet 评测。GPU 刚体接触和液体演化存在运行间差异，尤其是圆柱轴向旋转。summary.json 记录聚合结果、失败对象及逐条数据文件哈希。

### 本次结果与重复性

主试验 20 条共 180 个对象，179 个通过静置阈值。位移均值 0.808 mm，最大 2.676 mm。首步穿透深度最大 1.49×10⁻⁸ m，FCL 初态最大 6.78×10⁻⁸ m。前两步最大深度与封存记录的最大差为 1.77×10⁻¹⁵ m，初态刚体与液体位置读回误差均为 0。两项穿透量级接近数值精度，无法用来判断实际测量的亚微米精度。

P023 的 tube_2 首次完整转角 6.760°，超过 5°。同一初态重新启动独立进程两次，完整转角分别为 1.781° 和 1.786°，三次局部 Z 轴偏转均在 1.757° 至 1.770°，位移均在 2.346 至 2.364 mm。完整转角对轴向旋转敏感，单次失败不能证明管体会翻倒。主汇总保留首次结果。重复检查写入 P023_repeatability.csv，包含初态、原始动作哈希验证后的三组结果以及文件路径。可按下列命令重新生成该敏感性检查。

```bash
r=$(mktemp -d /mnt/data/clw/inference/real2sim_eval_20261212/shiguan_repeat.XXXXXXXX)
bash run_physics.sh --out "$r/second" --cases P023
bash run_physics.sh --out "$r/third" --cases P023
bash run.sh check_repeatability.py "$r/second" "$r/third"
```
