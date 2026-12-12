# Grind solid v1 验证集复现

本目录只读取已经完成的 v1 动作回放。20 条验证轨迹由 `/mnt/data/clw/scenes/POLICY_ROLLOUT_V1_MERGED_FIT_VAL_20261212.json` 确定，版本与 `POLICY_ROLLOUT_CURRENT.json` 交叉核对。G148、G183 使用已纠正初始摆位的回放及其原始动作哈希，其余 18 条沿用原始封存轨迹。后者的验收状态仍是 `original_layout_evidence_insufficient`。本程序只做离线诊断，未改变发布文件、场景准入状态或正式回放结果。

## 在 wujie-pro5000 运行

用未激活其他虚拟环境的 Bash 和系统 Python，保留 Python 断言。需要挂载 `/mnt/data/clw`、回执中引用的 `/mnt/data/zyc` 和 `/mnt/oss_data-yuyan-bj`。依赖包括主机 Python 3.10，NumPy、Pillow、liblz4.so.1、C++17 编译器、CUDA 12.8 nvcc 和 sm_120 GPU。Isaac Sim、PhysX、USD、Torch、SciPy、OpenCV、Warp、python-fcl 由发布版运行环境提供。构建脚本中的 nvcc 路径可由 `GRIND_RENDER_NVCC` 指定，默认使用 pro5000 上已有的 CUDA 12.8。无需旧会话的临时脚本或预编译评测插件。

```bash
cd /mnt/data/clw/project/real2sim_eval/adapters/v1_grind
export GRIND_GPU=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rt=/dev/shm/arx2-real2sim-cache/3113604f7d890a48
if [ ! -f "$rt/ready.json" ]; then
    python3 -B /mnt/oss_data-yuyan-bj/arx2/zyc/real2sim/real2sim.py prepare \
        --cache /dev/shm/arx2-real2sim-cache
fi
test -f "$rt/ready.json" || exit 1
bash run.sh --audit
bash run.sh --probe /dev/shm/grind_solid_preview G103 G148
bash run.sh
python3 -Bu gravity.py
python3 -Bu verify.py
```

- `--audit` 核对封存回执、场景版本、初态检查、动作与求解轨迹。渲染沿用 v1 `render_v1.grind`，只替换输出通道并额外采集几何。临时 CUDA 插件从发布版源码副本编译至 `/dev/shm/r2se_grind_build`，源码校验失败会中止。
- `--probe` 在三个时间点输出 RGB、深度、实例 ID 并排图，不写入正式缓存。三台相机帧数可能不同，有的相机会早于最长序列结束。
- `bash run.sh` 默认写入 `/mnt/data/clw/inference/real2sim_eval_20261212/cache/v1/grind_solid`，跳过已有完整元数据的相机。完整重算可提前导出新的 `EVAL_CACHE` 根路径，渲染、检查和后续打分均使用同一路径。本次缓存约 19.03 GiB。
- `gravity.py` 生成 `../../results/physics/v1/grind_solid/objects.csv` 与 `evidence.json`。单独复查样例可用 `python3 -Bu gravity.py --out /dev/shm/grind_gravity_check G103 G148`。完整校验命令 `verify.py` 读取正式结果，检查软件、动作、轨迹、场景和逐视频数据哈希，核对全部物体的接触记录与打分，逐帧解压每个视频并比对真机深度、分割帧数与未改初态的封存首帧。

## 渲染口径

每台相机各自使用真机 RGB 曝光时刻，按原动作时间原点和发布版插值，越界时保持首末状态。缓存里的 `sim_time_error_ms` 是仿真时刻减曝光时刻。原生渲染动态物体、机械手与粉末，RGB 及投影光轴深度取自发布版 CUDA 二进制。按原有逆畸变映射最近邻读深度，取玻璃和不透明表面的最近可见光轴 Z，单位米，0 表示无命中。额外渲染一遍相同几何，利用深度缓冲的低位记录可见部件 ID。

| ID | 物体 |
| --- | --- |
| 0 | 背景、机械臂、工作台面、增高台深色支架、粉末。仍保留命中深度 |
| 1 | 增高木台棕色顶板 |
| 2–5 | 研钵、研杵、小碗、托盘。小碗在 v1 叫 small_bowl，MuJoCo 叫 rest |
| 6–12 | 试管架、两根试管、量筒和三个瓶子 |

## 独立物理诊断

从相同的 `initial_world.usda` 实例化 CPU PhysX，核对重力和步长，保持两侧机械手的初始驱动目标，不输入原动作。原场景中的 24 个颗粒及约束参与物理求解。只统计 4 个主要动态刚体。每个物体以原生第一步接触报告的最大负分离量作为穿透代理，零下限，无报告记零，保留接触对数及明细。得分为 `exp(-penetration_m / 0.001)`。另在运动前按世界坐标包围盒筛选碰撞体对，通过发布环境的 FCL 几何检测复核，候选外扩 10 微米，结果单列。接触报告没有覆盖的几何重叠可能被 FCL 发现，两个结果均受碰撞几何与求解器影响。

960 Hz、1,200 步共 1.25 秒，比较前后刚体原点平移距离及相对四元数最短旋转角。位移小于 1 cm 且转角小于 5° 记稳定。逐物体表中 `recorded_*` 是已执行动作的原生轨迹在 1.25 秒处的位移与转角，以相邻 30 Hz 记录的中点插值，仅供比较。首次命令时间读取原动作数组，首次接触来自回放采样记录，空值表示未记录到。两项时间均按案例统计。

## 本次核验

- 60 段视频、33,137 帧完整解码且 SHA-256 一致。未改摆位的 54 个视角首帧和发布版 PNG 逐像素一致。G148、G183 用校正回执及轨迹哈希核验，未与旧摆位首帧做等像素比较。
- 43 帧时钟误差绝对值超过 1 ms，最大 33 ms。逐次渲染比较原生和带 ID 的深度，偏差超过 10 微米的像素每组三视角最多 1 个。180 次 RGB 抽检的单图最大平均绝对差约为 0.079/255。
- 80 个动态物体初态姿态与封存轨迹完全一致，68 个稳定。12 个未通过项均为研杵旋转超过 5°。原生最大穿透 0.943689 mm，FCL 最大 0.943692 mm，两者最大逐物体差值为 0.120846 mm，来自 G183 的研钵和研杵。17 条回放的首条控制命令早于 1.25 秒，最早记录到机械手接触为 1.8 秒。
