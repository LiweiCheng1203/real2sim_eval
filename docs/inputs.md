# 数据接入

先运行 `python -m r2s_eval demo --output runs/demo`。打开 `runs/demo/demo-input/` 即可看到程序生成的完整模板。也可参考[生成器](../r2s_eval/demo.py)。新数据请放在独立的 `data/` 下，不要复制演示目录中的 `SYNTHETIC` 标记。

```text
data/
├── observations/
│   ├── gate/
│   │   ├── inventory.csv
│   │   └── gate_objects.csv
│   ├── surfaces.csv
│   ├── phys_extra/traces/<task>/<case>.npz
│   ├── samples/<task>/<case>.npz
│   └── semantics/semantic_inputs.json
├── streams/<task>/<case>/<view>/
│   ├── verified.json
│   ├── v1.csv.gz
│   └── mujoco.csv.gz
└── tracking/                  # 仅 align 需要
    ├── align/tcp.csv
    ├── wrist/raw.csv
    └── wrist_left/raw.csv
```

每个任务文件夹代表 `shiguan`、`grind_solid` 或 `align`。程序根据 `observations/samples/` 下的 NPZ 文件发现轨迹。每条轨迹使用唯一的原始动作 SHA-256，六路视频、门控、语义和目标观测必须一致。各文件覆盖相同的任务和轨迹集合。CSV 使用 UTF-8 和表头。NPZ 使用数值、布尔和 Unicode 字符串数组，禁止依赖 pickle 对象。

## 门控

两个 CSV 均含 `task,case,engine`，引擎取 `v1` 或 `mujoco`。

- `inventory.csv` 每条轨迹、每个引擎一行。另含 `action_sha256,expected,inventory,rendered`。物体名称用竖线分隔。expected 从真机标注映射到对应引擎的命名，inventory 为场景声明，rendered 为渲染记录中出现的部件。可选的 scope 指定核验范围，包括可能多出的物体名。未填写时使用[任务默认范围](../r2s_eval/gate.py)并加入所有期望名称。
- `gate_objects.csv` 每个自由刚体一行。另含 `object,displacement_mm,functional_angle_deg,initial_penetration_mm`。位移和转角来自无动作静置实验，初始穿透取非负深度。

## 视觉

使用 `base_0`、`left_wrist_0`、`right_wrist_0` 三视角。逐帧表包含 `frame,exposure_ms,sim_minus_rgb_ms,psnr_db,ssim,lpips_alex,n_ref,n_sim,tp`。同一相机的两版帧号、曝光时刻和真机实例数必须一致。

`verified.json` 记录 task、case、cam、n、first_ms、last_ms 和按文件名索引的压缩文件摘要 result_sha256。sim 对象以引擎名索引，每个条目含 task、case、cam、version、frames、各帧 sim_time_error_ms 和 provenance.action_sha256。详见[示例生成代码](../r2s_eval/demo.py)。

`surfaces.csv` 按任务、轨迹、引擎给出 `task,case,engine,support,roi_pixels,ref_points,sim_points,ssim,rgb_mae,p10,r10`，support 取 `ids`。两版共用真机区域与真实点云。从原始图像、标定及深度生成上述测量值见[像素接口](pixels.md)。

## 机器人状态

`phys_extra/traces` 的文件中，左、右臂各提供一套数组，名称分别添加 `left_` 或 `right_` 前缀。每侧的 T 为该臂共有的时间样本数。四个来源通道依次为真机、V1、MuJoCo、命令。

| 数组 | 形状 | 内容 |
|---|---|---|
| time | T | 严格递增的秒时间戳 |
| elapsed | T | 首条动作后为真的布尔数组 |
| tcp | T × 4 × 3 | 每个来源相对于本身第一帧的 TCP 位移，mm |
| width | T × 4 | 各自相对第一帧的开度变化，mm |
| real_open、cmd_open | T | 真机实测和命令绝对开度，mm |

## 目标物体

`samples` 使用 5 Hz 网格选择真实曝光。每个文件提供动作哈希标量 `action`、毫秒时间戳 `ts[T]`、左右臂活动窗 `active[T,2]`、真实候选实例 `ids[K]`、`prompts[K]` 及 `feat[T,K+2S,11]`。用真机测量和命令确定活动窗，定义见[指标原理](metrics.md)。

feat 的前 K 列为真机候选，接着 S 列为 V1，最后 S 列为 MuJoCo。每个实例的 11 个数依次为掩膜面积、像素中心 u 和 v、相机坐标 X、Y、Z、深度中位绝对偏差、R、G、B 三通道中位数、有效深度像素数。三维坐标及深度偏差使用米。无观测时面积置零，不可用的坐标可置 NaN。

| 任务 | S | 每版仿真的列顺序 |
|---|---:|---|
| shiguan | 3 | 操作管、备用管、备用管 |
| grind_solid | 3 | 研钵、研杵、小碗 |
| align | 2 | 左散块、右散块 |

真机观测需要按任务预筛候选物体。研磨用 `white bowl` 和 `white pestle` 标识研钵和杵。原始主相机位置假设、面积筛选和重关联规则在 [motion.py](../r2s_eval/motion.py)。更换分辨率、桌面布局或相机位置后应重新校验。

插板按活动帧提供 `align/tcp.csv`，含 `case,object,i,Z,proj_u,proj_v,width_mm`。object 取 left 或 right，i 为从零开始的采样索引，Z 为主相机坐标系深度，单位米。左右腕候选分别写入 `wrist_left/raw.csv`、`wrist/raw.csv`，含 `case,i,delta_ms,id,area,valid_frac,mad,dist_mm,r,g,b,x,y,z`。mad 与距离以 mm 计，三维坐标已变换至主相机坐标系并以米计。没有补充腕部观测时保留表头。

## 关键交互与终局

见[事件登记、可判定条件和完整 JSON 示例](agreement.md)。`semantic_inputs.json` 通过 `definitions` 为所有来源定义相同的判据。每条真机轨迹在 `cases` 中只登记一次，再添加各版本的仿真观测。每项事件只需提供判定和证据引用，或给出未判原因。缺少整条仿真时仍保留真机记录。只有事件数据时，使用 `python -m r2s_eval agreement --input data/semantic_inputs.json`。

选择终局 `rule=features` 时，真机和仿真使用以下相同字段。判定入位时须确认指定目标和松爪后稳定性。

| 任务 | features 字段 |
|---|---|
| shiguan | received_fraction 为接收比例，seated 为布尔值 |
| grind_solid | grind_s 为秒数，grind_m 为米数，tray_fraction 为进入托盘的比例 |
| align | seat_count 为正确入位的件数 |

## 冻结输入

```bash
python -m r2s_eval lock --input data --output runs/input.lock.json
python -m r2s_eval check --input data --lock runs/input.lock.json
python -m r2s_eval run --input data --lock runs/input.lock.json
```

`check` 校验文件和协议摘要。跨表一致性、时间顺序及数值范围由 `run` 在计算过程中检查。
