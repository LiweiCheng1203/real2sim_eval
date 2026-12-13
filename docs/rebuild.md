# 从数据到报告

## 快速复算

Git 保存评分与提取代码、协议、输入哈希和回归对照。服务器工作树及离线包另有 `results/` 数据。默认入口 `python3 -m r2s_eval run` 不连接网络、不反序列化 pickle，不需要 CUDA。输入只有下表所列的 667 个文件，合计 59,833,674 字节。

| 相对 results/ 的路径 | 文件数 | 内容 |
|---|---:|---|
| streams/任务/样本/相机/{verified.json,v1.csv.gz,mujoco.csv.gz} | 540 | 曝光计时、来源摘要、两版逐帧图像测量与匹配计数 |
| framework_20261212/gate/{inventory,gate_objects}.csv | 2 | 关键物体清单与 739 条刚体静置观测 |
| framework_20261212/surfaces.csv | 1 | 主视角首帧区域、双向可见点命中比例 |
| framework_20261212/phys_extra/traces/任务/样本.npz | 60 | 双臂时间、开度及相对 TCP 轨迹，通道依次为真机、V1、MuJoCo、命令 |
| framework_20261212/samples/任务/样本.npz | 60 | 约 5 Hz 的图像索引、活动窗、真实候选和仿真目标特征 |
| motion_pilot_20261212/{align/tcp.csv,wrist/raw.csv,wrist_left/raw.csv} | 3 | 插板两侧的 TCP 投影和腕部观测 |
| framework_20261212/semantics/semantic_inputs.json | 1 | 真机成败标注、任务事件、可判性、动作与来源哈希 |

离线包不含源视频、场景资产、模型权重或引擎。需要查看逐帧像素或改变冻结的图像测量时使用以下服务器路径。原始数据含项目自身的 Python 序列化轨迹，仅在受信任的数据上使用原始提取器。

## pro5000 原始提取

```bash
cd /mnt/data/clw/project/real2sim_eval
bash scripts/pro5000.sh pixels
```

这个命令在 CPU 上从三任务各一条样本的三视角首帧读取 RGB、深度和实例，逐项比较 18 对原始图像的 PSNR、SSIM、LPIPS 和实例计数。数值容差为 0.0002，计数要求相等。脚本优先使用本机已有 Python 3.11 运行库，缺失时从 `/mnt/data/clw/inference/real2sim_5tasks_masks_20261211/sam3_env.tar` 解到私有临时目录，退出后只清理自身临时目录。无需改动其他项目的虚拟环境。

以下命令从静置记录、真机数据、仿真渲染缓存、轨迹和终局回执重建输入。全帧图像记录默认复用。始终指定新目录，不会覆盖既有结果。

```bash
set -e
job=$(mktemp -d "$PWD/runs-rebuild.XXXXXXXX")
bash scripts/pro5000.sh refresh --output "$job/inputs"
python3 -m r2s_eval lock --input "$job/inputs" --output "$job/input-lock.json"
python3 -m r2s_eval run --input "$job/inputs" --lock "$job/input-lock.json" --output "$job/report"
python3 scripts/check_benchmark.py "$job/report"
```

只重提取个别项可附加 `--parts gate,robot,semantic,motion,roi` 的任意子集。未指定的部分复制已核验的封存输入。新提取的来源路径、文件头或压缩时间可能改变字节摘要。`lock` 仅记录新快照，校验分数使用独立基准表。默认哈希校验失败时，请先查明发生变化的文件，避免直接用新快照掩盖意外变化。

### 全帧像素重算

若要从已渲染画面重算全帧测量，另行运行 GPU 入口。命令在指定的一张卡上串行处理 180 个相机序列，每个序列同时计算两版。建议在空闲 GPU 上运行。请保证 GPU 环境有可用的 CUDA 驱动、C++17、liblz4、TorchMetrics 1.6.3、AlexNet 权重以及 [原始评测说明](../LEGACY_D1.md) 中的编译产物。pro5000 已有 `.deps`、`.weights` 和 `build`。新建环境可依照该说明恢复依赖。源视频或场景改变时不得混用此处的旧缓存。

```bash
set -e
job=$(mktemp -d "$PWD/runs-rebuild.XXXXXXXX")
CUDA_VISIBLE_DEVICES=0 bash scripts/pro5000.sh frames "$job/images"
bash scripts/pro5000.sh refresh --ledgers "$job/images" --output "$job/inputs"
python3 -m r2s_eval lock --input "$job/inputs" --output "$job/input-lock.json"
python3 -m r2s_eval run --input "$job/inputs" --lock "$job/input-lock.json" --output "$job/report"
python3 scripts/check_benchmark.py "$job/report"
```

`frames` 调用 [evaluate.py](../evaluate.py)、[metrics.py](../metrics.py) 和 [objects.cc](../objects.cc)。沿用原提取器保留的额外图像诊断列不会进入当前主表。`--ledgers` 要求源数据、仿真来源和曝光元数据与本批一致。单路调试可在 `frames 新目录` 后加 `--only shiguan/P010/base_0`，单路输出不能替代全量输入。

### 数据绑定

- [原始渲染与静置实验](../LEGACY_D1.md) 记录如何使用 [V1 试管](../adapters/v1_shiguan/README.md)、[V1 研磨](../adapters/v1_grind/README.md)、[V1 插板](../adapters/v1_align/README.md) 与 [MuJoCo](../render_mj.py) 适配器。当前主流程比较同一动作的已归档求解状态，未重新求解全部动作。
- 真机数据位于 `/mnt/data/clw/datasets/real2sim_5tasks`，RGB 在 raw，深度在 depth，实例在 masks，成败标注在 index/real_outcomes.json。仿真 LZ4 缓存默认在 `/mnt/data/clw/inference/real2sim_eval_20261212/cache`。各引擎保存 RGB、可见光轴 Z 和实例 ID。
- V1 绑定 `/mnt/data/clw/scenes/POLICY_ROLLOUT_V1_MERGED_FIT_VAL_20261212.json` 对应的 whole_scene_three_view_v1_20261211。发布目录后来更新了准入文件，采集器依原始发布 SHA-256 在当前目录及其 archive 下查找匹配清单，无法确认版本时中止。重新提取会把匹配的发布文件也写入来源记录。
- MuJoCo 使用 `/mnt/data/clw/scenes_mujoco4` 下的 `shiguan/refinement_03/experiments/rack_pegs`、`grind_solid/iteration_01/runs` 和 `align_v3/runs`。静态检查读取已封存的 V1 和 MuJoCo 静置记录，并复做 MuJoCo 的 1.25 s 静置来核对功能转角。
- 首帧区域与主视角观测由 [measure.py](../framework/measure.py) 和 [surface.py](../framework/surface.py) 生成。插板另用 [tcp_check.py](../motion_pilot/tcp_check.py) 及 [wrist.py](../motion_pilot/wrist.py)。终局来自 [semantic.py](../framework/semantics/semantic.py)，机器人轨迹来自 [response.py](../framework/phys_extra/response.py)。

## 接入其他实验

当前提取器按本批 60 条 ARX2 数据的相机、任务、引擎与目录设计。新场景应在独立工作树刷新渲染和静置来源，逐例核对真机关键物体、相机坐标、动作 SHA-256 和时间同步。对新任务要补充 `gate.py` 的物体清单、`motion.py` 的操作对象与跟踪约束、`semantic.py` 的终局事件及 `framework/surface.py` 的区域定义。像素范围与 5 Hz 特征布局依赖当前标定。调整协议应更改版本并建新锁文件，禁止把旧基准的 60 条结果当作新任务真值。

本批独立回归依据来自历史 convergence_20261213/cases.csv、scorecard.csv 与 metric_review_20261213/case_evidence.csv。仓库以 [expected_cases.csv](../benchmarks/arx2-v1/expected_cases.csv) 保存逐条对照列，以 [expected_support.csv](../benchmarks/arx2-v1/expected_support.csv) 保存共享分母。测试绝对容差 1e-7，缺测位置也需一致。
