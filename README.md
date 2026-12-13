# Real2Sim 评测 · ARX2 v1.0

在同一批真机动作上比较 V1 和 MuJoCo。覆盖 shiguan、grind_solid、align 各 20 条 VAL，输出 4 个维度、12 项指标。**各项保留原单位，不合成总分。** 本次口径由 [protocol.json](r2s_eval/protocol.json) 和 [评分入口](r2s_eval/score.py) 定义。

## 直接运行

在 pro5000 运行下列命令。离线包解压后在包内根目录运行第二行即可。快速复算需要 Python 3.10+ 和 NumPy 1.24 至 2.x，服务器自带的 python3 可用。

```bash
cd /mnt/data/clw/project/real2sim_eval
python3 -m r2s_eval run
```

程序先核验 667 个文件及协议的 SHA-256，再从逐帧视觉记录、静置观测、机器人状态、物体观测和终局事件计算结果。运行结束会打印 `runs/<UTC>/index.html` 的路径。每次创建新目录，已有结果保持原样。单独安装命令行工具可运行 `python3 -m pip install .`，之后用 `r2s-eval run --input /path/to/results`。

| 维度 | 指标 | 如何取样 |
|---|---|---|
| 门控 | 静态门控通过率 ↑ | 关键物体清单，初始穿透 ≤1 mm，静置 1.25 s 后位移 <10 mm、功能转角 <5° |
| 视觉 · 全局 | PSNR ↑、SSIM ↑、LPIPS AlexNet ↓ | 三视角整图，全程每帧，逐视角等权 |
| 视觉 · 实例 | Object F1 ↑ | 三视角全程逐帧，轮廓 IoU ≥0.5 一对一匹配 |
| 视觉 · 任务区域 | ROI SSIM ↑、RGB MAE ↓、可见表面 F1@10 mm ↑ | 主相机首帧。2D 使用真机区域，3D 使用各自任务物体的可见点 |
| 物理 | TCP 位移误差 ↓、夹爪开度变化误差 ↓、目标物体位移 ADE ↓ | 均以 mm 计。前两项按活动臂等权，第三项只看任务目标和三方共同可见时刻 |
| 语义 | 终局成败一致率 ↑ | 真机成功、失败分列复现数和分母，任一版本不可判则两版同时移出该项 |

门控失败仍参与这批研究对比。门控只涉及初始化和无动作静置。主流程不检查动态穿透，不计算 Contact Agreement 或 Unexpected Contact Rate。语义沿用原核心判据，包括研磨不要求归杵。详见[计算定义和适用范围](docs/metrics.md)。

## 复现与检查

```bash
python3 -m unittest discover -s tests -v
python3 -m r2s_eval check
python3 -m r2s_eval run --output runs/my-check
python3 scripts/check_benchmark.py runs/my-check
```

`--output` 需指定未使用的目录。最后一行独立对照 [逐例基准](benchmarks/arx2-v1/expected_cases.csv) 与 [分母基准](benchmarks/arx2-v1/expected_support.csv)，检查 120 条版本记录、6 组 × 12 项均值和输出哈希。计算程序不会读这些预期分数。只有源代码时可单独运行单元测试，实测复算还需要服务器或离线包里的 `results/`。输入清单见 [arx2_val.json](r2s_eval/arx2_val.json)。

| 输出 | 用途 |
|---|---|
| `index.html` | 离线报告，可搜索样本和查看各任务配对区间 |
| `scorecard.csv`、`scorecard.json` | 6 组结果、分母、有效臂数和运动覆盖 |
| `cases.csv` | 120 条轨迹与版本记录，含门控失败原因、语义判定、动作哈希 |
| `views.csv` | 360 路视频、328,116 帧的分视角统计 |
| `objects.csv` | 100 个候选目标窗口，包含未活动、未达可测要求的目标 |
| `paired_ci.csv` | 36 个 V1 减 MuJoCo 的配对差与 95% 区间 |
| `inputs.json`、`protocol.json`、`manifest.json` | 实际输入、协议、运行环境、评分源码和输出的摘要 |

### 本批验证结果

下表给出门控、物理和语义的复现检查点。完整 12 项及覆盖数见[六组结果](benchmarks/arx2-v1/scorecard.csv)。

| 任务 | 版本 | 门控 | TCP mm | 开度变化 mm | 目标 ADE mm | 终局同判 |
|---|---|---:|---:|---:|---:|---:|
| 试管 | V1 | 19/20 | 11.70 | 3.14 | 49.06 | 14/19 |
| 试管 | MuJoCo | 20/20 | 11.14 | 3.95 | 67.71 | 15/19 |
| 研磨 | V1 | 20/20 | 14.87 | 4.89 | 46.59 | 18/20 |
| 研磨 | MuJoCo | 20/20 | 14.52 | 4.69 | 61.56 | 16/20 |
| 插板 | V1 | 20/20 | 6.32 | 7.79 | 12.08 | 14/20 |
| 插板 | MuJoCo | 15/20 | 10.45 | 1.78 | 22.97 | 10/20 |

试管 P090 无接收杯，终局两版共同可判 19 条。研磨 G103 的目标轨迹观测不足，该任务 ADE 采用 19 条。两例的其余可用指标均保留。空值在 CSV 中留空，在 JSON 中为 null。

### 仓库导航

- [原始数据、重提取及新实验接入](docs/rebuild.md)说明如何从真机 RGB、SAM、深度、LZ4 渲染和仿真记录重算，包括不依赖旧临时环境的 pro5000 命令。
- [r2s_eval](r2s_eval/) 为当前评分程序。[tests](tests/) 为边界与配对测试。[scripts](scripts/) 包含基准比对和数据提取入口。
- [原始场景评测记录](LEGACY_D1.md)、[framework](framework/)、[motion_pilot](motion_pilot/) 和 [convergence](convergence/) 保留已有数据提取实现和历史实验。其中候选表、阈值扫描与对照试验仅供追溯。

真机深度与实例来自 FoundationStereo 和 SAM 3，部分相机参与过建模，VAL 用于诊断和调参。当前结果适合对这批场景定位差异，推广到其他任务还需独立验证。
