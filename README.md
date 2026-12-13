# Real2Sim Eval

用相同的真机动作对比两版仿真。按轨迹配对，分别报告初始化、画面、物体运动与任务终局的差异。**4 个维度，12 项指标**，保留原始单位、可测样本数与配对置信区间。

当前协议适配 ARX2 双臂的试管、研磨和插板任务。也可以独立使用[视觉计算接口](docs/pixels.md)，给任意来源的 RGB、实例图和已配准深度打分。

## 快速体验

需要 Python 3.10+。基础安装只依赖 NumPy。合成示例无需视频、模型权重、GPU 或仿真器。

```bash
git clone --depth 1 https://github.com/LiweiCheng1203/real2sim_eval.git
cd real2sim_eval
python -m pip install .
python -m r2s_eval demo --output runs/demo
```

用浏览器打开 `runs/demo/index.html`。示例在本地生成两条虚构轨迹供每个任务使用，包含人为构造的图像测量值、物体与机械臂轨迹和终局事件。可以在 `runs/demo/demo-input/` 查看完整输入格式。演示数字只用于检查程序。

## 指标

| 维度 | 指标 | 采样与比较 |
|---|---|---|
| 门控 | 静态门控通过率 ↑ | 关键物体清单、初始穿透及静置 1.25 秒后的位移和功能转角 |
| 视觉 · 全局 | PSNR ↑、SSIM ↑、LPIPS AlexNet ↓ | 整段轨迹的全图，三视角等权 |
| 视觉 · 实例 | Object F1 ↑ | 逐帧可见实例轮廓一对一匹配，IoU ≥ 0.5 |
| 视觉 · 任务区域 | ROI SSIM ↑、RGB MAE ↓、可见表面 F1@10 mm ↑ | 主视角首帧的任务物体 |
| 物理 | TCP 位移误差 ↓、夹爪开度变化误差 ↓、目标物体位移 ADE ↓ | 以 mm 计。按有效臂或目标物体等权 |
| 语义 | 终局成败一致率 ↑ | 同时给出真机成功和失败时的复现率、不可判数量 |

[指标定义与公式](docs/metrics.md) · [输入格式](docs/inputs.md) · [从像素计算视觉指标](docs/pixels.md) · [评测参数](r2s_eval/protocol.json)

## 使用自己的数据

自行完成相机配准、动作回放和时间同步，再按[输入说明](docs/inputs.md)提供观测。可选择一个或多个支持的任务，轨迹数由输入目录决定。评分器使用 `V1` 和 `MuJoCo` 两个版本标识。命令行不会启动仿真器。

```bash
python -m r2s_eval run --input data --output runs/comparison
```

每次指定新目录，省略 `--output` 时使用 `runs/<UTC>/`。如需固定同一批输入，可用首轮生成的清单校验并复算。

```bash
python -m r2s_eval check --input data --lock runs/comparison/inputs.json
python -m r2s_eval run --input data --lock runs/comparison/inputs.json
```

| 生成文件 | 内容 |
|---|---|
| `index.html` | 离线报告，可检索轨迹并展开各项区间 |
| `scorecard.csv`、`scorecard.json` | 分任务和版本的指标均值、分母与覆盖率计数 |
| `cases.csv`、`views.csv`、`objects.csv` | 逐轨迹、逐视角与逐物体明细 |
| `paired_ci.csv` | V1 减 MuJoCo 的配对差和 95% 区间 |
| `inputs.json`、`protocol.json`、`manifest.json` | 输入摘要、评测参数和复算信息 |

## 开发与验证

```bash
python -m unittest discover -s tests -v
```

测试均使用合成数据。需要直接计算整图指标时安装 `python -m pip install '.[pixels]'`，首次使用 LPIPS 需要 AlexNet 权重。更换任务或相机布局时，请核对[任务目标和观测筛选](r2s_eval/motion.py)、[物体清单](r2s_eval/gate.py)及[成功判据](r2s_eval/semantic.py)。

本仓库的常规输出目录、输入目录和模型缓存均已加入 Git 忽略规则。请在分享前检查自行指定的输出路径。
