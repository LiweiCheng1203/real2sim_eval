# 关键交互与终局一致性

按任务、样本组、版本和事件分别对照同一批真机轨迹。每次对照只使用原始下发动作。每条轨迹在一个事件内计一次，关键交互不加权并入终局。

## 1　预登记

在查看仿真结果前，为每个任务登记关键动作和 `outcome`。每项都写清发生条件 `condition`、观测时窗 `window` 和证据不足的条件 `insufficient`。真机与各版仿真共用这份定义。记录原始样本 ID、来源、用途、动作摘要、真机判定及对应的帧或状态。用 `group` 区分拟合、验证和测试。不要把用于调参的样本登记成独立测试。

```bash
# 生成三任务的完整合成样例
python -m r2s_eval demo --output runs/demo

# 只需事件文件。登记时可以尚未回放，保留所有真机样本，省略 sim
python -m r2s_eval agreement --input data/reference.json --output runs/before

# 补上 sim 后核对同一份登记，再给出分组统计
python -m r2s_eval agreement --input data/semantic_inputs.json \
  --registry runs/before/registry.json --output runs/after
```

`--registry` 可用于 `agreement` 和 `run`。它校验协议摘要、已用事件定义、任务、分组、样本清单、来源引用、动作 SHA-256、真机判定、原因和证据引用。改动任何一项都会中止评分。原始视频和标注内容需由数据提供者留档，程序只校验登记信息。完整评测还可用 [输入锁](inputs.md#冻结输入) 固定整批文件。

## 2　一次登记一条轨迹

完整评测从 `observations/semantics/semantic_inputs.json` 读入。独立命令可读任意位置的同格式 JSON。下例仅为合成格式示范，实际使用需替换动作摘要和证据引用。

```json
{
  "synthetic": true,
  "definitions": {
    "align": {
      "left_insert": {
        "rule": "insert",
        "condition": "左件进入指定孔且松爪后留稳。只碰孔口判失败",
        "window": "左件到达孔口至松爪后 0.5 秒",
        "insufficient": "无法判断是否进入指定孔或缺失松爪后的观测"
      },
      "outcome": {
        "rule": "label",
        "condition": "两件均进入对应目标并在松爪后留稳",
        "window": "两爪松开后的最后 0.5 秒",
        "insufficient": "任一目标终态被遮挡且无其他可信证据"
      }
    }
  },
  "cases": [
    {
      "task": "align",
      "case": "example-a",
      "group": "validation",
      "action_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "real": {
        "source": "synthetic/camera-a/example-a",
        "events": {
          "left_insert": {
            "features": {"entered_target": true, "stable_after_release": true},
            "evidence": "camera-a frames 71–86"
          },
          "outcome": {"success": true, "evidence": "camera-a frames 160–175"}
        }
      },
      "sim": {
        "V1": {
          "action_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
          "physics_pass": true,
          "events": {
            "left_insert": {
              "features": {"entered_target": false, "stable_after_release": false},
              "evidence": "state samples 71–86"
            },
            "outcome": {"success": false, "evidence": "state samples 160–175"}
          }
        },
        "MuJoCo": {"undetermined_reason": "回放未完成，缺少事件证据"}
      }
    }
  ]
}
```

- 每条记录只登记一次真机。两个仿真版本键为 `V1` 和 `MuJoCo`。有事件记录的版本必须提供同一个原始动作 SHA-256。重复轨迹、重复动作、未知版本、未登记的事件和冲突判定会报错。
- `rule=label` 读取按共同定义标注的布尔值 `success`。标注人员应对照三视角和原生状态，记录 `evidence`。程序无法凭一个布尔值复核视频内容。
- `rule=insert` 对两端执行 `entered_target AND stable_after_release`。进入错误目标、只触碰孔口或松手后滑出均失败。已明确未进入目标时可以省略松爪后的标志。时窗由任务登记，示例时长不作为通用阈值。
- `rule=features` 仅用于终局。对真机和仿真应用[相同的任务判据](metrics.md)。三任务的字段见[输入说明](inputs.md#关键交互与终局)。需要其他成功条件时，可按共同规则标注后使用 `label`。
- 单项证据不足时填 `{"reason":"松爪后被遮挡"}`。整条无证据可填 `undetermined_reason`。缺少某版本或事件会自动登记为缺测。已观察到动作未发生时应明确标为失败。缺失仿真时保留原始真机记录。
- `physics_pass` 记录独立物理核验。逐条核对初态、首次接触、关键动作、松手和终态，结合原生位姿、接触、支撑和图像检查异常。失败填 `false` 和具体的 `physics_reason`，无证据填 `null` 并说明原因。未提供时保留“未提供物理核验记录”。该字段由上游核验提供，程序不会自动判定视频中的物理异常。

## 3　如何读报告

设一组内原始轨迹数为 N。对每个版本、每个事件独立统计。

| 真机 | 仿真 | 计数 |
|---|---|---|
| 成功 | 成功 | TP |
| 失败 | 失败 | TN |
| 失败 | 成功 | FP，误成功 |
| 成功 | 失败 | FN，误失败 |
| 任一端未判 | — | 按侧记录数量和原因，保留在 N 中 |

- 可判对数 D = TP + TN + FP + FN。可判比例为 D / N，一致率为 (TP + TN) / D。两侧都未判时各侧各记一次，D 只减少一条。
- 成功复现率为 TP / 全部真机已判成功数。真机成功但仿真未判的轨迹仍进入该分母。另附失败复现率 TN / 全部真机已判失败数。分母为零时 JSON 使用 null、CSV 留空、页面显示横线。
- 同一份登记对各方法使用相同规则。直接比较版本时看 `common_n` 和 `common_agreement`，只比较真机与所有版本均可判的同一批轨迹。单版统计保留其全部可判配对。完整评测的终局配对区间也只使用共同样本。
- 物理核验与结果分开。真机可判且仿真缺失、证据不足、物理核验未通过或欠缺核验记录时，列入待解决清单。完整评测同时带入静态门控失败。已知成败保留在混淆计数中。每个事件可单独显示问题，验收按任务、组、版本、轨迹去重。

| 文件 | 用途 |
|---|---|
| `agreement.csv`、`agreement.json` | 分组混淆计数、分母、覆盖、一致率与复现率 |
| `event_definitions.csv`、`registry.json` | 共用事件定义及真机登记 |
| `events.csv` | 两侧逐事件判定、证据引用、未判原因、物理核验和共同样本标志 |
| `acceptance.csv`、`unresolved.csv` | 按组去重的验收统计和逐条待解决原因。独立模式没有静态门控输入，相关列留空 |
| `index.html` | 离线浏览统计和未判、待解决记录 |

完整评测的 `scorecard.csv` 和 `scorecard.json` 仍按任务及版本汇总。混合多个样本组时，使用 `agreement.csv` 查看各组，验收应分组报告。单独计算一致性时无需提供视觉和运动输入。

## 4　原有输入

仍支持按版本展开、只有 `real_success` 和仿真 `features` 的旧格式。可用 `real_success: null` 和 `real_undetermined_reason` 表示真机未判，仿真缺测填写 `undetermined_reason`。缺少分组时记为 `all`。历史模式只复算终局，报告中标为 `legacy`。无法从成败反推逐项事件、物理核验或两端标注规则是否相同。完整验收请按上面的登记格式补充原始证据。

协议 v1.2 改变了终局分母。旧版的共同样本口径可用 `common_agreement` 复核。旧锁不会自动升级，核对输入后再为新版生成锁。
