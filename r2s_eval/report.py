"""Self-contained, local HTML. The page has no remote resources."""

from html import escape

from .score import LOWER, METRICS

NAMES = {"align": "插板", "grind_solid": "研磨", "shiguan": "试管"}
TITLES = {
    "gate_pass_rate": "静态门控",
    "psnr_db": "PSNR · dB",
    "ssim": "SSIM",
    "lpips_alex": "LPIPS",
    "object_f1": "实例 F1",
    "roi_ssim": "区域 SSIM",
    "rgb_mae": "RGB MAE",
    "surface_f1_10mm": "表面 F1",
    "tcp_mm": "TCP",
    "width_mm": "开度变化",
    "target_motion_ade_mm": "物体 ADE",
    "outcome_agreement": "终局同判",
}
CSS = """
*{box-sizing:border-box}body{margin:0;color:#172e43;background:#f3f6f9;font:15px/1.55 system-ui,"PingFang SC",sans-serif}
main{max-width:1240px;margin:auto;padding:35px 24px}header{color:#f5fbff;background:#112d44;padding:28px;border-radius:14px}
header small{color:#9edbd3;letter-spacing:.1em}h1{font-size:29px;letter-spacing:.03em;margin:4px 0 12px}
nav{display:flex;gap:22px;flex-wrap:wrap;margin:20px 3px}a{color:#146462;text-decoration:none}
nav a{font-weight:650}section{margin:16px 0;padding:20px 23px;background:white;border:1px solid #dbe5ed;border-radius:13px}
h2{font-size:19px;margin:0 0 8px}p{margin:7px 0 13px;color:#51697c}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}
th,td{text-align:right;padding:8px 10px;border-bottom:1px solid #e6ecf1}td:first-child,th:first-child{text-align:left}
th{background:#edf3f7;color:#40596b;font-weight:600}tr:hover td{background:#edf8f6}
.win{color:#00665d;background:#e6f6f0;font-weight:bold}.bad{color:#a33911;background:#fff2e9}
summary{cursor:pointer;color:#125857;font-weight:650;padding:11px 3px}details{margin-top:6px}
small,footer{color:#536d81}td[colspan]{text-align:left}label{margin-right:16px}input{padding:7px;border:1px solid #b6cad4;border-radius:4px}
@media(max-width:680px){main{padding:12px}header,section{padding:15px}h1{font-size:23px}nav{gap:12px}}
"""


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def ratio(r, a, b):
    return f"{r[a]}/{r[b]}" if r[b] else "—"


def table(header, rows):
    def tr(row, tag):
        html = ""
        for item in row:
            value, style = item if isinstance(item, tuple) else (item, "")
            html += f'<{tag} class="{style}">{escape(str(value))}</{tag}>'
        return "<tr>" + html + "</tr>"

    return (
        '<div class="scroll"><table><thead>'
        + tr(header, "th")
        + "</thead><tbody>"
        + "".join(tr(r, "td") for r in rows)
        + "</tbody></table></div>"
    )


def section(title, note, body):
    return f"<section><h2>{escape(title)}</h2><p>{escape(note)}</p>{body}</section>"


def percent(x):
    return "—" if x is None else f"{x:.1%}"


def agreement_section(data):
    def scope(r):
        return [NAMES.get(r["task"], r["task"]), r["group"], r["version"]]

    def summary(rows):
        return table(
            [
                "任务",
                "组",
                "版本",
                "事件",
                "一致率",
                "可判/原始",
                "可判比例",
                "成功复现",
                "失败复现",
                "TP",
                "TN",
                "FP",
                "FN",
                "真机未判",
                "仿真未判",
                "共同可判",
                "共同一致率",
                "待解决",
            ],
            [
                [
                    *scope(r),
                    r["event"],
                    percent(r["agreement"]),
                    f"{r['decidable_n']}/{r['case_n']}",
                    percent(r["coverage"]),
                    f"{percent(r['success_recall'])} ({ratio(r, 'tp', 'real_success_n')})",
                    f"{percent(r['failure_recall'])} ({ratio(r, 'tn', 'real_failure_n')})",
                    r["tp"],
                    r["tn"],
                    r["fp"],
                    r["fn"],
                    r["real_unknown_n"],
                    r["sim_unknown_n"],
                    r["common_n"],
                    percent(r["common_agreement"]),
                    r["unresolved_n"],
                ]
                for r in rows
            ],
        )

    terminal = [r for r in data["agreement"] if r["event"] == "outcome"]
    stages = [r for r in data["agreement"] if r["event"] != "outcome"]
    pending = data["unresolved"]
    unknown = [r for r in data["events"] if r["agreement"] is None]
    details = summary(terminal)
    if stages:
        details += "<details open><summary>关键交互</summary>" + summary(stages) + "</details>"
    else:
        details += '<p class="bad">历史输入只提供终局。缺少关键交互标注，无法完成逐事件验收。</p>'
    details += (
        "<p>一致率取 (TP + TN) / 可判对数。成功复现率以全部真机成功为分母。"
        "两版对照请看共同可判数和共同一致率。横向滚动可查看混淆计数和两侧未判数量。</p>"
        "<details><summary>共用事件定义与观测时窗</summary>"
        + table(
            ["任务", "事件", "条件", "时窗", "证据不足"],
            [
                [
                    NAMES.get(r["task"], r["task"]),
                    r["event"],
                    r["condition"],
                    r["window"],
                    r["insufficient"],
                ]
                for r in data["event_definitions"]
            ],
        )
        + "</details>"
    )
    if unknown:
        details += (
            f"<details><summary>未判定事件 · {len(unknown)} 条版本记录</summary>"
            + table(
                ["任务", "组", "版本", "轨迹", "事件", "真机原因", "仿真原因"],
                [
                    [*scope(r), r["case"], r["event"], r["real_reason"] or "—", r["sim_reason"] or "—"]
                    for r in unknown
                ],
            )
            + "</details>"
        )
    details += (
        "<details open><summary>验收核对 · 每条轨迹按版本计一次</summary>"
        + table(
            ["任务", "组", "版本", "原始", "物理未判", "物理未通过", "静态门控未通过", "待解决"],
            [
                [
                    *scope(r),
                    r["case_n"],
                    r["physics_unknown_n"],
                    r["physics_failed_n"],
                    fmt(r["static_gate_failed_n"], 0),
                    r["unresolved_n"],
                ]
                for r in data["acceptance"]
            ],
        )
        + "<p>未提供物理核验记录或未完成核验的轨迹记入物理未判。各原因可能重叠。</p></details>"
    )
    details += f"<details><summary>验收待解决 · {len(pending)} 条轨迹与版本记录</summary>"
    if pending:
        details += table(
            ["任务", "组", "版本", "轨迹", "涉及事件", "原因"],
            [[*scope(r), r["case"], r["events"], r["reasons"]] for r in pending],
        )
    details += (
        "</details><p>真机可判时，仿真缺测、证据不足或物理核验未通过的轨迹按版本去重。"
        "物理问题单列，已知成败照常计分。</p>"
        '<a href="agreement.csv">分组统计</a>　<a href="events.csv">逐事件证据</a>　'
        '<a href="acceptance.csv">验收统计</a>　<a href="unresolved.csv">待解决清单</a>　<a href="registry.json">真机登记与判据</a>'
    )
    return (
        '<div id="events">'
        + section(
            "关键交互与终局一致性",
            "每个事件分别对照真机和当前版本。两端都有判定才进入该项一致率。",
            details,
        )
        + "</div>"
    )


def render(data, cfg, *, synthetic=False):
    title = "合成数据演示 · 仅用于验证计算流程" if synthetic else "同一条真实动作，两版仿真表现"
    if "scorecard" not in data:
        return (
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>Real2Sim · 一致性</title><style>{CSS}</style><main><header>"
            f"<small>{escape(cfg['id'])}</small><h1>{title}</h1></header>"
            + agreement_section(data)
            + "</main></html>"
        )
    rows, cases = data["scorecard"], data["cases"]
    n = sum(r["case_n"] for r in rows[::2])
    out = [
        f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Real2Sim · 配对评测</title><style>{CSS}</style><main><header>
<small>{escape(cfg["id"])}</small><h1>{title}</h1>
{n} 条成对轨迹　 ·　 {len(data["views"])} 路视频　 ·　 {sum(r["frames"] for r in rows):,} 帧　 ·　 12 项分列
</header><nav><a href="#events">关键交互与终局</a><a href="#cases">查询逐条结果</a><a href="#ci">配对差与区间</a>
<a href="scorecard.csv">汇总 CSV</a><a href="views.csv">分视角</a><a href="objects.csv">目标轨迹</a>
<a href="protocol.json">评测协议</a></nav>"""
    ]

    def identify(r):
        return [NAMES[r["task"]], r["version"]]

    out.append(
        section(
            "01　静态门控",
            "逐场景检查关键物体清单、初始穿透和无动作静置 1.25 s 后的位移与功能转角。未通过的轨迹仍参与研究对比。",
            table(
                ["任务", "版本", "通过", "通过率", "未通过的场景"],
                [
                    [
                        *identify(r),
                        ratio(r, "gate_pass_n", "case_n"),
                        f"{r['gate_pass_rate']:.0%}",
                        "、".join(
                            x["case"] for x in cases if not x["gate_pass"] and identify(x) == identify(r)
                        )
                        or "无",
                    ]
                    for r in rows
                ],
            ),
        )
    )

    def comparisons(fields):
        body = []
        for i, r in enumerate(rows):
            other = rows[i ^ 1]
            values = []
            for k in fields:
                v, w = r[k], other[k]
                win = v is not None and w is not None and (v < w if k in LOWER else v > w)
                values.append(
                    (fmt(v, 2 if k.endswith(("_mm", "_db", "_mae")) else 4), "win" if win else "")
                )
            body.append([*identify(r), *values])
        return table(
            ["任务", "版本", *[TITLES[k] + (" ↓" if k in LOWER else " ↑") for k in fields]], body
        )

    out.append(
        section(
            "02　视觉与可见几何",
            "前三项与实例 F1 使用全程三视角等权平均。后三项使用主视角首帧任务区域，表面 F1 的距离阈值为 10 mm。绿色表示同任务均值更优，统计区间见下方。",
            comparisons(list(METRICS)[1:8]),
        )
    )
    out.append(
        section(
            "03　物理响应 · mm",
            "TCP 与夹爪按活动臂等权。目标物体按真机与两版仿真共同可见时刻计算位移误差，先平均物体再平均轨迹。",
            comparisons(list(METRICS)[8:11])
            + "<details open><summary>物体与时间覆盖</summary>"
            + table(
                [
                    "任务",
                    "版本",
                    "有效臂",
                    "ADE 轨迹",
                    "合格/活动物体",
                    "合格真机/全部活动帧",
                    "本版可见",
                    "三方共同帧",
                ],
                [
                    [
                        *identify(r),
                        f"{r['active_arms']}/{2 * r['case_n']}",
                        ratio(r, "motion_cases", "case_n"),
                        ratio(r, "eligible_objects", "active_objects"),
                        ratio(r, "admitted_real_frames", "active_frames"),
                        r["sim_observed_n"],
                        r["paired_frames"],
                    ]
                    for r in rows
                ],
            )
            + "</details>",
        )
    )
    out.append(agreement_section(data))
    out.append(
        '<section id="cases"><h2>逐条核对</h2><p>横向滚动查看更多列。破折号表示缺少可比较的数据。</p>'
        '<label>筛选 <input id="search" type="search" placeholder="轨迹编号、任务或版本"></label>'
        '<a href="cases.csv">完整逐条表</a>'
    )
    labels = {True: "成功", False: "失败", None: "—"}
    body = []
    for r in cases:
        state = r["outcome_agreement"]
        note = r["semantic_reason"] or ("一致" if state else "不一致")
        body.append(
            [
                r["case"],
                *identify(r),
                (r["gate_failures"] or "通过", "" if r["gate_pass"] else "bad"),
                labels[r["real_success"]],
                labels[r["sim_success"]],
                (note, "" if state else "bad"),
                fmt(r["target_motion_ade_mm"], 2),
                r["paired_frames"],
                fmt(r["tcp_mm"], 2),
                fmt(r["width_mm"], 2),
                *[fmt(r[k]) for k in list(METRICS)[1:8]],
            ]
        )
    out.append(
        table(
            [
                "轨迹",
                "任务",
                "版本",
                "门控",
                "真机",
                "仿真",
                "同判",
                "ADE",
                "共同帧",
                "TCP",
                "开度变化",
                *[TITLES[k] for k in list(METRICS)[1:8]],
            ],
            body,
        )
        + "</section>"
    )
    out.append(
        '<section id="ci"><h2>配对差 · V1 减 MuJoCo</h2><p>终局只使用共同可判轨迹。各任务内部按轨迹对重抽样 '
        + f"{cfg['bootstrap']['replicates']:,} 次。区间反映轨迹抽样波动，未计入测量偏差和多重比较。比例按 0–1 表示。</p>"
    )
    for task in cfg["tasks"]:
        deltas = [r for r in data["paired_ci"] if r["task"] == task]
        if not deltas:
            continue
        out.append(
            "<details><summary>"
            + NAMES[task]
            + "</summary>"
            + table(
                ["指标", "优向", "轨迹对数", "差值", "95% 下界", "95% 上界"],
                [
                    [
                        TITLES[r["metric"]],
                        "低" if r["better"] == "lower" else "高",
                        r["n"],
                        fmt(r["v1_minus_mujoco"]),
                        fmt(r["ci_low"]),
                        fmt(r["ci_high"]),
                    ]
                    for r in deltas
                ],
            )
            + "</details>"
        )
    out.append("""</section><footer>解释结果时请同时核对配对分母、传感器标定和目标物体的观测覆盖。</footer>
<script>document.getElementById('search').oninput=function(){
const term=this.value.trim().toLowerCase()
for (const row of document.querySelectorAll('#cases tbody tr')) row.hidden=!row.textContent.toLowerCase().includes(term)
}</script></main></html>""")
    return "\n".join(out) + "\n"
