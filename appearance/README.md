# RoboSimReady 示范外观评测

[论文表 S4 与附录 E](https://arxiv.org/html/2612.00957v1) 描述四组 PSNR、SSIM 和腕部深度 AbsRel。[官方代码](https://github.com/RoboSimReady/code/tree/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/demos) 固定在 7f2aa14。这里把示范外观协议适配到 ARX2 双臂、一个主相机和两个腕部相机。相机参与过场景构建，数值仅供同一批回放配对比较，无法直接与论文的独立留出视角榜单横比。

## 结果怎么读

在 wujie-pro5000 的 `/mnt/data/clw/project/real2sim_eval/results/robosimready_check_20261212/appearance/` 打开 index.html。点击任务、样本、物体和阶段可看真机与两版的画面，暗区不计分，支持放大。图片为压缩预览，评分使用无损仿真缓存和真机原视频解码帧。CSV 中 V1 对应发布版，MuJoCo 对应独立场景。PSNR、SSIM 和外观分越高越好，AbsRel 越低越好。

- table_s4.csv 为主结果。paired.csv 逐条给出 V1 减 MuJoCo 的差值。每项任务取上一轮交互评测的 10 条真机成功演示，三项共 30 对。试管、研磨各有 10 对 V1 领先，插板有 8 对 MuJoCo 领先。
- summary.csv、episodes.csv、frames.csv 依次给出汇总、轨迹和单次区域计分。logged 为主表。native_wrist 换回原回放的仿真腕部相机，主相机沿用 logged，frames 中不重复导出。zero_shift 使用真机腕部位姿并关闭平移修正。关闭修正后各任务均值的领先方向不变，插板两版的差距从 1.70 分增到 7.64 分。
- audit.csv 有原动作、原渲染流和真机 IR 文件的 SHA-256、时间差、平移量与原视角复渲染检查。depth_coverage.csv 记录有效参考像素数和其中的仿真缺失数。CSV 空白为没有可用值。
- 逐像素独立复核在 check_pixels.py 中进行，区域投影共用，使用 OpenCV 方窗和 float64 另算分数。verify.py 仅需 Python 标准库，可从解压后的 CSV 重算表 S4 和逐条差值。运行 `python3 verify.py 路径`，路径指向有 frames.csv 等文件的目录。

## 计算口径

1. 读取上一轮 interaction/six 的 manifest.json、episodes.csv 及 robot/。对照原动作、场景、轨迹和每个渲染流的摘要。视觉帧使用封存的原始动作回放，V1 保留修正过初始位姿的 7 条成功演示。末态可能与求接触力的重跑有差异。上一轮 archive_audit.csv 中 V1 的 shiguan/P022 在封存轨迹上 M3 通过，重跑后未过。
2. 根据真机编码器和标定正运动学得到指垫中心近似值，沿用上一轮的关节与夹宽标定。调用原始 contact_events 和 film_steps。每次搬运取开头、夹稳、夹稳与开始松手之间的索引中点、编码器倒数第二个记录，匹配各相机最近的 RGB 曝光。最大取帧时间差 50 ms，仿真边界保持时差最大 33 ms。
3. shiguan 的右手抓取、左手松开组成一次搬运，使用两个腕部视角。grind_solid 和 align 分别按左右臂的两次搬运取各自的腕部相机。主相机每次搬运独立取四帧，所以同一轨迹开头和结尾会各用于两次搬运。总共 400 个唯一的真机画面和相应的两版渲染画面。每轨迹按有效帧汇总，两版共享完全相同的计分区域。
4. 使用真机关节插值和同一份标定在每个曝光计算相机位姿。投影两臂可视网格，半分辨率下膨胀 3 次。原函数 view_shift 根据真机画面和投影决定单一平移，全程不用仿真画面估计平移。按每视角的唯一关键帧确定一组偏移。21/60 路腕部至少一轴达到 ±12 px 搜索上限。保留上游的循环平移。模拟器使用各自原生渲染器，在相同记录位姿下重新绘制腕部画面，同时在原生相机位姿下复现缓存以检查图像和深度。主相机始终固定，直接读取缓存。
5. RGB 以 320×240 计分。真实 RGB 采用 PIL 缩小，仿真 RGB 与深度隔点取样。通过 real_region 和 object_regions 生成针孔投影框，再映射到相同的 D405 畸变像素栅格。腕部取真机抓取及放置点各半边长 8 cm 的立方体投影并集。主相机的 scene 取整幅，moved 仅在夹稳前和开始松开后取物体区域，半边长为 max(夹宽的一半, 1 cm) + 1 cm。target 取松手点下方 10 cm 立方体。所有区域均去掉机器人。投影框有角点距相机光轴方向小于 5 cm 时按原函数跳过。无有效面积时不计分。有效腕部帧分别为试管 70/80、研磨 40/80、插板 60/80，研磨只计首尾。每条轨迹四个组件都能计算。
6. 使用原 held_out。PSNR 按有效 RGB 像素的均方误差计算。SSIM 对三通道均值使用 7×7 窗，先用真机值填充非计分像素，再在区域外接矩形中求平均。四项 SSIM 先在轨迹内平均有效帧，再跨轨迹等权平均。Appearance 等于四项 SSIM 均值乘 100。PSNR 和深度不参与此分数。
7. D405 没有论文 DROID 的 ZED 左右 RGB 对。主深度列 sad_absrel 使用原 stereo_depth 在同步校正的左右 IR 上做半分辨率 9×9 SAD 块匹配，使用设备焦距和 0.018 m 基线，保留原始视差范围和左侧 96 像素无效带。没有假装使用 RGB 左眼同源校验，改为对照每帧左右 IR、RGB 时间戳、序号和流长度。另一列 fs_absrel 用已建 FoundationStereo ViT-L 深度。两种参考均按标定的 IR 到 RGB 变换对齐，校正光轴深度。二者都含估计误差，透明表面尤其需要谨慎。每帧在有效像素上取 |Zsim−Zref|/Zref 的中位数，无仿真表面计 1，参考像素少于 16 则跳过。按轨迹内有效帧均值、轨迹间中位数汇总。SAD 的腕部帧有 168 个有效，FS 有 170 个。
8. 这套结果不直接比较动态物理参数。RGB、位置、遮挡和背景都会改变分数。腕部看不到投影框时没有评分，物体框是按机器人位置确定的邻域，不等同于 SAM 轮廓。

## 复现

服务器代码目录为 `/mnt/data/clw/project/real2sim_eval/appearance`。依赖同一项目的 eval_sink.py、metrics.py、render_mj.py、adapters、已核验的原生视频缓存和上一轮 interaction/six 机器人日志，运行环境为原服务器已有的 Python、EGL、V1 渲染器、D405 数据挂载。脚本不会修改上游场景或重新进行物理求解。

- 上游文件已在服务器 pinned/。若重新检出，执行 `python3 fetch_local.py /本地/RoboSimReady/code` 从固定提交复制并核对三个文件。
- 在服务器项目根目录可执行 `bash appearance/run.sh score` 使用已提取的无损输入重算表格和报告。结果目录已有同名导出会更新。只查表可运行 `python3 appearance/verify.py results/robosimready_check_20261212/appearance`。
- 完整重算时设定新的工作目录，例如 `O=$(mktemp -d "$PWD/results/robosimready_check_20261212/appearance-XXXXXXXX") bash appearance/run.sh all`，保持与 interaction 文件夹同级。prepare.py、project.py 和渲染步骤按已完成文件跳过。若修改原输入，应改用新目录。默认顺序执行各阶段。
