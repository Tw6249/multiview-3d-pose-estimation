# 多视角无标记视觉 → 人形机器人全身动作模仿

**四台同步 RGB 相机 → 人体三维骨架 → 按身体比例重定向 → 人形机器人全身跟随。操作者不穿戴设备，也不贴标记。**

目标机器人：宇树 G1 EDU（29 自由度，主要目标）、乐聚 Roban 2.2（21 自由度）。

*Markerless multi-view RGB → 3D human pose → whole-body motion imitation on humanoid robots (Unitree G1 EDU, Leju Roban 2.2).*

<p align="center">
  <img src="docs/media/roban_20261207/teaser.gif" width="100%" alt="左：手机实拍乐聚 Roban 2.2 跟随操作者，1× 速度；右：工作站同一时刻重建的操作者三维骨架">
</p>
<p align="center"><sub>
<b>乐聚 Roban 2.2 实机。</b>左：手机实拍，1× 原速；右：工作站同一时刻重建的操作者三维骨架。平衡与步态由机载 heft_pico 策略（厂商提供）完成。
<a href="docs/media/roban_20261207/demo_16x9.mp4">完整视频</a> · <a href="docs/media/roban_20261207/fig1_teaser.png">五个时刻对照图</a>
</sub></p>

## 实机结果：Roban 2.2 全身动作跟随

四台同步工业相机以 50 Hz 拍摄操作者。工作站三角化出 27 个人体关键点，再用关键点逆运动学求出 Roban 2.2 的 21 个关节角和根位姿参考，经 Wi-Fi 发送到机载中继，由机载 heft_pico 全身控制策略（厂商提供，未修改）执行。

![系统数据流](docs/media/roban_20261207/fig2_pipeline.png)

下表取自 2026-12-07 实机会话中最长的一段连续跟随（150.6 s，7,530 帧）。

| 项目 | 结果 | 说明 |
|---|---|---|
| 关节参考输出 | 7,509 / 7,530 帧（99.7%） | 其余 21 帧未输出新参考，机器人沿用上一参考；另有 1,814 帧（24.1%）至少一个肢体组沿用上一有效值 |
| 工作站单帧处理 | 中位 6.9 ms，p95 9.0 ms，最大 12.1 ms | 2D 姿态 + 三角化 + IK；不含曝光、图像传输、Wi-Fi 和机载控制 |
| 三角化视角数 | 4 视角 68%，3 视角 29%，2 视角 3% | 关键点 2D 重投影误差中位 3.3 px |
| 操作者躯干前倾 | 最大 47.8° | Roban 没有腰部俯仰关节，前屈由髋、膝屈曲近似 |
| Wi-Fi UDP | 34,696 个数据包，发送序号无跳变 | 整个中继会话（11.6 min） |

![统计](docs/media/roban_20261207/fig3_segment4.png)

局限：平衡、落脚和步态由机载 heft_pico 策略生成，本系统只提供运动学参考。尚未测量机器人实际关节相对参考的跟踪误差，也未测量从相机曝光到机器人动作的端到端时延；三维关键点没有与本场地的动捕真值比较。以上为单名操作者、单一场地、单次会话的记录，实验时现场有保护吊架、手柄接管和急停。

## 当前状态

| 功能 | 状态 | 说明 |
|---|---|---|
| G1 全身跟随主线：GMR + SONIC | 实机运行（吊架保护） | 行走踉跄、转身小碎步在真机和仿真中都能复现，根因未定位，见[步态诊断](g1_teleop/reports/2026-11-16-sonic-gait-shuffle-diagnosis.md) |
| G1 两视角腿部 MHE 路线 `r1 / r2 / r3` | 仅仿真验证 | 见[路线报告](g1_teleop/reports/2026-11-22-two-view-leg-mhe-routes.md) |
| G1 吊架自动归位 `home` | 未上真机 | 代替卸力后手动扶正 |
| G1 上下身解耦 `decoupled` | 未上真机 | 辅助模式：行走由宇树自带 ai 服务按速度指令生成，不来自人的腿部运动，不属于全身模仿 |
| G1 WiFi 模式（控制器在板载计算机） | 未在真机上上力 | |
| Roban 全身跟随：关键点 IK + heft_pico | 实机运行（吊架保护） | 见上节 |
| Roban 上肢 `arm`、站立演练 `stand-test` | 实机运行 | 见 [Roban 接入报告](g1_teleop/reports/2026-12-02-roban-wifi-teleop-bringup.md) |
| Roban 上下身解耦 `decoupled` | 实机试跑，未评估 | 辅助模式，同 G1 |

尚未测量或核对：相机曝光到机器人动作的端到端时延；Roban 关节相对参考的跟踪误差；G1 遥控器 `L2+B` 阻尼组合键在实机上的效果；控制器进程崩溃时电机的行为。

## 系统组成

```
4 × 海康 MV-CS020-10GC（PTP + Action 同步触发，50 Hz，2×2 binning）
  │
  ▼
perception_3d：YOLOX + RTMW 2D 姿态 → 多视角三角化 → 时域滤波 → 合理性门控 → 27 个三维关键点
  │
  ├─▶ G1 EDU：GMR 重定向 → 共享内存 seqlock 总线 → wbc_deploy（SONIC，50 Hz）→ 500 Hz 底层指令
  │
  └─▶ Roban 2.2：关键点 IK（21 关节 + 根位姿）→ 552 B UDP / Wi-Fi → 机载中继 → CycloneDDS → heft_pico（厂商）
```

工作站：Intel Core Ultra 7 270K Plus + RTX 5090，视觉和 G1 策略推理共用这一块 GPU。G1 的视觉进程（Python 3.11）和机器人控制进程（Python 3.10）分开运行，总线只保留最新一帧参考，不排队。Roban 的关键点 IK 在视觉进程内运行，机载中继是单文件脚本 [roban_wifi_relay.py](scripts/roban_wifi_relay.py)，不改动机载 CycloneDDS 配置。

| 模块 | 内容 |
|---|---|
| [`camera_rig/`](g1_teleop/camera_rig/) | 四路海康工业相机 PTP + Action 同步采集；棋盘格内参、外参、地面标定；全身覆盖率评估 |
| [`perception_3d/`](g1_teleop/perception_3d/) | 50 Hz；YOLOX + RTMW 提取 27 个关键点（默认 ONNX Runtime 后端 3A，可选 TensorRT 后端 3B），多视角三角化，时域滤波，人体合理性门控 |
| [`retargeting/`](g1_teleop/retargeting/) | 按操作员身高和骨长标定；G1 默认 GMR，Roban 用关键点 IK |
| [`bus/`](g1_teleop/bus/) | G1：共享内存 seqlock；Roban：552 B CRC-32 UDP（端口 `28766`） |
| [`wbc_deploy/`](g1_teleop/wbc_deploy/) | 500 Hz 安全状态机与上力前检查；G1 全身策略 SONIC；Unitree SDK2 DDS 通信；Roban heft 适配与仿真 |
| [`scripts/teleopctl.py`](scripts/teleopctl.py) | 统一操作入口：实验向导、后台任务管理、急停 |

坐标系、时间基准、消息契约和运行环境见 [g1_teleop/README.md](g1_teleop/README.md)。

## 运行一次实机实验

两台机器人都用 **`teleopctl`** 命令（兼容别名 `g1ctl`）。直接运行 `teleopctl` 会打开中文主菜单，跟着提示走即可。下面是向导的主要步骤；单独的命令、手动运行的入口和标定流程见 [docs/operations/command.md](docs/operations/command.md)。

### 每次实验前

1. 机器人挂在吊架上，吊绳拉紧；G1 遥控器或 Roban 手柄拿在手里；电源开关旁有人。
2. 不要在 GPU 上运行训练等大任务。
3. 关闭自动校时（需要管理员密码），否则相机拍照指令会对不准：

```bash
sudo timedatectl set-ntp false
```

实验全部结束后恢复：

```bash
sudo timedatectl set-ntp true
```

### 开始

用 VS Code 远程连接到实验室的 Linux 电脑，按 `` Ctrl+` ``（反引号键，在 Esc 下面）打开终端。

G1：

```bash
teleopctl g1
```

Roban：

```bash
teleopctl roban
```

### G1 向导

启动后先选三项（也可以写在命令里，如 `teleopctl g1 r1`、`teleopctl g1 --preview-s 0.5 --link wired`）：

- **控制路线**：`0` 默认主线（GMR + SONIC，回车默认）；`1/2/3` 为只在仿真中验证的两视角腿部 MHE 路线；`4` 为上下身解耦辅助模式（未上真机）。`teleopctl routes` 列出各路线的仿真指标。
- **SONIC 预瞄**：0.25 s（默认）/ 0.5 s / 1.0 s。预瞄越长，机器人比人慢得越多。
- **连接方式**：有线（控制器在本机，默认）/ WiFi（控制器在机器人板载计算机上，见下文“G1 WiFi 模式”）。

向导先检查自动校时、相机、GPU 和已有控制器，任何一项不通过都会停下并说明怎么处理；然后启动视觉推流（已在运行就直接用），再依次：

1. **只读探测**：读机器人状态，不上力。
2. **空跑检查**：加载策略，做和落地相同的上力前检查（包括手臂会不会碰到身体），不发力矩，约 5 秒。
3. **吊架归位或卸力**：机器人自带的 ai 服务还在运行时必须做，否则可以回车跳过。输入 `home` 自动释放 ai 并把 29 个关节归位到站姿，出现 `HOLD_STANCE` 后缓慢放低双脚着地，输入 `q` 结束（尚未在真机上运行）；也可以选择卸力，扶正手臂和腿后输入 `q`。
4. **落地**：把机器人放到地面，双脚承重、身体大致直立，吊绳略松但能接住，输入 `ground`。让做动作的人全身进入画面、静止站 10–15 秒。看到 `READY` 后输入 `yes`，机器人约 4 秒移到站姿，SONIC 接管平衡；站稳后输入 `e` 开始跟随，第一次先做小动作。上力前检查不通过时（比如手贴着大腿），向导会说明原因、不上力；调整后输入 `ground` 重试。
5. **结束**：输入 `x` 停止跟随，再输入 `q` 安全停机（吊绳接住）。向导显示这次运行的结果，并问是否停止视觉推流。

视觉丢失（遮挡、走出视野）时，机器人平稳停下、回到站姿；人重新被跟踪后 0.5 秒内自动恢复跟随，不需要按键。

### Roban 向导

向导依次做连接检查、让机器人在 AMP 下安全站好、开启视觉推流，然后停在安全待机，等你按 `e`。运行模式：

- `stand-test`：固定站立演练，不用相机，用来检查 heft_pico 的切入与回退；
- `arm`：只跟随上肢 8 个关节，下肢由 AMP 保持站立；
- `heft`：全身 21 个关节，由 heft_pico 执行，必须有吊架保护；
- `decoupled`：上下身解耦，下肢由 AMP 按人的速度和朝向行走，上肢跟随双臂（辅助模式）。

不写 `--mode` 时启动后再选，也可以直接指定：

```bash
teleopctl roban --mode heft
```

只读查询机载当前的控制器与手臂模式：

```bash
teleopctl roban --ctl list
```

配置在 [real_robot_roban.json](g1_teleop/configs/real_robot_roban.json)，默认目标机 `roban2`（`192.168.50.27`），可用 `--target` 切换。

### 运行中的按键

| 输入 | G1 | Roban |
|---|---|---|
| `yes` | 确认上力（只在控制器提示时发送） | — |
| `e` | 开始跟随（视觉必须在跟踪） | 开始跟随（无有效视觉参考时拒绝） |
| `x` | 停止跟随，2 秒平滑回到站姿 | 暂停，退回 AMP；推流和中继不断，可再按 `e` |
| `s` | — | 查询机载控制器状态 |
| `q` | 安全停机：回到站姿，慢慢卸力，最后软下去，吊绳要接住 | 退回 AMP 并安全退出 |
| `d` | 立即阻尼 | 立即退回 AMP 并退出 |

每一步只接受适用的按键，比如卸力时输入 `e` 会被拦下并说明原因。

### 紧急情况

首选硬件：G1 按遥控器 `L2+B`；Roban 按手柄 `X` 切回 AMP、`LB+B` 冻结双臂，或按机身急停。软件停止：在向导里按 `Ctrl-C` 或输入 `d`，或者在任何终端运行：

```bash
teleopctl d
```

G1 进入阻尼，Roban 退回 AMP。软件停止不能代替吊架保护绳和守在电源开关旁的人。

### 断线、状态和日志

各步骤都在后台 tmux 窗口里运行，终端或网络断开时控制器不会停。重新连上后：

```bash
teleopctl status
```

```bash
teleopctl attach
```

回到控制器窗口后，按 `Ctrl-b` 再按 `d` 离开。不要直接关掉控制器窗口：G1 会锁存阻尼退出，Roban 会退回 AMP 退出。

查看视觉推流的输出，按 `Ctrl-C` 退出：

```bash
teleopctl log stream -f
```

在浏览器里看画面和日志（只读，没有控制功能；VS Code 会自动转发端口 8765）：

```bash
teleopctl web
```

G1 每次运行的统计和逐拍日志写在 `outputs/g1_robot/real_<阶段>_<策略>_stats_<时间>.json` 和 `..._log_<时间>.jsonl`，包括每一拍所用的视觉帧编号、推理耗时、控制循环卡顿和垃圾回收记录。Roban 的视觉日志在 `outputs/g1_teleop/vision/live_roban_<时间>/`，中继输出在 `outputs/launcher/ctrl.log`。

### G1 WiFi 模式

控制器跑在 G1 的板载计算机上（`unitree@192.168.50.103`），本机通过 SSH 操作它，视觉参考用 UDP 无线发过去。向导会先把本机的 `g1_teleop/` 同步过去，每一步结束后把结果文件取回本机。设置在 [real_robot.json](g1_teleop/configs/real_robot.json) 的 `runner.wifi_session`。

第一次使用前设置免密登录。先生成密钥（一路回车）：

```bash
ssh-keygen -t ed25519
```

再把密钥装到板载计算机上，会要求输入一次它的密码：

```bash
ssh-copy-id unitree@192.168.50.103
```

注意：

- **G1 WiFi 模式还没有在真机上上过力。**
- 本机与机器人的连接中断约 10 秒，SSH 会断开，控制器随即进入阻尼（机器人软下去，吊绳要接住）。
- WiFi 断开时，`teleopctl d` 和向导里的按键都到不了机器人，只能用遥控器 `L2+B`（尚未在实机上核对）。

### 新电脑首次安装

实验室这台电脑已经装好，下面两步只在换新电脑时需要。安装 tmux：

```bash
sudo apt install -y tmux
```

在仓库根目录运行，把 `teleopctl` 和兼容别名 `g1ctl` 安装成命令：

```bash
ln -sf "$PWD/scripts/teleopctl.py" ~/.local/bin/teleopctl
```

```bash
ln -sf "$PWD/scripts/g1ctl.py" ~/.local/bin/g1ctl
```

Python 运行环境和测试命令见 [g1_teleop/README.md](g1_teleop/README.md)。

## 目录与文档

| 路径 | 内容 |
|---|---|
| [`g1_teleop/`](g1_teleop/) | 核心源码、配置（`configs/`）、命令行工具（`tools/`）、单元测试（`tests/`）与实验报告（`reports/`） |
| [`scripts/`](scripts/) | 操作入口 `teleopctl`（及兼容别名 `g1ctl`）、Roban 机载中继 `roban_wifi_relay.py`、环境搭建脚本 |
| [`tests/`](tests/) | 操作入口、启动器、会话向导与 tmux 任务的测试 |
| [g1_teleop/README.md](g1_teleop/README.md) | 模块契约、坐标系与时间基准、运行环境、测试命令 |
| [g1_teleop/reports/](g1_teleop/reports/README.md) | 当前配置与已知问题所依据的实验报告 |
| [docs/operations/command.md](docs/operations/command.md) | 全部操作命令与手动运行入口 |
| [docs/media/](docs/media/) | README 用到的动图、视频和图 |
| [AGENTS.md](AGENTS.md) | 项目约定与实验诚实性要求 |
| `outputs/`、`data/`、`local/`（git 忽略） | 本机运行环境、模型权重、标定采集、实机日志、生成物与个人资料 |

---

<sub>本仓库只含源代码、配置和报告，不含模型权重、数据集和第三方源码；移植代码（含第三方仓库）的来源见 [g1_teleop/PROVENANCE.md](g1_teleop/PROVENANCE.md)。本仓库自身的许可证尚未指定。</sub>
