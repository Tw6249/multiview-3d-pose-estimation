# 常用命令（2026-12-02 统一入口 `teleopctl`：G1 EDU + Roban 2.2）

一次真机实验只需要 `teleopctl g1`（G1 EDU，旧别名 `teleopctl go` / `g1ctl go` 均兼容）或 `teleopctl roban`（Roban 2.2），步骤见 [README.md](../../README.md)「运行一次实机实验」。本文件列出它用到的单独命令和背后的命令行入口，供调试时用。

## 0. 统一操作入口 `teleopctl`（终端，兼容 `g1ctl`）与只读监控页

**停止机器人不依赖任何电脑界面：首选硬件手柄（G1: 遥控器 `L2+B`；Roban: 手柄 `X` 切回 `amp` / 机身急停）**。
软件停止是 `teleopctl d`（等价 `python3 scripts/teleopctl.py d`），任何终端都能用，不经过浏览器或 HTTP（对 `teleopctl g1` / `teleopctl roban` / `teleopctl ctrl` / `teleopctl limp` 启动的控制器/中继均有效）。吊架保护绳和专人守着电源开关始终是最后一道防线。

前提：装好 tmux（`sudo apt install tmux`）。所有任务都在专用 tmux 服务（`tmux -L g1`）的同名窗口里运行：SSH 或 VS Code 断开不影响任务，重新连上后用 `teleopctl attach` 接回。

```bash
cd /home/pku/projects/multiview-3d-pose-estimation
# 已软链到 ~/.local/bin/teleopctl（兼容别名 ~/.local/bin/g1ctl）

teleopctl                            # 交互式中文主菜单（含 G1 EDU 路线与 Roban 2.2 入口 `r`）
teleopctl help                       # 分组列出全部命令（`teleopctl <命令> -h` 看该命令的参数；帮助与报错均为中文）
teleopctl g1 [r1|r2|r3|decoupled]    # G1 EDU 完整实验向导（0–3 全身主线 / 4 上下身解耦辅助模式；兼容 `teleopctl go`）
teleopctl home [--mode stance|ai]    # G1 自动归位（模仿 Roban：吊架避碰自动归位 29 关节至站姿 HOLD_STANCE，无须手掰；或恢复 ai 站立）
teleopctl roban [--mode arm|heft|decoupled]    # Roban 2.2 控制向导（免密 SSH + 推流 + e/x/s/q/d 交互中继）
teleopctl roban --ctl list           # 只读查询 Roban 板载控制器与手臂模式
teleopctl routes                     # 查看 G1 全部路线（0–3 全身 + 4 上下身解耦）对比与一行命令
teleopctl status [--detail]          # 各任务状态、控制器阶段、视觉状态与下一步建议；--detail 附完整命令与数据通道
teleopctl probe                      # G1 只读探测 2 s（不发 LowCmd）
teleopctl stream [r1|r2|r3|roban]    # 视觉推流（G1 默认 gmr；roban 走 552 B Wi-Fi UDP 到 :28766）
teleopctl free-cams                  # 释放相机：停止推流/预览/标定采集并等待退出；控制器运行时拒绝停推流
teleopctl ctrl --release-mode        # G1 真机吊架 pd_reference，第一次上力时释放 ai；启动后自动进入控制器窗口
teleopctl g1 --preview-s 0.5 --link wifi   # 直接指定；G1 WiFi 首次前先 ssh-copy-id unitree@192.168.50.103
teleopctl ctrl --ground [--route r1|r2|r3|auto]   # 只启动 G1 落地控制器（--route 自动配对策略和总线；auto 自动匹配当前推流）
teleopctl ctrl --decoupled           # G1 上下身解耦模式（辅助：ai 跟踪比例速度与方向 + rt/arm_sdk 14-DoF 双臂）
teleopctl ctrl --sim                 # G1 演练：本地 DDS 仿真（--target sim），不连真机
teleopctl limp                       # G1 传统卸力（零力矩手动扶正，仅吊架；推荐改用 `teleopctl home`）
```

**控制器窗口里**直接输入后回车：G1 为 `yes` 确认上力 → `e` 开始跟随 → `x` 停止跟随 / `q` 安全停机；Roban 为 `e` 开始跟随 → `x` 暂停回 `amp` → `s` 查状态 → `q` 安全退出；两台机器人按 `d` 均立即急停。
按 `Ctrl-b` 再按 `d` 离开窗口（控制器继续运行），`teleopctl attach` 回到窗口。**不要直接关掉控制器窗口**：
关窗口会让控制器/中继收到 SIGHUP，G1 会锁存阻尼退出、Roban 会安全退回 `amp` 退出。

从任何其他终端：

```bash
teleopctl d                          # 立即急停（G1 阻尼 / Roban 安全退回 amp，无确认）
teleopctl key q                      # 也可发 yes / e / x / s / q；yes 只在 G1 控制器提示时才会发送
teleopctl stop ctrl                  # 发 Ctrl+C；teleopctl stop all 停全部任务
teleopctl log ctrl -f                # 跟踪日志（outputs/launcher/<任务>.log）
teleopctl ctrl --sim --print         # 只打印将执行的命令，不启动
```

只读监控页（状态、阶段、日志、实时画面、仿真结果、视频；**没有任何控制功能**）：

```bash
teleopctl web                        # http://127.0.0.1:8765，VS Code Remote-SSH 会自动转发
```

端口固定为 8765，不再自动换端口。如果上一次的监控进程还占着端口，新启动会先停掉它；如果是别的程序占用，会报错并给出 `ss -ltnp` 查看命令。
监控页断开或打不开不影响任何任务，也不影响停止。

采集与标定：`teleopctl preview [--record-raw]`、`teleopctl calib --phase intrinsics|extrinsics|floor --session <名>`、
`teleopctl calib-solve --session <名> --square-mm <实测> --thickness-mm <实测>`；离线评测：`teleopctl v2p --run <视觉运行名>`、`teleopctl bench`、`teleopctl compare`（四路线 MuJoCo 横向对照）。
启用 bash Tab 自动补全：`eval "$(teleopctl completion)"`（或 `source scripts/teleopctl_completion.bash`，同时支持 `teleopctl` 与 `g1ctl`）。
下面是这些命令背后的 `g1_teleop` 命令行入口，供手动运行时参考。

---

所有命令都在项目目录下执行：

```bash
cd /home/pku/projects/multiview-3d-pose-estimation
```

通过 SSH 或者从其他终端运行，要在本机屏幕上弹出窗口时，先执行：

```bash
export DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority
```

同一时间只能有一个程序占用相机。启动新的推流、录制或标定之前，先释放相机（终端里直接运行的相机程序要加 `--others`）：

```bash
teleopctl free-cams
```

---

## 1. 相机标定与覆盖率检查

### 1.1 采集棋盘格图像（按阶段分别采集到 `data/calib_capture/<session>/`）

```bash
outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.calib_capture --phase intrinsics --session 20261114
outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.calib_capture --phase extrinsics --session 20261114
outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.calib_capture --phase floor      --session 20261114
```

- 窗口按键：`q` 退出，`s` 立即保存当前这一组（至少 1 个视角检测到棋盘格）。
- 中断后使用同一 `--session` 重跑，会自动跳过已保存编号继续采集，不会覆盖已有文件。
- 如需测量 `2x2` binning 的主点约定，可执行 `--phase binning_pair`。

### 1.2 离线求解与全身覆盖率检查

```bash
outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.calibrate_rig \
  --session data/calib_capture/20261114 --square-mm 45 --board-thickness-mm 3
```

- `--square-mm` / `--board-thickness-mm`：用尺子实测的格子边长与标定板厚度（mm），决定整个世界坐标系尺度与地面高度。
- 结果写入 `outputs/g1_teleop/calibration/<name>/`（不会覆盖 `outputs/calibration/`），只有所有门禁通过才输出相机标定 JSON。
- 单独查看标定文件对应的全身多视角覆盖面积：

```bash
outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.rig_coverage --calib outputs/calibration/physical_cameras_bin2_812x620.json
```

### 1.3 相机同步压测（默认 50 Hz / 2x2 binning 验收，可选 `--fps 30` / `--fps 60`；先关闭自动校时，见 3.0）

```bash
outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.camera_sync_check --duration-s 1800
```

---

## 2. 离线录制、视觉回放与 MuJoCo 物理仿真（不连真机）

### 2.1 录制原始四视角同步图像（写入 `outputs/g1_teleop/recordings/<时间>/`）

```bash
outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.record_raw --duration-s 60
```

### 2.2 运行视觉 + 重定向管线（写入 `outputs/g1_teleop/vision/<run-name>/`）

```bash
# 本地离线视频（如 MAMMA）或原始录制回放，输出合成视频：
OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.run_vision \
  --source mamma --backend 3A --retargeter gmr --bus none --run-name mamma_3a_gmr --video

# 回放 record_raw 录制的原始片段：
OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.run_vision \
  --source raw --dir outputs/g1_teleop/recordings/<时间> --backend 3A --bus none --video
```

### 2.3 MuJoCo 闭环仿真跟踪（主线 SONIC；不带 `--policy` 时工具默认仍是离线对照 TWIST2）

```bash
OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.vision_to_physics \
  --run mamma_3a_gmr --policy sonic --preview-s 0.25 --video
```

---

## 3. G1 真机与演练流程

每次上电前都要确认：
- 机器人挂在龙门吊架上；
- 有专人守在机身背部的电源开关旁；
- 同一时间只运行一个控制器；
- 涉及硬件的命令必须显式设置 `G1T_HARDWARE=1`。

### 3.0 准备：关闭自动校时、降低 CPU / GPU 干扰

自动校时服务会反复调整系统时钟（2026-11-17 实测快了 1000–1400 ppm），相机拍照指令因此对不准，视觉会停止。实验期间关闭，结束后用 `set-ntp true` 恢复：

```bash
sudo timedatectl set-ntp false
```

策略推理和视觉共用唯一一块 GPU：上真机期间不要运行训练等占满 GPU 的任务。

Clash Verge 的界面进程（WebKitWebProcess）可能占用约 360% CPU，导致控制周期偏差超标。上真机前先退出界面（代理核心 `verge-mihomo` 为 root 服务，不受影响）：

```bash
pkill -x clash-verge
```

### 3.1 网络与只读探测（不发送任何 `LowCmd`）

```bash
for d in enp130s0f1 enp131s0; do ip -br addr show dev "$d"; done && ping -I enp131s0 -c 3 192.168.123.161
G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.robot_probe \
  --target robot --duration-s 2.0 --out outputs/g1_robot/real_robot_probe.json
```

合格标准：
- `lowstate_hz` 约 1000，`lowstate_crc_bad = 0`；
- `startup_readiness.ready_for_powered_ramp = true`。

如果出现 `startup_self_collision_risk`：在不上力的状态下，把两条手臂扶到身体两侧，肘部伸直、手离开大腿，然后重测。

### 3.2 终端 1：视觉推流（写入共享内存 `g1_teleop_reference`，实验期间保持运行）

```bash
G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.run_vision \
  --source live --backend 3A --fps 50 --retargeter gmr --bus g1_teleop_reference \
  --run-name live_$(date +%Y%m%d_%H%M%S)
```

### 3.3 终端 2：吊架上跟随（只能用 `pd_reference`）

每次开机后第一次上力，要带 `--release-mode`（用于释放高层服务 `"ai"`）：

```bash
G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_robot \
  --target robot --stage hang --control pd_reference --release-mode \
  --bus g1_teleop_reference --duration-s 90 \
  --stats-out outputs/g1_robot/real_hang_pdref_stats.json \
  --log outputs/g1_robot/real_hang_pdref_log.jsonl
```

**禁止在吊架悬空时用 RL 全身策略并按 `e`**：脚不受力时会出现自激振荡。

### 3.4 地面 + SONIC：`teleopctl g1`

```bash
teleopctl g1                      # 启动后选路线、预瞄 0.25 / 0.5 / 1.0 s 和有线 / WiFi；也可直接指定参数
```

它依次做上力前检查（自动校时、相机、GPU、已有控制器）、启动视觉推流、probe、dry_run，需要时在吊架上卸力释放 `"ai"`，提示放到地面，等视觉跟踪，再启动落地。每一步都在 `teleopctl` 的后台窗口里运行，向导只显示输出并转发按键。落地这一步实际运行的命令（`teleopctl ctrl --ground --print` 可打印，其中 `--preview-s` 可切换为 `0.25` / `0.5` / `1.0`）：

```bash
G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime_gpu/bin/python -m g1_teleop.tools.run_robot \
  --target robot --stage ground --control policy --policy sonic --preview-s 0.25 --policy-backend tensorrt \
  --bus g1_teleop_reference --no-alignment --stance-arm-handoff-s 0.8 \
  --stats-out outputs/g1_robot/real_ground_sonic_p025_stats_<时间>.json \
  --log outputs/g1_robot/real_ground_sonic_p025_log_<时间>.jsonl
```

1. 启动前双脚平放在地面、身体直立，吊绳略松但随时能接住。
2. 输入 `yes`，约 4 秒移到站姿后 SONIC 接管平衡；先只站立观察，确认站得稳。
3. 视觉在跟踪后输入 `e`，先做上身慢动作。
4. 结束：输入 `x` → 输入 `q`（吊绳接住）。向导会问是否停止视觉推流。

仿真对照可用 `run_robot --policy twist2`，它不在操作入口里。不要用 `tools/single_terminal.py` 启动控制器：`teleopctl` 看不到它，`teleopctl d` 对它无效。

### 控制器终端按键

| 输入 | 作用 |
|---|---|
| `yes` | 通过上力前检查后，确认开始上力 |
| `e` | 开始跟随（要求处于 `STANCE`，且视觉状态有效；对齐门禁默认关闭） |
| `x` | 停止跟随，平滑退回站姿，不卸力 |
| `q` | 安全停机：退回站姿 → 柔和卸力 → 阻尼退出。在地面时先拉紧吊绳 |
| `d` | 立即阻尼，需要重启程序才能解除 |

### 3.5 G1 自动归位（无须手掰）与上下身解耦辅助模式（未上真机）

**吊架自动归位（替代手动卸力手掰）**：配置 [g1_homing.json](../../g1_teleop/configs/g1_homing.json)。挂在吊架上（双脚悬空）直接运行，自动经 MuJoCo 自碰撞预检生成分阶段避碰轨迹（先外展双臂与双髋，再展开扭曲与折叠关节，最后收拢到标准站姿），进入 `HOLD_STANCE` 保持站姿；缓慢放低双脚平稳着地后按 `q` 柔和卸力即可直接进入 `ground` 控制：

```bash
teleopctl home                        # 默认 stance 模式（吊架自动释放 ai 并归位 29 关节至 HOLD_STANCE）
teleopctl home --mode ai              # 恢复自带运动服务 ai 并引导起立至平衡站立（FSM 500）
```

**上下身解耦辅助模式**：配置 [g1_decoupled.json](../../g1_teleop/configs/g1_decoupled.json)。保持宇树自带 `ai` 服务运行，下半身通过 `LocoClient.SetVelocity`（10 Hz + 0.45 s 超时自动停）跟踪人的比例速度与闭环 IMU 方向，上半身通过 `rt/arm_sdk`（50 Hz + 权重软切入/软退出）跟踪 14 自由度双臂（可选 `--track-waist-yaw`）：

```bash
teleopctl g1 decoupled                # 一键向导（含 ai 检查/恢复站立 + 视觉推流 + STANDBY 待机）
teleopctl ctrl --decoupled --print    # 只预览命令不启动（支持 --track-waist-yaw / --heading-mode / --link wifi）
```

---

## 4. Roban 2.2 实机与演练流程（Wi-Fi UDP + 板载中继）

配置文件：[real_robot_roban.json](../../g1_teleop/configs/real_robot_roban.json)（与 G1 [real_robot.json](../../g1_teleop/configs/real_robot.json) 严格隔离）。板载无需改动 `/etc/cyclonedds/cyclonedds_shm.xml`，工作站经 Wi-Fi 发送 552 B CRC-32 UDP 包（端口 `28766`）到板载 `~/roban_wifi_relay.py`，再转本机 SHM CycloneDDS。

**首要急停手段**：Roban 手柄 `X` 切回 `amp` / `LB+B` 冻结双臂 / 机身急停开关 + 龙门架吊绳保护。

```bash
# 一键向导（自动检查 NTP/相机/SSH 免密、同步中继、只读查 list、启推流、待机在 STANDBY）
teleopctl roban                         # 交互选择目标机（默认 roban2 = 192.168.50.27）与模式
teleopctl roban --mode stand-test       # 固定站立演练（无需相机，直接测 heft_pico 切入与回退）
teleopctl roban --mode arm              # 仅上肢 8-DoF（AMP 保持站立，空 v/acc 保留 5 Hz LPF + 2 rad/s 限速）
teleopctl roban --mode heft             # 全身 21-DoF（heft_pico，须龙门架吊绳保护）
teleopctl roban --mode decoupled        # 上下身解耦（下半身 AMP 跟踪人的比例速度与方向 /rt/cmd_vel + /rt/imu_state，上半身 8-DoF 双臂；手柄随时接管，须吊架保护）
teleopctl roban --target roban --mode arm  # 显式指定另一台 Roban（192.168.50.211）

# 只读检查与预览命令（不启动）
teleopctl roban --ctl list              # 查询板载 Current Controller / Arm Mode / Waist Mode
teleopctl roban --mode heft --print     # 只打印工作站与板载两条命令，不启动
```

| Roban 窗口按键 | 作用 |
|---|---|
| `e` | 开始跟随（`switch heft_pico` 或 `mode arm external`；无有效视觉参考时自动拒绝） |
| `x` | 暂停跟随，立即退回 `amp` / `mode arm auto`（推流与中继不断线，可随时再按 `e` 恢复） |
| `s` | 查询板载控制器状态（`list`） |
| `q` / `d` / `Ctrl-C` | 立即退回 `amp` / `mode arm auto` 并安全退出（任意终端 `teleopctl d` 同效） |
