# G1 实机实时对接：前置准备与验收记录（2026-11-11）

**结论：软件链路与四真相机并发实时时序验收已全部通过；上电驱动真机前仅剩接入物理机器人完成网口配 IP 与硬件信息绑定。** 现已打通：四路海康真相机（PTP 同步）+ CUDA 视觉推理 + R3 共享内存 + CycloneDDS（500 Hz LowCmd / 50 Hz SONIC）三进程并发闭环；尚未连接物理 G1 真机。

## 数据流

```
进程 1（视觉 runtime，Py3.11，自动避让大核 2/4/6/7）scripts/hik_realtime_stream.py --shm-name g1_ref --no-local-sim
  四相机 → S1/S2/S3 → HumanFrameGate → S45c IK → LossFallback → 偏航归零
  → R3 seqlock：q(36) [根 xyz m, wxyz, 29 关节 rad]，dq(35)，状态码（REFERENCE_STATUS_CODES），
    写入时刻 time.perf_counter()（Linux 上即 CLOCK_MONOTONIC，两进程共用）
进程 2（机器人侧 runtime，Py3.10，绑干净大核 2/4/6/7）scripts/g1_lowlevel_controller.py --shm-name g1_ref
  50 Hz：读参考 → 过期/无效走 LossFallback（保持→回站姿）→ 啮合时一次性对齐偏航 → SONIC（2 线程非自旋）→ q 目标（限位裁剪）
  500 Hz：读 LowState → 安全检查 → LowCmd（kp/kd 用 SONIC 训练值，dq = tau = 0，mode_pr = 0，回显 mode_machine，CRC）
```

阶段：`WAIT_STATE → RAMP（上力准入核验 + 两段式展臂防自碰撞余弦归位 + 0.8 s 余弦刚度软启动，腰部 kp≥80 防屈曲）→ STANCE（SONIC 站立）→ 啮合 → CLUTCH（2 s 余弦软离合）→ TRACK`，解除啮合时走 `UNCLUTCH → STANCE`。
- **受控安全停机（按 `q` 或 `--duration-s` 到期）**：若在 `TRACK`/`CLUTCH` 先走 `UNCLUTCH` 平滑退回安全站姿 `STANCE` 站稳 `0.5 s`，再进 `SOFT_STOP`（`1.5 s` 余弦将 `kp -> 0`、`kd -> 3` 柔和卸载至吊带），最后保持 `0.5 s` 纯阻尼干净退出。
- **紧急阻尼锁存（`DAMPING`，kp = 0，kd = 3，重启解除）**：LowState `> 20 ms` 断流、策略目标 `> 60 ms` 超时、倾角超限（吊架 `25°`，地面 `35°`）、超出软限位 `0.1 rad`、关节速度 `> 20 rad/s`、上力阶段跟踪误差 `> 1.2 rad`、电机温度 `>= 75 °C`、实测力矩 `> 1.15` 倍上限、驱动故障码非零、上力前姿态超差（`> 1.50 rad`）/晃动（`> 1.0 rad/s`）/归位路径自碰撞、遥控器 `L2+B`、操作员按 `d`（或连按两次 `q`/`Ctrl+C`）。**参考过期不触发阻尼**：走余弦保持→回站姿，期间策略继续负责平衡。

关节限位与力矩上限写在 `g1_imitation/config/g1_real_robot.json`。SONIC 使用的官方 43DoF 模型与 unitree_mujoco 的 g1_29dof 是两份独立模型，二者这 29 个关节的数值完全一致；另有测试检查配置与模型一致。

## 新增 / 修改

| 文件 | 作用 |
|---|---|
| `g1_imitation/core/r5_g1_lowlevel.py` | 状态机与全栈安全监控：上力前姿态/速度/MuJoCo 自碰撞预检、两段式展臂余弦归位+刚度软启动、50 Hz 目标变化率限幅、500 Hz 过温/过矩/故障码监控、受控安全停机（`SOFT_STOP`） |
| `g1_imitation/core/r5_unitree_sdk2_transport.py` | unitree_sdk2py 收发层：自动锁定网卡+源 IP 并校验在位；禁止地面/运动中 `--release-mode`；采集温度/力矩/故障码；干净关闭 DDS 回调防退出崩溃 |
| `g1_imitation/core/s45c_keypoint_ik.py` | 实时因果关键点 IK：新增双臂↔躯干/髋、双臂间、双腿间 `CollisionAvoidanceLimit` 自碰撞排斥及无解安全保持兜底 |
| `g1_imitation/core/r5_mujoco_bench.py` | 进程内电机驱动仿真（500 Hz PD）+ 简化吊架/放下 + 锁步运行器 |
| `scripts/g1_lowlevel_controller.py` | 第二进程入口（默认绑干净 P-core `[2,4,6,7]` + 2 线程 SONIC，`--backend mujoco/sdk2`，`--stage dry_run/zero_gain/hang/ground`） |
| `scripts/g1_dds_sim.py` | 无界面 DDS 仿真：用宇树 MJCF；CRC 或 mode_machine 不符的帧会被丢弃；支持吊架和断流注入 |
| `scripts/setup_g1_robot_env.sh` | 建立 `outputs/g1_robot/runtime`（Py3.10，`-e` 安装保留 `crc_amd64.so`），对拍 SDK 与 r5 的 CRC |
| `scripts/setup_g1_robot_network.sh` | 网口配置脚本：默认 `--mode dual-ip` 在 `enp131s0` 无损叠加 `192.168.123.99/24`（保留 `172.16.10.97` 局域网/SSH，拦截误改相机口 `enp130s0f1`），亦支持 `--mode dedicated` |
| `scripts/g1_robot_probe.py` | 纯只读真机探测与硬件信息绑定工具（绝不发送 `LowCmd`），支持 `--write-binding` 一键写回序列号、固件版本、`mode_machine`、网口与独立急停 |
| `scripts/hik_realtime_stream.py` | 新增 `--shm-name`、`--headless`、`--no-local-sim`，开启 `--shm-name` 时自动让出进程 2 专属大核 |
| `g1_imitation/core/s6_mujoco_closed_loop.py` | 延迟导入 S45/mink、兼容 Py3.10 SHA256，支持 `SonicPolicy(intra_op_num_threads=2)` 非自旋加速 |
| `g1_imitation/core/r3_shared_memory_dds.py` | 读端不再在退出时 unlink 写端的共享内存；注明旧 `compute_unitree_crc32`（zlib）不是线格式 CRC |

## 已验证（2026-11-11，本机与真机首次只读/零增益实测）

- **真机首次连通、硬件绑定与 `dry_run` 核验**（`outputs/g1_robot/real_robot_probe.json`、`real_dry_run_stats.json`）：
  - 三网隔离正常：Wi-Fi SSH（`172.16.32.112`）、相机万兆口（`enp130s0f1` `192.168.100.1`，4 台相机在线）、G1 千兆口（`enp131s0` `192.168.123.99` -> 主控 `192.168.123.161` RTT `0.111 ms`）。
  - 真机 `rt/lowstate` 实测 `1041.7 Hz`、`lowstate_crc_bad = 0`、`mode_machine = 5`、电量 `92%`；IMU 四元数解算欧拉角与固件 `rpy` 完全一致，加速度计 `+9.92 m/s²` 验证 Z 轴朝上正立。
  - 抓获真机卸力悬垂自碰撞隐患并完成五层安全加固：真机悬垂时左髋外拧 `-109.2°`、左臂内收贴左胯（传统直线归位会产生 `-12.8 mm` 腕髋刮擦）；新增上力前偏离门控（`1.50 rad`）、两段式先展臂再归位余弦规划（实测真机姿态零穿透加深）、刚度软启动、目标变化率限幅、电机过温/过矩监控与受控安全停机。
- **机器人侧 Py3.10 与视觉侧 Py3.11 双环境回归测试**：`tests/test_r5_g1_lowlevel.py` 20 项全过，`tests/test_s45c_keypoint_ik.py` 13 项全过，关联门控与策略测试全过；跨进程 CycloneDDS 软启动→站立→`SOFT_STOP` 闭环实测 `late_resync = 0`、500 Hz 均值偏差 `0.0055 ms`、SONIC 最大单步耗时 `7.01 ms`。
- **发现并修复的 4 个实机前置阻塞问题**：
  1. **Py3.10 环境阻塞**：修复了 `s6_mujoco_closed_loop.py` 顶层导入 `mink`、Py3.11 专有 `hashlib.file_digest` 以及 `unitree_sdk2_python` 非 `-e` 安装缺失 `crc_amd64.so` 的问题。
  2. **开环 `RAMP` 腰部重力屈曲**：G1 上半身重力倒立摆刚度 $mgh \approx 30.9\text{ N}\cdot\text{m/rad}$ 大于 `SonicPolicy.kp[14] = 28.5`，导致挂吊架做 3 s 开环 `RAMP` 时腰俯仰直接前倾撞死 `+0.52 rad` 硬限位，切入 `STANCE` 瞬间触发 `tracking_error_exceeded`。为开环 `RAMP` / `pd_reference` 增加 `open_loop_waist_kp_min = 80` 后，吊架 `RAMP` 结束腰部静差仅 `0.056 rad`（3.2°），平稳切入地面站立。
  3. **混合大小核与万兆相机硬中断隔离**：本机 CPU `0–7` 为 Lion Cove 大核、`8–23` 为 E-core，且 `CPU5` 承载海康万兆口 `IRQ 184 (enp130s0f1-TxRx-21)`。将进程 2 默认绑至干净大核 `[2, 4, 6, 7]`、SONIC 设为 2 线程非自旋，并让进程 1 在 `--shm-name` 下自动避让该组核心。
  4. **CycloneDDS 同口双 IP 选址**：支持 `<NetworkInterface name="enp131s0" address="192.168.123.99"/>` 精确绑定，防止误绑主 IP `172.16.10.97`、相机口 `192.168.100.1` 或 `Mihomo` 虚拟网卡。
- **四真相机 + RTX 5090 CUDA + 共享内存 + CycloneDDS + SONIC 并发实时压测**（`outputs/g1_robot/live_coexist_ctrl.json`、`live_cam_vision_stats.json`，10,000 个指令周期）：
  - 四相机 PTP 同步：偏差中位数 `29.1 us`，P99 `45.2 us`，视觉稳定 `30.02 Hz`，零丢包。
  - 500 Hz 指令周期偏差：**均值 `0.0025 ms`**（红线 `< 0.2 ms`），P99 `0.027 ms`，**P99.9 `0.253 ms`**（红线 `< 2.0 ms`），最大 `1.295 ms`。
  - 50 Hz SONIC 策略耗时：P50 **`6.03 ms`**，**P99 `6.79 ms`**，最大 **`9.35 ms`**（红线 P99 `< 20.0 ms`）。
  - DDS 收发：`cmd_ok = 10205`，`cmd_crc_bad = 0`，`cmd_mode_machine_bad = 0`，`lowstate_crc_bad = 0`；地面站立机身倾角 P50 `0.89°`、最大 `2.88°`。
  - 看门狗断流注入（`outputs/g1_robot/dds_watchdog_ctrl.json`）：停止发布 `LowState` 后在 20 ms 级锁存 `DAMPING (lowstate_stale)`。

## 现场接入 G1 真机操作步骤

1. **配置机器人网口**（相机口 `enp130s0f1` 保持不动）：
   - **一次性写入全自动策略（默认推荐，后续重启、开关 Wi-Fi、插拔墙口/G1 网线均全自动切换，无需再跑脚本）**：
     ```bash
     sudo bash scripts/setup_g1_robot_network.sh
     ```
     写入后系统持久生效：Wi-Fi 开启时优先走无线（`metric 50`，关闭省电并保持双网口独立源地址回包）；Wi-Fi 关闭时自动回退 `enp131s0` 有线校园网（`metric 200`）；`enp131s0` 插墙口/交换机时自动拿 DHCP 并保留 `192.168.123.99/24`，直连 G1（无 DHCP）时 4 s 自动切纯静态 `192.168.123.99/24`。
   - **方案 B（另插 USB3/PCIe 千兆网卡直连 G1）**：
     ```bash
     sudo bash scripts/setup_g1_robot_network.sh --mode dedicated --iface <新网卡名>
     ```
2. **只读探测真机并一键写入硬件绑定**（G1 挂好吊架并上电后执行，此脚本绝不发送 `LowCmd`）：
   ```bash
   outputs/g1_robot/runtime/bin/python scripts/g1_robot_probe.py \
     --target robot --duration-s 3.0 \
     --write-binding \
     --serial-number "<机身铭牌序列号>" \
     --independent-stop "<现场独立硬件急停措施，如：龙门吊架保护绳 + 专人守机身电源开关>"
   ```
   脚本会自动校验 >=100 帧无 CRC 错误的 `LowState_`，并将 `mode_machine_expected`、`firmware_version`、序列号、网口/源 IP 及独立急停写入 `g1_imitation/config/g1_real_robot.json`。
3. **上机顺序（不得跳级）**：
   1. `dry_run`：只订阅不发送。用手扳关节、倾斜机身，核对关节编号、符号和 IMU 姿态；按遥控器，核对按键位序。
   2. `zero_gain`：在吊架上跑 200 s 复核真机 DDS 时序（均值 < 0.2 ms、P99.9 < 2 ms、`policy_ms` P99 < 20 ms）。
   3. `hang --control pd_reference`：做左右与轴向镜像核对。
   4. `hang`（SONIC）：测软离合，并拔网线测看门狗。
   5. 放下吊架进入 `ground`，保护绳保持微松。

## 已知科学/工程未决问题

- IMU 偏航会漂移，而相机看不到机器人，偏航只在啮合时对齐一次，长时间跟随会累积朝向误差。
- SONIC 只在仿真中验证过，sim-to-real 未测；台架上的 PD 驱动、吊架和接触模型都不代表真实硬件。
- 参考信号为 30 Hz、带感知延迟（端到端未测），而 SONIC 以 50 Hz 零阶保持运行；仿真统计中 dq_ref 峰值达 22 rad/s。
- 退出或阻尼时电机只剩阻尼力矩，站在地上的机器人会瘫倒，必须挂着吊架或保护绳。
- 遥控器组合键、键盘命令都是软件停止，**不能替代独立的硬件停止**。
