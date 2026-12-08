# SONIC 实物实验数据盘点、有效片段筛选与虚实差异分析（2026-11-16）

本文档整理并归档 **2026-11-16** 在宇树 G1 EDU 实物上进行的 **14 组 SONIC（`sonic_v11`）地面真机实验**，涵盖数据盘点、#5–#14 有效追踪片段筛选、排名前五片段与三画面同步可视化实操，以及基于时间戳与关节遥测的“实物为何不如仿真”定量诊断。

> 工程配置与首批调试记录参见同日报告：`g1_teleop/reports/2026-11-16-sonic-console.md`。

---

## 1. 数据记录盘点

### 1.1 记录范围与未记录项

- **已完整记录**：
  1. **机器人低层控制与状态日志**（`outputs/g1_robot/`）：每次运行生成 `*_stats_*.json` 与 `*_log_*.jsonl`。
  2. **多相机视觉感知与 GMR 重定向参考流**（`outputs/g1_teleop/vision/live_20261116_*/`）：对应时段（`02:12`–`05:36`）共 12 个目录，其中 11 个完整落盘 `log.npz`（30 Hz）与 `summary.json`（`live_20261116_022721` 异常退出 `exit code 1`，无 `summary.json`）。
  3. **启动器控制台与操作员交互日志**：`outputs/launcher/ctrl.log`、`outputs/launcher/stream.log`。
- **未记录项**：
  - **未保存原始相机视频/图像序列**（`run_vision` 启动时未传 `--video`，仅用 `--live-preview` 持续覆盖单张预览图 `outputs/launcher/vision_live.jpg`）。
  - 机器人低层 `.jsonl` **未记录全局根节点位置 `(x, y, z)` 与完整 IMU 四元数 `quat_wxyz`**，仅记录标量机身倾角 `tilt_deg`。

### 1.2 数据格式与核心字段

- **机器人统计摘要 `*_stats_*.json`**（6.4 KB–11.7 KB）：
  - 策略描述 `policy_describe`（ONNX sha256、`preview_s`、`effective_preview_s`、推理后端 CPU 或 `tensorrt` 10.9.0 / `onnxruntime` 1.22.0）、`reference_conditioning`（`rate_match`，`delay_s=0.04`，`q_ema_tau_s=0.045`）、`cpu_affinity: [2, 4, 6, 7]`。
  - 状态机与安全信息：`wall_s`、`final_phase`、`damping_reason`、`events`、`startup_detail`、`precheck`（04:2x 起新增上电前 29 关节角与速度）、`tilt_deg_p50_p99_max`、`max_motor_temp_c`、`max_abs_tau_est_nm`、`lowstate_crc_bad`、`write_errors`。
  - 实时性统计：500 Hz 下发拍数 `commands_sent`、`slew_clipped_steps`、`cycle_deviation_ms_mean_p99_p999_max`、`late_resync`、`policy_ms_p50_p99_max`、`state_age_ms_p50_p99_max`、`reference_age_ms_p50_p99_max`、`controller_stats`（`ref_valid_ticks`、`ref_invalid_ticks`、`fallback_status_ticks`）。
- **机器人逐帧日志 `*_log_*.jsonl`**（50 Hz 采样，每 10 个 500 Hz 控制拍记 1 行；199 KB–27 MB）：
  - `t_s`、`t_host_s`、`phase`、`cmd_phase`、`tilt_deg`、`kp_mean`，以及 29 自由度 SDK 顺序（左腿 0–5、右腿 6–11、腰 12–14、左臂 15–21、右臂 22–28）的实测角 `q`（rad）、目标角 `q_cmd`（rad）、估计力矩 `tau`（Nm）。
- **视觉参考日志 `log.npz`**（30 Hz，3.0 MB–144 MB，51 个数组）：
  - 时间戳 `t_capture_s`、`t_host_rx_s`、`t_host_publish_s`、`t_host_done_s`；4 相机检测框与 2D 关键点 `uvc (N,4,27,3)`；3D 点 `points_m (N,27,3)` 与 `reproj_px`；门控状态；GMR 重定向与发布流 `q36_rt`、`dq35_rt`、`q36_pub`、`dq35_pub`、`packed_pub (N,77)`；22 项耗时 `stage_ms` 与标定矩阵 `rig_P` / `rig_K`。

---

## 2. 14 组 SONIC 地面真机实验总览

*(另有 3 组吊架阶段带 `--policy sonic` 但实际执行 `--control pd_reference` 的运行：`real_hang_pdref_stats_20261116_{021252,021842,021959}`，未运行 SONIC 网络。)*

| 编号 | 开始时间 | 配置（预瞄 / 后端） | 总时长 (s) | TRACK 累计 (s) / 次数 | 结束原因与故障明细 | 最大倾角 (°) / 峰值力矩 (Nm) | 视觉会话 |
|---|---|---|---|---|---|---|---|
| 1 | `02:14:05` | `p05` (0.5s) / CPU | 95.07 | 56.96 (2) | `motor_overtorque` | 34.00 / 101.95 | `021227` |
| 2 | `02:19:11` | `p05` (0.5s) / CPU | 37.35 | 9.08 (1) | `operator_damping` | 5.41 / 45.88 | `021902` |
| 3 | `02:21:13` | `p05` (0.5s) / CPU | 238.57 | 190.26 (2) | `lowstate_stale`（最大 22.38 ms） | 21.81 / 85.69 | `021902` |
| 4 | `02:27:33` | `p05` (0.5s) / CPU | 18.90 | 0.00 (0) | `lowstate_stale`（最大 20.24 ms） | 11.06 / 23.38 | `022721`(异常) |
| 5 | `04:30:36` | `p05` (0.5s) / TRT | 78.57 | 6.08 (1) | `safe_stop`（`q`） | 9.28 / 34.54 | `040824` |
| 6 | `04:32:32` | `p05` (0.5s) / TRT | 8.16 | 0.00 (0) | `motor_overtorque`（`left_wrist_pitch` 7.188 > 5.75） | 9.23 / 38.32 | `043219` |
| 7 | `04:33:38` | `p05` (0.5s) / TRT | 29.96 | 15.67 (1) | `motor_overtorque`（`right_hip_roll` -103.10 > 101.2） | 25.39 / 103.10 | `043327` |
| 8 | `04:36:08` | `p05` (0.5s) / TRT | 181.98 | 170.07 (1) | `lowstate_stale`（最大 23.27 ms） | 10.74 / 113.03 | `043538` |
| 9 | `04:40:17` | `p05` (0.5s) / TRT | 191.97 | 132.42 (1) | `safe_stop`（`q`） | 17.47 / 134.65 | `043952` |
| 10 | `04:50:21` | `p05` (0.5s) / TRT | 10.28 | 0.00 (0) | `motor_overtorque`（`left_wrist_pitch` 7.356 > 5.75） | 8.53 / 36.91 | `045012` |
| 11 | `04:51:07` | `p05` (0.5s) / TRT | 316.64 | 265.79 (2) | `motor_overtorque`（`right_hip_pitch` -107.31 > 101.2） | 43.53 / 116.10 | `045012` |
| 12 | `05:00:44` | `p025` (0.24s) / TRT | 537.74 | **465.78** (3) | `keyboard_interrupt`（正常手动结束） | 26.38 / 104.33 | `045012` |
| 13 | `05:12:39` | `p025` (0.24s) / TRT | 410.94 | **362.25** (2) | `motor_overtorque`（`right_hip_roll` -102.31 > 101.2） | 37.49 / 105.91 | `051209` |
| 14 | `05:24:25` | `p025` (0.24s) / TRT | 300.22 | **259.44** (2) | `tracking_error_exceeded`（左肩 pitch > 2.2 rad） | 29.09 / 113.03 | `051209` |

**三批变化要点**：
- 切换到 TensorRT + 视觉 CPU 核隔离（避开 `[2,4,6,7]`）后，策略单步耗时 `p50` 由 `7.43–7.61 ms` 降至 `2.14–3.01 ms`，500 Hz 主循环偏差 `p99` 由 `2.25–2.90 ms` 降至 `0.71–1.35 ms`，`state_age_ms p99` 由 `3.06–3.18 ms` 降至 `1.19–1.49 ms`。
- 预瞄降至 `p0.25`（有效延迟 `0.24 s`）后，第 12–14 组均能完成多轮啮合与长时间追踪（259–466 s）。

---

## 3. #5–#14 有效片段筛选与排名前五

### 3.1 筛选准则与剔除明细

按 1 秒时间窗同时对齐机器人 `*.jsonl` 与视觉 `log.npz`：
1. 仅保留 `TRACK` 阶段，且以故障 `DAMPING` 结束的段强制截去最后 `2.0 s`。
2. 窗内视觉 `pub_status == "tracking"` 占比 **≥ 80%**（剔除标定与失锁回退段）。
3. 剔除静止站立段（`human_jnt_speed < 0.45 rad/s` 且 `human_root_speed < 0.10 m/s` 且 `robot_major_dq < 0.40 rad/s`）。
4. 对 `≤ 3 s` 微停顿做桥接，最终仅保留连续时长 **≥ 15.0 s** 的片段。

- **整组剔除（4 组）**：`#5`（`TRACK` 仅 6.06 s 且人源近静止）、`#6`（无 `TRACK`，入 `STANCE` 即左腕过矩）、`#7`（`TRACK` 仅 15.64 s 即右髋过矩快速失效）、`#10`（无 `TRACK`，入 `STANCE` 即左腕过矩）。
- **有效保留（6 组共 21 段，总计 `1054.25 s` / 人源 XY 累计 `197.22 m`）**：其中 `p0.5` 共 8 段 `408.88 s`、`p0.25` 共 13 段 `645.37 s`。完整索引已保存至：
  - `outputs/g1_robot/sonic_valid_segments_20261116.json`
  - `outputs/g1_robot/sonic_valid_segments_20261116.csv`

### 3.2 综合排名前五（同时覆盖 `0.5 s` 与 `0.25 s` 预瞄）

| 排名 | 片段 ID | 组号 / 预瞄 | `t_s` 区间 (s) | 时长 (s) | 视觉有效率 | 人源 XY 路程 (m) | 真机 vs 参考 RMSE *(去滞后, rad)* | 最大倾角 (°) / 峰值力矩 (Nm) | 备注 |
|---|---|---|---|---|---|---|---|---|---|
| **1** | `run08_seg1_01` | `#08` / `0.5 s` | `10.34 – 154.33` | **144.00** | 94.9% | **27.28** | 0.1647 | 10.74 / 111.27 | 最长 `p0.5` 活跃段 |
| **2** | **`run12_seg2_09`** | `#12` / `0.25 s` | `49.62 – 161.16` | **111.55** | **100.0%** | **20.15** | 0.1507 | 26.38 / 98.88 | **全程无丢参考、手动解啮合（黄金段）** |
| **3** | `run13_seg2_15` | `#13` / `0.25 s` | `67.22 – 175.20` | 107.98 | 97.0% | 18.47 | **0.1365** | 14.23 / 104.85 | 跟踪精度最佳之一 |
| **4** | `run11_seg2_08` | `#11` / `0.5 s` | `217.55 – 308.55` | 91.00 | 95.9% | 18.17 | 0.1383 | 22.80 / 91.23 | `p0.5` 高活跃行走段 |
| **5** | `run14_seg2_19` | `#14` / `0.25 s` | `72.54 – 149.53` | 76.99 | 98.9% | 19.27 | 0.1381 | 12.06 / 110.57 | 高强度移动与转身 |

---

## 4. 三画面同步可视化实操（`run12_seg2_09`）

已编写通用渲染工具 `g1_teleop/tools/render_sonic_triple.py`，基于主机单调时钟 `t_host_s` 对齐生成 **25 fps** 三画面视频：

- **左画面 `1. Kinematic Reference (GMR)`**：纯运动学 G1 渲染 `live_20261116_045012/log.npz`（第 `20717–24062` 帧）发布的 36 维参考轨迹 `q36_pub`。
- **中画面 `2. SONIC MuJoCo Sim (p0.25)`**：同一参考流经 `ControllerPathSchedule` + `TargetSlewLimiter` 输入 `SonicPolicy(preview_s=0.25)` 与 1 kHz `TwistPlant(wrist_implicit_damping)` 闭环仿真（全程存活 `completed=true, survived=true`；最佳滞后 `0.24 s` 下 29 关节 RMSE `0.1318 rad`，最大倾角 `32.90°`，root XY RMSE `0.469 m` / yaw RMSE `0.209 rad`）。
- **右画面 `3. Real G1 Log (q29; root unlogged)`**：渲染 `real_ground_sonic_p025_log_20261116_050044.jsonl`（第 `2480–8056` 行）实测 29 自由度关节角 `q` 及实时 `tilt_deg`、`tau_max`；由于真机 `.jsonl` 未记录全局根 `(x, y, z)` 与完整四元数，右画面将骨盆水平固定于 `(0, 0)`、沿起始朝向直立并按最低足底球体贴地 `z = 0` 渲染，并在画面标题显式标注 `root unlogged`。

产物路径：
- `outputs/g1_robot/sonic_triple_run12_seg2_09.mp4`（35 MB）
- `outputs/g1_robot/sonic_triple_run12_seg2_09.webm`（60 MB）
- `outputs/g1_robot/sonic_triple_run12_seg2_09.png`、`outputs/g1_robot/sonic_triple_run12_seg2_09.json`

测试验证：`outputs/local_cpu/runtime/bin/python -m pytest g1_teleop/tests/test_closed_loop_replay.py g1_teleop/tests/test_sonic_policy.py -q` → `12 passed in 11.42s`。

---

## 5. 时间戳拆解与“为什么实物效果不如仿真”

### 5.1 全链路延迟分解（`run12_seg2_09`）

1. **视觉与采集段（实测稳定、零丢帧，但离线仿真未建模）**：
   - `dt_capture_s` 恒定 `33.33 ms`；
   - `t_host_rx_s -> t_host_publish_s`：`p50 = 8.67 ms`、`p95 = 9.93 ms`、`p99 = 10.88 ms`、`max = 13.38 ms`；
   - `reference_age_ms`（30 Hz → 50 Hz 零阶保持等待）：`p50 = 16.66 ms`、`p99 = 33.27 ms`、`max = 38.03 ms`。
2. **实测互相关最优滞后（正值表示后者滞后于 `VisRaw`）**：
   - `VisRaw -> Sim_q`：**`280 ms`**（RMSE `0.1702 -> 0.1429 rad`，主要来自 240 ms 预瞄 + ~40 ms 调理与仿真 PD）
   - `VisRaw -> Real_q_cmd`：**`260 ms`**（RMSE `0.2336 -> 0.2175 rad`）
   - `VisRaw -> Real_q`：**`340 ms`**（RMSE `0.1778 -> 0.1461 rad`；再加 ~10 ms 视觉处理，相对真人约 **~350 ms**；`p0.5` 组总滞后约 **~600 ms**）
   - `Sim_q -> Real_q`：**`60 ms`**，去滞后后整体 RMSE 仅 **`0.0567 rad`（~3.2°）**（其中 0 lag 分组 RMSE：腰 `0.0220`、非腕手臂 `0.0363`、腕 `0.0290`、腿 `0.0822 rad`）
   - `Real_q_cmd -> Real_q`：**`80 ms`**（RMSE `0.1676 -> 0.1596 rad`，腿部 `80 ms / 0.1880 rad`、腰部 roll/pitch `280 ms / 0.1746 rad`）

### 5.2 实物不如仿真的四大核心原因

1. **真机反馈闭环显著放大 `q_cmd` >5 Hz 高频振荡与腰部饱和（最核心差异）**：
   - 在 `run12_seg2_09` 前 30 s 对比中，腿部 `q_cmd` >5 Hz 抖动从仿真的 `0.0233 rad` 放大到真机的 **`0.0376 rad`（+61%）**；腰部 roll/pitch 从 `0.0298 rad` 升至 **`0.0410 rad`（+38%）**。
   - 仿真 `Sim_q_cmd` 腰部仅运行在 `[-0.349, +0.309]` / `[-0.518, +0.294]`；而真机 `Real_q_cmd` 在所有长跑（#8/#9/#11–#14）中**持续打满 `[-0.520, +0.520] rad` 硬限位**（实测腰角本身仅在 `[-0.287, +0.173]`）。
   - 全段 `slew_clipped_steps` 高达 408–496 次（#12–#14），说明真机编码器速度 `dq` 噪声、IMU 振动与结构柔性进入 SONIC 历史观测后，被解码器放大为高频大跨度目标跳变。
2. **实机执行器动态滞后与刚度/力矩限制（`~60–80 ms` 额外滞后）**：
   - 真机 `|q_cmd - q|` 在腰部 roll/pitch 达到 `0.1331 rad`（仿真 `0.0964 rad`，+38%）、腿部 `0.1334 rad`（仿真 `0.1202 rad`）；在支撑切换与大步幅时更易因滞后+力矩饱和触发 `motor_overtorque`（#11/#13 右髋超 `101.2 Nm`）。
3. **同卡 GPU/CPU 并发争抢引起推理长尾尖峰**：
   - 离线 TensorRT 压测即便叠加 85% RTMW 负载，`policy_ms` 仅 `p50 = 1.64 ms`、`max = 2.96 ms`；而真机与 `run_vision` 共用 GPU 运行时，`policy_ms` 为 `p50 = 2.59–3.01 ms`、`p99 = 6.35–7.27 ms`、**`max = 15.62–34.08 ms`**（#08/#09/#11/#12/#13 均超过 20 ms 策略周期），主循环亦伴随 `cycle_deviation_ms max = 10.2–26.5 ms` 与 `late_resync = 1–5` 次（#08 最终因 `state_age = 23.27 ms > 20 ms` 触发 `lowstate_stale`）。
4. **真机周期性感知失锁与回退切换破坏运动连续性**：
   - 真机整场实验在遮挡/出界时伴随大量 `status_no_valid_reference` / `status_calibrating` 回退（如 `#13` 累计 `4661` 拍无效参考、触发 `46.8 s` 回站与恢复混合），在高动态动作中突遇参考断开易诱发失稳（如 `#13` 402 s 参考断流后 4 秒即触发右髋过矩）。

### 5.3 后续优先级建议

1. **仿真复现与抑制 `q_cmd` 高频振荡**：在 MuJoCo `TwistPlant` 中注入真机量级 `dq` / IMU 噪声，复现腰部打满 `±0.52 rad` 与腿部 `>5 Hz` 抖动，评估对观测 `dq` 滤波或指令平滑/腰部增益微调的效果。
2. **隔离 GPU 推理抢占**：排查 `run_vision`（YOLOX/RTMW）与 TensorRT SONIC 在同卡上的 CUDA stream 争抢，压低 `policy_ms` `15–34 ms` 长尾，并坚持使用 `p0.25`（总滞后显著优于 `p0.5`）。
3. **补全真机日志根姿态**：在 `.jsonl` 中增加记录 IMU 原始 `quat_wxyz`（4 个 float），便于后续精确对比实机倾角与俯仰/横滚相位。
