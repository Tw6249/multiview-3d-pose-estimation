# 参考速度调理与重定向降抖闭环验证：2026-11-11

## 结论

1. **只对参考速度 `dq` 做因果一阶低通（`dq_ema_008`，$\tau = 0.08\text{ s}$）或直接置零（`dq_zero`），即可在不损失闭环跟踪精度的前提下消除约 70%–75% 的噪声致抖动。**
   - **静止人体 + 6 mm 噪声 + S3**：物理关节加速度 RMS 从基线 `34.79 rad/s²` 降至 **`8.91 rad/s²`**（`dq_ema_008`，-74.4%）和 **`8.57 rad/s²`**（`dq_zero`，-75.4%）；力矩变化率 RMS 从 `137.8 N·m/s` 降至 `37.2` / `30.3 N·m/s`。
   - **10 段 30 Hz 全身动态动作（无噪）**：10/10 段存活。`dq_ema_008` 物理手臂/腿方向误差 `8.87° / 9.22°`（基线 `8.86° / 9.18°`），无精度退化；`dq_zero` 甚至略优于基线（`8.58° / 9.19°`，关节 RMSE `0.0836 → 0.0791 rad`）。原因在于 30 Hz 零阶保持下，后向差分 `(q_k - q_{k-1}) * 30` 天然滞后半拍（16.7 ms），对 0 预览 `sonic_v11` 并非理想前馈。
   - **10 段 30 Hz 全身动态动作 + 6 mm 噪声 + S3**：**10/10 段**物理加速度与物理手臂误差同时改善。均值物理加速度 `36.53 → 10.98`（`dq_ema_008`）/ `10.85 rad/s²`（`dq_zero`）；支撑脚滑移从噪声恶化后的 `0.0217 m/s` 恢复至无噪水平 `0.0061` / `0.0056 m/s`；物理手臂误差 `10.23° → 8.98°` / `8.66°`。
   - **真实 4 相机室外 RGB（`data/mamma_cpu_raw`，118 跟踪帧）**：物理加速度从 `40.72` 降至 `32.79`（`dq_ema_008`，-19.5%）和 **`32.36 rad/s²`**（`dq_zero`，-20.5%）；`dq_zero` 下脚滑 `0.127 → 0.077 m/s`，手臂自洽误差 `18.43° → 14.83°`，相对自身参考终点漂移 `0.104 → 0.020 m`。
2. **三项待验证假设被闭环实测证伪（负结果保留）：**
   - **直接用 S3 滤波器速度经雅可比投影推 `dq`（`s3_jacobian_dq`，不加后置低通）明显劣于 `dq` 低通/置零**：静止 6 mm 噪声下物理加速度仅降至 `23.46 rad/s²`（-32.6%），最大关节参考速度 p95 达 `7.12 rad/s`（高于后向差分的 `6.15 rad/s`）。`kalman_3x3` 为保机动带宽（`accel_noise_m_s2 = 4.5`、`maneuver_gain = 12.0`）保留了速度噪声，除以短肢段力臂做微分 IK 时同样产生角速度放大；串接 EMA（`s3_jacobian_ema_008`）才降至 `7.99 rad/s²`，证明真正起效的是 `dq` 低通而非切换速度源。
   - **向 S3 传入 S2 真实 $3\times 3$ 三角化协方差不会增强逐帧降噪**：4 台标定海康相机在 `3.5 px` 像素噪声下的三角化标准差为 `7.92 mm`，小于默认先验 `15 mm`，卡尔曼增益随之升高、平滑减弱（S3 输出位置标准差 `6.58 → 6.89 mm`，基线物理加速度 `46.78 → 50.53 rad/s²`）。
   - **关闭足部短基线滚转朝向（`foot_orientation_axis_scale = [0, 1, 1]`）不能单独解决物理抖动，且在大倾角实录上有副作用**：运动学踝滚转跳变虽下降 >96%（`4.80° → 0.036°`），但不配 `dq` 低通时全身物理加速度仍为 `34.64 rad/s²`；在包含大幅侧倾动作的 `mamma_cpu_raw` 上，`dq_ema_008_foot_roll_off` 物理加速度回升至 `41.62 rad/s²`（纯 `dq_ema_008` 为 `32.79`）。
3. **主线默认已切换为因果一阶低通（`mode: "ema"`, `tau_s: 0.08`, `reset_gap_s: 0.15`）**：配置写入 `pipeline_config.json::reference_velocity_filter`，由 `solve_ik_trajectory_from_3d`、`hik_realtime_stream.py`、`local_cpu_offline.py` 与 `hik_record_and_imitate.py` 默认加载；可通过 `--dq-filter passthrough` 或 `--dq-filter zero` 显式覆盖。`foot_orientation_axis_scale` 默认保持 `[1.0, 1.0, 1.0]`。本轮全部为 MuJoCo 仿真闭环验证，不含实机与 `sonic_low_latency` 权重验证。

## 新增与修改代码

- `g1_imitation/core/reference_velocity_filter.py`：
  - `CausalReferenceVelocityFilter`：位于 S45c IK 与 S6 控制器之间的独立因果调理器，默认读取 `pipeline_config.json::reference_velocity_filter`（`ema`, $\tau=0.08\text{ s}$, `reset_gap_s=0.15`），亦支持 `passthrough`、`zero`；输入无效（`valid=False`）或帧间隔超阈值（`dt > reset_gap_s`）时强制输出全零并清空状态，杜绝过期状态泄漏。
  - `S3JacobianVelocityProjector`：无副作用阻尼最小二乘微分 IK（基于 `mj_jac` 体坐标系原点雅可比），将 S3 关键点线速度 `(27, 3)` 投影为广义速度 `(nv,)`，用于对照评测。
- `g1_imitation/core/s45c_keypoint_ik.py`：新增可选配置 `foot_orientation_axis_scale`（默认 `[1.0, 1.0, 1.0]`），支持独立缩放足部局部横滚/俯仰/偏航朝向权重；`s45c_keypoint_ik` 自身仍输出未滤波几何解以保持模块职责独立。
- `g1_imitation/core/s6_mujoco_closed_loop.py`、`scripts/hik_realtime_stream.py`、`scripts/local_cpu_offline.py`、`scripts/hik_record_and_imitate.py`：串联 `CausalReferenceVelocityFilter`（默认读取配置的 `ema`, $\tau=0.08\text{ s}$），支持 `--dq-filter {passthrough,ema,zero}` 与 `--dq-tau-s` 覆盖，并在报告/`stats.json` 中记录 `dq_filter`。
- `scripts/jitter_mitigation_eval.py` 与配置 `g1_imitation/config/jitter_mitigation_20261111.json`：三基准正交消融评测脚本（326 次闭环 rollout）。
- `tests/test_reference_velocity_filter.py`、`tests/test_s45c_keypoint_ik.py`：覆盖前缀因果性、丢帧/超时清零复位、白噪声衰减率、平滑轨迹微分 IK 一致性及足部横滚轴向权重缩放。

## 固定条件

官方 G1 `scene_43dof.xml`（29 控关节），200 Hz 物理、50 Hz 控制（4× 子步）、`sonic_v11` ONNX 0 预览策略，25 步 settle，相同 PD 增益与力矩限幅；所有算法分支共用完全相同的物理参数与评分函数（跳过前 0.5 s 过渡段）。本机未挂载早期 Windows 上的 5 段 BVH 配对实录（`outputs/advanced_take/`）及 `sonic_low_latency` 权重，故采用三组互补基准：（1）静止人体噪声隔离（3 随机种子均值，含标定海康 4 机位 `812×620` S2 真实协方差链路）；（2）10 段 30 Hz 全身动作（前进歩态、转身步态、深蹲、弯腰前伸、侧移重心切换、扭腰挥臂、拳击组合、双臂上举、190 cm 高个与 155 cm 矮个步态）；（3）真实 4 机位室外 RGB（`data/mamma_cpu_raw` 前 120 帧，RTMW + S1b + S2 + S3 真实协方差，无动作捕捉真值，仅计物理平滑度与自洽跟踪指标）。

## 结果汇总

### 1. 静止人体噪声隔离（30 Hz，3 种子均值）

| 条件 / 方法 | 交付 `dq` RMS (rad/s) | 交付最大关节 p95 (rad/s) | 踝滚转帧跳 (°) | 物理 `dq` RMS (rad/s) | 物理 `ddq` RMS (rad/s²) | 力矩变化率 (N·m/s) |
|---|---:|---:|---:|---:|---:|---:|
| 无噪声（`clean_no_noise` + 基线） | 0.000 | 0.000 | 0.000 | 0.006 | 0.25 | 1.3 |
| 6 mm + S3(默认 15 mm)：`baseline` | 1.163 | 6.15 | 4.80 | 0.682 | 34.79 | 137.8 |
| 6 mm + S3：`dq_ema_004`（$\tau=0.04\text{ s}$） | 0.440 | 2.34 | 4.80 | 0.275 | 12.86 | 56.1 |
| 6 mm + S3：`dq_ema_008`（$\tau=0.08\text{ s}$） | 0.272 | 1.55 | 4.80 | **0.193** | **8.91** | **37.2** |
| 6 mm + S3：`dq_ema_012`（$\tau=0.12\text{ s}$） | 0.199 | 1.18 | 4.80 | 0.181 | 7.98 | 31.8 |
| 6 mm + S3：`dq_zero`（`dq = 0`） | 0.000 | 0.00 | 4.80 | **0.191** | **8.57** | **30.3** |
| 6 mm + S3：`s3_jacobian_dq`（负结果） | 1.057 | 7.12 | 4.80 | 0.464 | 23.46 | 100.8 |
| 6 mm + S3：`s3_jacobian_ema_008` | 0.252 | 1.72 | 4.80 | 0.181 | 7.99 | 32.0 |
| 6 mm + S3：`foot_roll_off_only` | 0.903 | 4.39 | **0.036** | 0.682 | 34.64 | 133.9 |
| 6 mm + S3：`dq_ema_008_foot_roll_off` | 0.223 | 1.08 | **0.036** | 0.195 | 8.85 | 36.2 |
| 4 相机 3.5 px → S2 → S3(默认 15 mm)：`baseline` / `dq_ema_008` | 1.59 / 0.43 | 7.95 / 2.28 | 6.66 / 6.66 | 0.89 / 0.23 | 46.78 / **9.87** | 189.0 / 43.2 |
| 4 相机 3.5 px → S2 → S3(真实 $3\times 3$ 协方差)：`baseline` / `dq_ema_008` | 1.70 / 0.45 | 8.43 / 2.38 | 7.05 / 7.05 | 0.96 / 0.24 | 50.53 / **10.42** | 205.5 / 45.2 |

### 2. 10 段 30 Hz 全身动态动作（无噪 vs 6 mm 噪声 + S3，等权均值，全部 10/10 存活）

| 方法 | 无噪物理手臂 / 腿 (°) | 无噪物理 `ddq` (rad/s²) | 含噪物理手臂 / 腿 (°) | 含噪对干净参考 RMSE (rad) | 含噪脚滑 (m/s) | 含噪终点偏差 (m) | 含噪物理 `ddq` (rad/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 8.86 / 9.18 | 4.98 | 10.23 / 9.53 | 0.0934 | 0.0217 | 0.474 | 36.53 |
| `dq_ema_004` | 8.86 / 9.18 | 5.07 | 9.10 / 9.23 | 0.0839 | 0.0065 | 0.430 | 14.46 |
| `dq_ema_008` | **8.87 / 9.22** | **4.92** | **8.98 / 9.20** | **0.0834** | **0.0061** | **0.425** | **10.98** |
| `dq_ema_012` | 8.84 / 9.20 | 4.81 | 8.95 / 9.21 | 0.0826 | 0.0057 | 0.418 | 9.98 |
| `dq_zero` | **8.58 / 9.19** | **4.78** | **8.66 / 9.10** | **0.0782** | **0.0056** | **0.418** | **10.85** |
| `s3_jacobian_dq` | 8.76 / 9.20 | 4.97 | 9.38 / 9.36 | 0.0853 | 0.0118 | 0.445 | 24.95 |
| `s3_jacobian_ema_008` | 8.75 / 9.22 | 5.00 | 8.89 / 9.16 | 0.0816 | 0.0058 | 0.424 | 10.06 |
| `foot_roll_off_only` | 8.86 / 9.18 | 4.99 | 10.06 / 9.70 | 0.0940 | 0.0181 | 0.477 | 36.21 |
| `dq_ema_008_foot_roll_off` | 8.87 / 9.20 | 4.89 | 8.99 / 9.18 | 0.0833 | 0.0065 | 0.434 | 10.86 |
| `dq_ema_008_foot_roll_off_damp005` | 8.86 / 9.22 | 4.89 | 8.98 / 9.19 | 0.0831 | 0.0064 | 0.426 | 10.83 |

### 3. 真实 4 机位室外 RGB（`data/mamma_cpu_raw`，118 帧，无真值自洽评测）

| 方法 | 交付 `dq` RMS (rad/s) | 物理 `dq` RMS (rad/s) | 物理 `ddq` RMS (rad/s²) | 力矩变化率 (N·m/s) | 支撑脚滑移 (m/s) | 手臂 / 腿自洽误差 (°) | 对自身参考终点漂移 (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 1.337 | 1.576 | 40.72 | 233.6 | 0.127 | 18.43 / 11.47 | 0.104 |
| `dq_ema_004` | 1.103 | 1.441 | 36.03 | 214.0 | 0.126 | 18.60 / 11.75 | 0.153 |
| `dq_ema_008` | 0.960 | **1.353** | **32.79** | **200.7** | **0.108** | 18.60 / 11.66 | 0.231 |
| `dq_ema_012` | 0.848 | 1.399 | 37.82 | 234.7 | 0.119 | 19.01 / 12.19 | 0.253 |
| `dq_zero` | 0.000 | **1.365** | **32.36** | **182.3** | **0.077** | **14.83 / 11.59** | **0.020** |
| `s3_jacobian_dq` | 0.940 | 1.460 | 37.90 | 214.2 | 0.095 | 18.21 / 11.64 | 0.285 |
| `dq_ema_008_foot_roll_off` | 0.962 | 1.461 | 41.62 | 239.3 | 0.128 | 19.06 / 11.92 | 0.286 |

## 尚未解决的风险与局限

- 本机缺少 `sonic_low_latency` 权重与 5 段室内动捕配对实录（`Take_002/006/007/008/012`）。后续挂载对应资产或切换 `sonic_low_latency` 控制器时，建议补做交叉复核，确认 `ema`（$\tau=0.08\text{ s}$）与 `zero` 在不同策略观测结构下表现一致。
- 压平 `dq` 后，静止 6 mm 噪声下仍剩余约 `8.6–8.9 rad/s²` 的物理加速度本底（无噪为 `0.25 rad/s²`），来自位置参考 `q` 本身的毫米→度级几何噪声；进一步压低需依赖更高分辨率/更优多目融合或任务空间平滑，而非继续压 `dq`。

## 复现与实时流运行

```bash
# 单元与回归测试（含 S6 十动作 G1 + Roban S17 闭环验收）
outputs/local_cpu/runtime/bin/python scripts/run_local_cpu.py test

# 完整三基准闭环消融评测（产物写入忽略目录 outputs/jitter_mitigation_20261111/）
outputs/local_cpu/runtime/bin/python scripts/jitter_mitigation_eval.py --workers 8

# 海康四机位实时流（默认已启用配置中的 ema, tau_s=0.08；可按需切换 zero 或 passthrough 对照）
outputs/local_cpu/runtime/bin/python scripts/hik_realtime_stream.py --device cuda --gain-db 4.5 7 8 11.5
outputs/local_cpu/runtime/bin/python scripts/hik_realtime_stream.py --device cuda --gain-db 4.5 7 8 11.5 --dq-filter zero
```
