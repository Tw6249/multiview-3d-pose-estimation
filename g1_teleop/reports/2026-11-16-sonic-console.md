# SONIC 接入控制台与预瞄延迟扫描（2026-11-16）

范围：MuJoCo（`walking_benchmark`，TwistPlant 1 ms，`wrist_implicit_damping`）。**仅仿真，SONIC 在 g1_teleop 下未上过真机。**

## 改动

- `tools/run_robot.py`：新增 `--preview-s`（只允许 `--policy sonic`，否则报错退出）；启动时打印实际延迟；stats 写入 `policy_describe`（含 `preview_s`、`effective_preview_s`、ONNX sha256）。
- `wbc_deploy/policies/sonic.py`：新增 `effective_preview_s = round(preview_s / control_dt_s) * control_dt_s`。50 Hz 下 0.25 s → 12 拍 = **0.24 s**，0.5 s → 25 拍 = 0.5 s。
- `scripts/g1_launcher.py`（GTK 与 Web 共用后端）：策略选项新增 `sonic_p025`、`sonic_p05`，映射到 `--policy sonic --preview-s 0.25 / 0.5`；离线评测（`vision_to_physics`、`walking_benchmark`）同样透传；未知策略在 `ctrl_start` / `sim_v2p_start` / `sim_bench_start` 一律拒绝。
- `scripts/g1_web_console.py`：下拉框显示中文标签，参数区显示预瞄值，未上真机的策略（YAHMP、SONIC）在真机模式下显示警告，落地启动 SONIC 时确认框追加"双脚承重、先站立后啮合"。
- 安全门限未改：SONIC 沿用 `wbc_sonic.json` 的 `max_tracking_error_rad = 2.2`、`max_target_rate_rad_s = 36`（全局默认 1.2 / 12），过矩、倾角、关节速度、断流门限不变。

## 预瞄扫描（path 模式，10 段，同一批因果重定向参考）

| preview_s | 存活 | 滞后中位 | 抖动 p95 均值 / 最大 (°) | 存活段最大倾角 (°) |
|---|---|---|---|---|
| 0 | 8/10 | 140 ms | 0.71 / 0.95 | 29.1 |
| 0.2 | 8/10 | 220 ms | 0.63 / 0.99 | 36.7 |
| **0.25** | 8/10 | 260 ms | 0.56 / 0.92 | 27.4 |
| 0.3 | 8/10 | 320 ms | 0.55 / 1.25 | 27.1 |
| **0.5** | 8/10 | 520 ms | 0.45 / 0.68 | 24.4 |

- 所有设置下跌倒的都是 `walk_w3` 和 `walk_cont_140s`（TWIST2、YAHMP 同样在这两段跌倒），预瞄不能挽救。
- 抖动随预瞄单调性不严格：0.2 s 在 `seq2_sp` 出现 37° 倾角，0.3 s 在 `walk_edge` 最大抖动 1.25°。0.25 s 与 0.5 s 两档在本组数据中没有出现比 0 s 更差的最坏值。

控制器模式（完整状态机 RAMP→STANCE→对齐→CLUTCH→TRACK）：0.25 s 与 0.5 s 均在 `walk_w2`、`walk_w0` 完成 TRACK、无阻尼；`walk_w4` 对齐门禁未通过（`deviation`），停在 STANCE 未啮合，与 YAHMP 相同。

## 未验证 / 风险

- 真机：吊架悬空时不得对 SONIC 啮合（旧链路实测与仿真复现踝 3–4 Hz 振荡），吊架阶段只用 `pd_reference`；落地需双脚承重。
- ~~观测向量未与上游对照~~：已于同日按上游源码逐项核对，一致（见下节）；尚未做同输入数值逐位比对（未编译上游 C++）。
- 未用真机参考日志做 SONIC 力矩余量回放；TWIST2 最近一次地面运行以 `motor_overtorque` 停机。
- 演练模式需要外部 unitree_mujoco DDS 仿真器，本次未跑 DDS 演练；Web 页面 JS 未做浏览器内验证（本机无 node）。

## 首批真机地面运行（02:14–02:27，4 次，`sonic_p05`）与修正

结局：`motor_overtorque`、`operator_damping`、`lowstate_stale` ×2。安全门限未改。

**卸力（`lowstate_stale`）**：最后一次在 STANCE 静站（倾角 1.3°）时，主循环与 LowState 回调同时停顿约 50 ms，LowState 年龄 20.24 ms > 20 ms 门限。4 次 SONIC 运行主循环抖动 p99 2.3–2.9 ms、LowState 年龄最大 7.5–22.4 ms；同机 TWIST2 为 0.8–1.3 ms / ≤7.5 ms。SONIC 单步 7.4–7.6 ms（本机空载 5.0 ms，其中 Python 0.3 ms，ORT 推理释放 GIL）。
- 原因（已复现）：`g1_teleop` 视觉进程没有 CPU 亲和性设置（旧 g1_imitation 推流会避开机器人核），其线程可运行在机器人进程独占的 `[2,4,6,7]` 上。本机复现：4 个满载进程放在 `[2,4,6,7]` 时主循环抖动 p99 2.92 ms、策略 11.2 ms（真机 2.90 ms / 7.6 ms）；放在 `8-23` 时 0.14 ms / 6.1 ms。未在本机复现出 >20 ms 的停顿。
- 修正：`run_vision` 凡向总线发布即把全部线程移出 `wbc_controller.rates.cpu_affinity`（`--no-cpu-isolation` 可关）；SONIC ORT `allow_spinning = false`（旧链路已验证的设置）。

**抖动**：STANCE 中 SONIC 目标关节角的二阶差分 RMS（50 Hz）手臂平均 0.022 rad，TWIST2 0.0049；TRACK 中腰滚转/俯仰目标在 ±0.52 rad 限位间打满，与实测相关系数 0.01 / −0.21（TWIST2 0.85 / 0.65）。
- 已按上游 `gear_sonic_deploy`（45c03fac）逐项核对观测：编码器模式字段（g1 = 0 + 3 个 0）、参考窗口、锚点 6D（按机器人航向）、历史（角速度、q − default、原始 dq、上一拍动作、重力方向，旧→新）全部一致。
- 发现配置错误：踝俯仰 kp/kd 为 42.75 / 2.72（3× 5020，继承自旧链路），训练与上游部署均为 2× 5020 = 28.50 / 1.81；已改，并加测试按上游公式校验全部 29 关节。修正后仿真步行基准：存活不变（8/10），抖动 p95 均值 0.556→0.534°（0.25 s）、0.451→0.420°（0.5 s）。
- 仿真中未能复现真机抖动：干净仿真手臂 0.0008；加 8–15 ms 推理延迟或 40 ms 停顿无变化；关节速度噪声需 0.2–0.3 rad/s 才达到真机量级，而同样噪声下 TWIST2 更敏感（0.060 vs 0.030），与真机 TWIST2 平稳矛盾。**抖动根因未确定**；踝增益和计算时序是已修正的两个与训练/上游不一致之处，是否消除抖动需真机复测。

## SONIC GPU 推理（TensorRT fp32）

- 新环境 `outputs/g1_robot/runtime_gpu`（`scripts/setup_g1_robot_gpu_env.sh`，锁文件 `envs/robot_gpu.lock.txt`）：与 CPU 机器人环境同一套固定版本，onnxruntime → onnxruntime-gpu 1.22.0，加 CUDA 12.9 / cuDNN 9.10 运行库（版本同视觉环境）；TensorRT 10.9 复用资产 `trt10_libs`。原 CPU 环境未改。SDK CRC 自检在新环境通过。
- `wbc_sonic.json onnx_runtime.backend`：默认 `cpu`；`run_robot --policy-backend cuda|tensorrt`。GPU 不可用或会话未落在所请求的提供器上即报错退出（不回退 CPU，不上力）。启动时预热 5 次（TensorRT 引擎缓存 `outputs/g1_teleop/trt_cache/sonic_v11`，冷构建 3–7 s）。
- 控制台 `sonic_p025` / `sonic_p05` 改为用 `runtime_gpu` + `tensorrt` 启动；GPU 环境不存在时拒绝启动。离线评测仍走 CPU。
- 数值：与 CPU 输出最大差 9.5e-7（TensorRT）/ 1.4e-6（CUDA）；测试 `test_sonic_gpu_backend_matches_cpu` 要求目标关节角差 < 1e-4 rad。
- 时序（本机复刻机器人进程：500 Hz 主循环 + 1 kHz 状态回调 + 50 Hz SONIC，绑核 `[2,4,6,7]`，各 30 s）：

| 条件 | 后端 | 策略单步 p50 / p99 / 最大 (ms) | 主循环偏差 p99 / 最大 (ms) | 状态年龄最大 (ms) |
|---|---|---|---|---|
| 空载 | CPU | 5.46 / 6.61 / 8.93 | 0.22 / 3.39 | 3.8 |
| 空载 | TensorRT | 0.65 / 0.98 / 1.68 | 0.24 / 2.85 | 3.9 |
| 机器人核上 4 个满载进程 | CPU | 9.68 / 14.97 / 18.05 | 2.91 / 5.96 | 8.0 |
| 机器人核上 4 个满载进程 | TensorRT | 0.51 / 0.59 / 4.04 | 2.91 / 2.92 | 5.5 |
| GPU 上连续 RTMW 负载（约 85 %） | TensorRT | 1.64 / 2.70 / 2.96 | 0.07 / 2.35 | 2.3 |

  GPU 消除了策略推理的 CPU 占用与长尾；但机器人核被抢占时主循环偏差 p99 仍为 2.9 ms，这部分只能靠视觉进程的核隔离（`run_vision` CPU isolation）解决。真机效果未测。

## 上电前姿态门限：手腕按关节放宽（操作员决定，2026-11-16 04:2x）

- 背景：吊架上 04:11 / 04:13 两次 `startup_pose_unsafe`，超限的是右肩 yaw 1.70 rad、左右腕 roll 1.55–1.97 rad（卸力后手臂垂挂扭转）；04:13 那次 RAMP 路径自碰撞预演 `violations = []`。
- 改动：`wbc_controller.json startup.max_initial_stance_deviation_rad_per_joint`：腕 roll 2.05、腕 pitch / yaw 1.70 rad（机械限位 ±1.9722 / ±1.6144 + 约 0.08 rad），其余关节仍为 1.50 rad。RAMP 的自碰撞预演、0.5 rad/s 关节限速、增益软启动不变；未知关节名或非正值的配置直接报错。
- 测试：前臂扭转、其余接近站姿 → 通过并按限速归位；右肩 yaw 1.70 rad → 仍拒绝；腕 roll 2.2 rad → 拒绝；11-11 实测垂挂姿态（左手压入髋部）加腕扭转 → 被自碰撞预演拒绝（`startup_self_collision_risk`）。
- 统计文件新增 `precheck`：上电前检查结果与完整实测关节角 / 速度，拒绝启动也能离线复现。
- 另：编码器、解码器各用一份 SessionOptions，消除 TensorRT 插件重复注册警告。
