# g1_teleop

四路无标记视觉 → 人形机器人全身遥操作的核心包。目标机器人：宇树 G1 EDU（29 自由度）、乐聚 Roban 2.2（21 个身体自由度，另有 2 个头部自由度保持不动）。

本包不依赖旧包 `g1_imitation/`，由 `tests/test_isolation.py` 强制检查；移植代码的来源和改动记录在 [PROVENANCE.md](PROVENANCE.md)。操作入口和实验步骤见[根目录 README](../README.md)。

## 链路与配置

| 链路 | 组成 | 状态 | 主要配置（`configs/`） |
|---|---|---|---|
| G1 主线 | 视觉 50 Hz → GMR → 共享内存总线 → SONIC（`sonic_v11`，预瞄 0.25 s，TensorRT）→ 500 Hz 底层指令 | 实机运行 | `real_robot.json`（`runner`）、`retarget_gmr.json`、`wbc_sonic.json`、`wbc_controller.json` |
| G1 两视角腿部 MHE 路线 `r1 / r2 / r3` | 见[路线报告](reports/2026-11-22-two-view-leg-mhe-routes.md)；`teleopctl routes` 列出各路线的组成 | 仅仿真验证 | 随路线自动选择 |
| G1 吊架自动归位 / 上下身解耦 | 归位：MuJoCo 自碰撞预检后分阶段回到站姿；解耦：宇树 ai 服务按速度行走，`rt/arm_sdk` 跟随双臂 | 未上真机 | `g1_homing.json`、`g1_decoupled.json` |
| Roban 2.2 | 视觉 50 Hz → 关键点 IK（21 关节 + 根位姿）→ 552 B CRC-32 UDP（端口 `28766`）→ `scripts/roban_wifi_relay.py` → CycloneDDS → heft_pico | 实机运行 | `real_robot_roban.json`、`robot_roban_s17_21dof.json`、`retarget_keypoint_ik_roban_s17.json`、`wbc_heft_roban_s17.json`、`wbc_controller_roban_s17.json` |

`run_robot` 不带 `--policy` 时即为 G1 主线设置。`wbc_deploy/policies/` 另有 YAHMP（`teleopctl g1 --policy yahmp`），以及只用于仿真对照的 TWIST2、TWIST 适配器（`--policy twist2|twist`）；注意 `vision_to_physics`、`walking_benchmark` 不带 `--policy` 时默认用 `twist2`。

## 数据流与契约

```
camera_rig ──FrameBundle──▶ perception_3d ──Skeleton3D──▶ retargeting ──RobotReference──▶ bus ──▶ wbc_deploy ──MotorCommand──▶ G1 / MuJoCo
                         (Keypoints2D 内部)            (BodyFrames 内部)                              ◀──RobotState──

Roban：retargeting（关键点 IK）──RobotReference──▶ bus/udp_bus（552 B UDP）──▶ scripts/roban_wifi_relay.py ──▶ heft_pico
```

| 契约 | 文件 | 要点 |
|---|---|---|
| 约定 | `contracts/conventions.py` | 世界系右手，+X 前、+Y 左、+Z 上，地面 z=0；四元数 `[w,x,y,z]`；采集时间 = 相机 PTP 秒，跨进程年龄用主机单调时钟 |
| 关键点 | `contracts/keypoints.py` | 27 点 = COCO 身体 17 + 脚 6 + 掌指 4；左右镜像置换 |
| 消息 | `contracts/messages.py` | FrameBundle、Keypoints2D、Skeleton3D、BodyFrames、RobotReference（77 个 float64 打包）、RobotState、MotorCommand |
| 相机 | `contracts/camera.py` | 内外参、畸变、P = K[R\|t]、分档缩放 |
| 机器人 | `contracts/robot_spec.py`、`configs/robot_g1_29dof.json`、`configs/robot_roban_s17_21dof.json` | SDK 关节顺序、限位、力矩、站姿；按名字的双向重排表；G1 镜像规则已对照 MJCF 关节轴验证 |
| Roban 参考 | `contracts/roban.py` | 21 关节参考的打包格式，以及与 heft_pico 关节顺序的互换 |
| SMPL | `contracts/smpl.py` | SMPL 路线（`r2 / r3`）的 24 关节消息 |
| 接口 | `*/interfaces.py` | 2D 后端、3D 感知、重定向器、总线、整身策略、控制器 |

缺失数据用 NaN 或 None 表示，不填看似合理的值。不可观测的自由度（如骨盆俯仰）会标出 `free_axis` 和所用假设。

## 实时运行约定

| 项 | 约定 | 位置 |
|---|---|---|
| 帧率 | 相机与视觉 50 Hz（PTP + Action 触发，提前 15 ms 下发）；策略 50 Hz；底层指令 500 Hz | `configs/camera_rig.json`、`configs/wbc_controller.json` |
| 按帧数定义的参数 | 按 50 Hz 换算并保持时长（同步槽 5 = 100 ms 等）；`publish_veto.degraded_streak_frames` 为 5 帧，即 100 ms | `configs/camera_rig.json`、`configs/vision_process.json` |
| 参考调理 | 按发布时间在 `now − 40 ms` 处插值，再做 45 ms 低通；速度直接用视觉进程算出的值；SONIC 预瞄再落后 0.24 s | `configs/wbc_controller.json` 的 `reference_conditioning` |
| 时间基准 | 跨进程时间都是主机 `CLOCK_MONOTONIC`。它会被自动校时服务调快调慢（实测 +1000 到 +1400 ppm），相机拍照调度因此会对不准，实验期间要 `sudo timedatectl set-ntp false` | `camera_rig/clock.py`、`camera_rig/capture.py` |
| 控制停顿 | 机器人状态旧于 20 ms 或策略目标旧于 60 ms 时，先原样重复上一条指令最多 80 ms（跟随中随后平滑回站姿），更长才阻尼；`stall_hold_ms = 0` 则立即阻尼 | `configs/wbc_controller.json` 的 `watchdog`、`wbc_deploy/controller.py` |
| 垃圾回收 | 上力确认后、控制线程启动前 `gc.collect()` + `gc.freeze()` | `runtime/robot_process.py` |
| 运行记录 | 每 20 ms 一行：所用视觉帧的 `ref_seq`、拍摄与发布时刻、参考状态，策略推理与迟到，指令循环卡顿，状态延迟，垃圾回收；统计文件里有 `timing_spikes` 慢拍事件，阈值在 `configs/real_robot.json` 的 `runner.timing_log` | `runtime/robot_process.py` |

## 目录

| 目录 | 内容 |
|---|---|
| `configs/` | JSON 配置（机器人环境没有 YAML 解析器）；`assets.json` 与各包的 `assets_<pkg>.json` 分片：仓库相对路径 + sha256 |
| `camera_rig/` | 同步采集（PTP + Action）、成组校验、原始录制与确定性回放、PTP→主机时钟映射、标定与覆盖率 |
| `perception_3d/` | 3A（ONNX Runtime）/ 3B（TensorRT）2D 后端、检测策略、三角化、时域滤波、合理性门控、管线 |
| `retargeting/` | 体坐标系、关键点 IK、GMR、两视角腿部 MHE（`gmr_mhe.py`、`anisotropic_mhe.py`）、SMPL-IK、heft 参考、操作员标定 |
| `bus/` | 共享内存 seqlock（G1 默认）、UDP（Roban）、heft DDS、Redis 适配；只保留最新一帧，不排队 |
| `wbc_deploy/` | 状态机与安全监控、姿态对齐门禁、上力前自碰撞检查、策略适配（SONIC / YAHMP / heft，TWIST2 / TWIST 仅仿真对照）、Unitree SDK2 传输、吊架归位、上下身解耦、Roban 仿真 |
| `runtime/` | 视觉进程与机器人进程 |
| `eval/` | 离线指标（可以非因果）与数据集加载器 |
| `tools/` | 命令行入口 `python -m g1_teleop.tools.<name>` |
| `tests/` | `test_<pkg>_*.py`；缺资产时跳过，sha256 不符时失败，硬件测试默认不运行 |
| `reports/` | 当前配置与已知问题所依据的实验报告，见[索引](reports/README.md) |

## 运行环境与测试

| 环境 | Python | 用途 |
|---|---|---|
| `outputs/local_cpu/runtime/bin/python` | 3.11.9 | 视觉与重定向（onnxruntime-gpu、numba、mink、cv2） |
| `outputs/g1_robot/runtime/bin/python` | 3.10.12 | 机器人侧（unitree_sdk2py、cyclonedds、onnxruntime CPU；没有 mink、cv2、torch） |
| `outputs/g1_robot/runtime_gpu/bin/python` | 3.10.12 | 机器人侧 GPU 版（同上，onnxruntime-gpu 1.22 + CUDA 12.9 / cuDNN 9.10，TensorRT 10.9 用 `trt10_libs` 资产）；`scripts/setup_g1_robot_gpu_env.sh` 建，锁文件 `envs/robot_gpu.lock.txt`；SONIC `--policy-backend tensorrt` 用 |

```bash
cd /home/pku/projects/multiview-3d-pose-estimation
OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m pytest g1_teleop -q
OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python  -m pytest g1_teleop -q
OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m pytest tests -q
```

根目录 `tests/` 是操作入口（`teleopctl` / `g1ctl`、启动器、tmux 任务）的测试。

- 机器人侧会导入的代码必须兼容 Python 3.10，可选的重依赖放到函数内延迟导入。
- 生成物写入 `outputs/g1_teleop/`，第三方源码放 `outputs/third_party/`，两处都不入库。
- 硬件测试标记为 `hardware`，只有操作员设置 `G1T_HARDWARE=1` 才运行。

## 2D 后端耗时（RTX 5090 本机实测）

本机相机组标定图像 812×620 BayerRG8，15 帧 × 20 次重复，`tools/bench_perception.py`；测量时 GPU 与 CPU 有其他任务共享，仅供参考：

| 后端 / 检测策略 | 姿态网络 p50 | 总耗时 p50 / p99 |
|---|---|---|
| 3A（ORT CUDA fp16）/ on_loss | 2.04 ms | 3.79 / 4.13 ms |
| 3B（TensorRT 10.9 fp16）/ on_loss | 1.24 ms | 3.23 / 3.59 ms |
| 3A / every_frame | 2.10 ms | 12.05 / 14.48 ms |
| 3B / every_frame | 1.25 ms | 11.13 / 11.52 ms |

YOLOX 检测（四视角约 8 ms）只要运行就占大头；on_loss 策略下 300 帧里只有 1 帧运行了检测。三角化 + 滤波 + 门控合计 0.18 / 0.20 ms。

3B 与 3A 的一致性（同一批图像，各自闭环裁剪）：2D 中位差 0.78 px；三角化后 3D 中位差 2.55 mm，p90 5.20 mm，最大 45.9 mm。目标为 3D 差异 < 5 mm：中位数达标，p90 和最大值不达标。

## 标定

`python -m g1_teleop.tools.calibrate_rig --session <目录>`：输出写到 `outputs/g1_teleop/calibration/<名字>/`。回归测试见 `tests/test_calib_regression.py`。标定板厚度和方格边长都必须用尺子量：这两个数填错，任何检查都发现不了，只会让整个坐标系一起平移或缩放。

调整相机后，用 `python -m g1_teleop.tools.rig_coverage --calib <新标定>` 查看全身覆盖范围。采集与求解的命令见 [docs/operations/command.md](../docs/operations/command.md)。
