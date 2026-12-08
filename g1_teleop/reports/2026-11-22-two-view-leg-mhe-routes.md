# 三条两视角腿部各向异性 MHE 遥操作路线接入与仿真对照（2026-11-22）

范围：面向 4 相机转身自遮挡时腿部关键点退化为 2 视角的场景，将仿真验证过的三条**可选（opt-in）**遥操作路线完整接入代码、配置、CLI、操作台启动器与基准工具。**全部闭环指标均来自日志重放与 MuJoCo `TwistPlant`（1 ms PGS，`wrist_implicit_damping`）仿真，不是真机验证。** 默认主线（`retargeter="gmr"`、`smpl_stream.enabled=false`、`sonic` Mode 0）与全部真机安全门限保持不变。

## 结论

1. **共享机制与不变量**：`Skeleton3D` 新增可选的三角化 `3×3` 协方差字段 `covariance_m2`（`Perception3DPipeline` 在有效新鲜点上直接挂接），经纯 NumPy 共享模块 `anisotropic_mhe.py` 为两条重定向管线提供一致的 2 视角腿部保守门控、沿深度射线定向降权的各向异性 `3×3` 刚度 + Cauchy IRLS，以及因果 $SE(3)$ 骨盆 6D MHE（零前瞻延迟）。操作员标定、躯干、双臂、脚掌 6D 朝向（`toes/heel`）与头部严格维持 `>=3` 视角，绝不向 2 视角放宽。
2. **三条可选路线各有明确生态位**：
   - **路线 1（`gmr_mhe` + SONIC v1.1 Mode 0，`preview_s=0.25 s`）**：路径跟踪比最高（`0.686`）、实采转身漏步最少（3 段均值 `miss` 合计 `22`）、Stage 3 遮挡转身倾角最低（`4.92–5.03°`），并直接兼容现有 `G1Controller` 与主总线；适合作为当前默认主线的直接升级候选。
   - **路线 2（`smpl_ik_v2` `neutral_beta` + `sonic_lowlat` Mode 2，`preview_s=0.06 s`）**：端到端延迟最低（5 段均值 `112 ms`，Stage 3 `160 ms`，比 GMR 少约 `140 ms`）、5 段净位移比最高（`0.569`）、3 段实采转身倾角最低（`6.15°`，首次低于 GMR 的 `7.12°`）、2 视角右膝还原最准（`1.01–1.50°`，相关 `+0.775 / +0.891`）。
   - **路线 3（`smpl_ik_v2` `fitted_beta` + `sonic` v1.1 Mode 2，`preview_s=0.18 s`）**：5 段与 3 段实采抖动 p95 最低（`0.461°` / `0.396°`）、多余抬脚与短促碎步最少（5 段合计 `ext=37`、`sh=40`），把 `smpl_ik` 基线 791 帧（最长 7.36 s）右腿冻结降到 3 帧（0.08 s）；适合稳态行走演示。
3. **负面结果与未采用假设**：
   - 路线 2 在高动态 25 Hz 片段 `seq2_sports` 上倾角与短碎步高于 `v11`（`tilt_p95 = 18.13°`、`sh = 41` 对 `13.87°`、`sh = 20`）；`sonic_lowlat` 尚未经过真机验证。
   - 路线 3 在慢速原地转身阶段较保守（5 段 `miss = 98`，Stage 3 滞后 `340–360 ms`，左右脚漏步 `4–7` 次）。
   - 已证伪、未合入的假设：① GMR 侧 2 视角余弦定理膝角先验（`v3_bent_knee_ka`）反而增加闭环碎步（5 段 `sh: 50 -> 65`，`ext: 41 -> 52`）；② GMR 侧重权重三角骨向量（`w_thigh=w_shank=4000`）破坏干净 4 视角对齐（膝角 RMSE `0.75° -> 2.81°`）；③ SMPL v1.1 侧骨盆侧倾衰减（`pelvis_roll_share=0.35`）对 3 段实采倾角几乎无改善（`8.13° -> 8.02°`），说明路线 2 的约 `2°` 倾角优势来自 `sonic_lowlat` 的 4 帧 body-frame 编码器。
4. **判断**：三条路线全部以 **opt-in** 形态保留在仓库中供后续完整 `G1Controller` 闭环复核与实机前评估，**不替代默认主线**；上真机前仍需按 `AGENTS.md` 完成控制器全流程与真机标定/安全门限验证。

## 接入清单

| 环节 | 文件 | 改动摘要 |
|---|---|---|
| 契约与感知协方差 | `g1_teleop/contracts/messages.py`<br>`g1_teleop/perception_3d/pipeline.py` | `REFERENCE_SOURCE_CODES` 新增 `gmr_mhe` (8) 与 `smpl_ik_v2` (9)；`Skeleton3D` 增加可选 `covariance_m2: (27, 3, 3)` m² 与校验；`Perception3DPipeline` 在新鲜有效关键点上挂接三角化协方差 |
| 共享纯 NumPy 核心 | `g1_teleop/retargeting/anisotropic_mhe.py` | `so3_exp` / `so3_log`、`anisotropic_weight_and_prec`、`gate_two_view_legs`（仅标定后放宽四肢腿部 `knee/ankle`）、`Pelvis6dMheSolver`（零 MuJoCo/Mink/SciPy 依赖，Py3.10 与 Py3.11 通用） |
| 路线 1（`gmr_mhe`） | `g1_teleop/retargeting/gmr_mhe.py`<br>`g1_teleop/configs/retarget_gmr_mhe.json` | `GmrMheRetargeter`：各向异性 2 视角腿部 MHE + 骨盆 6D MHE + 弯曲三角膝目标（`exact_gmr_bent_knee_vec`，消除 `leg_reach_scale=0.982` 导致的 3–4 cm 偏移）+ 脚掌不可观测偏航降权（`w_yaw_unobs=40`，保留脚底水平刚度 `2500`）+ 5 帧恢复斜坡 + 近伸直奇异区加速度平滑 |
| 路线 2 & 3（`smpl_ik_v2`） | `g1_teleop/retargeting/smpl_ik_v2.py`<br>`g1_teleop/configs/retarget_smpl_ik_v2.json` | `SmplIkV2Retargeter`（纯 NumPy/SciPy，支持 `neutral_beta` / `fitted_beta`）：各向异性 3×3 腿部权重 + Cauchy IRLS + 骨盆 6D MHE + 5 帧恢复斜坡 + 二阶常速角加速度正则 |
| 运行时 / 性能 / 日志 | `g1_teleop/runtime/vision_process.py`<br>`g1_teleop/configs/vision_process.json`<br>`g1_teleop/tools/run_vision.py` | 注册 `gmr_mhe` 与 `smpl_ik_v2`；新增 `--smpl-only` 快速通道（路线 2/3 默认跳过无用 GMR 求解并只开 SMPL 总线，省去 2.8–6 ms/帧）；进度日志输出 `smpl_ms`；`log.npz` 持久化 `covariance_m2`（`float32`）；`run_vision` 支持 `--route default/r1/r2/r3` |
| 用户友好操作台 / Web / 补全 | `scripts/g1_launcher.py`、`scripts/g1_session.py`<br>`scripts/g1ctl.py`、`scripts/g1_web_console.py`<br>`scripts/g1ctl_completion.bash`、`g1_teleop/tools/smpl_sonic_benchmark.py` | 统一路线目录 `default/r1/r2/r3`；无参 `g1ctl` 中文循环主菜单、`g1ctl routes` 速查、`g1ctl go [r1/r2/r3]` 自动配对与错配重启提示、`g1ctl stream r1/r2/r3`、`g1ctl ctrl --route r1/r2/r3/auto`、`g1ctl compare` 一键四路线离线对照、`g1ctl completion` 自动补全；只读 Web 监控页展示当前推流路线 |
| 单元测试 | `g1_teleop/tests/test_anisotropic_mhe_routes.py`<br>`tests/test_g1ctl.py`、`tests/test_g1_session.py` | 覆盖各向异性核心、骨盆 MHE、2 视角门控边界、协方差契约、`smpl_only` 与 `covariance_m2` 日志、双路线重定向、循环菜单、路线快捷命令、自动匹配与错配拦截 |

## 启动命令速查（用户友好入口 · Opt-in）

无需记忆长参数：直接运行 **`g1ctl`** 打开中文交互主菜单，运行 **`g1ctl routes`** 查看 4 条路线对比，或运行 **`g1ctl go`** 按提示选路线（默认回车为 `0` 默认主线），也可直接传入一位短名（`default` / `r1` / `r2` / `r3`）：

| 路线 | 短名 / 别名 | 定位 | 一键实验向导（自动配对视觉与控制器） | 分步短命令（控制器端加 `--sim` 可本地仿真） | 离线基准变体 |
|---|---|---|---|---|---|
| **默认主线** | `default` / `0` | 3 视角 GMR + SONIC v1.1（真机主线） | `g1ctl go` | `g1ctl stream` + `g1ctl ctrl --ground` | `gmr_sonic_v11` |
| **路线 1** | `r1` / `1` / `gmr_mhe` | 主线兼容 · 高跟踪召回 · 低遮挡转身倾角 | `g1ctl go r1` | `g1ctl stream r1` + `g1ctl ctrl --ground --route r1` | `gmr_mhe_sonic_v11` |
| **路线 2** | `r2` / `2` / `lowlat` | 最低延迟 · 强遮挡还原 · 低实采倾角 | `g1ctl go r2` | `g1ctl stream r2` + `g1ctl ctrl --ground --route r2`（自动 0.06 s） | `smpl_v2_sonic_lowlat_neutral` |
| **路线 3** | `r3` / `3` / `smooth` | 极致丝滑 · 最低抖动与碎步（稳态演示） | `g1ctl go r3` | `g1ctl stream r3` + `g1ctl ctrl --ground --route r3`（自动 0.18 s） | `smpl_v2_sonic_v11` |

> 注：控制器端传 `--route auto` 可自动匹配当前运行的视觉推流路线；`g1ctl go` 检测到已有视觉推流路线不匹配时会自动询问重启切换。底层 `run_vision` / `run_robot` 高级参数（`--retargeter gmr_mhe`、`--smpl-retargeter smpl_ik_v2 --smpl-shape neutral_beta|fitted_beta`、`--encoder-mode smpl`）全部向后兼容。

## 仿真闭环对照

设置：MuJoCo `TwistPlant`（1 ms，`wrist_implicit_damping`）；5 段评测集为 3 段实采转身片段（`035713_turn`、`041508_turn`、`045209_turn`）与 2 段 MPI-INF-3DHP 片段（`seq2_upright`、`seq2_sports`），全部 5/5 存活；Stage 3 为 `041508` 336° 转身 4 相机 Oracle 上注入 16 s 右踝 2 视角遮挡（场景 A 正交 90° `127+150`，场景 B 并排 58° `127+131`）。

### Stage 2：5 段总览（与 3 段实采转身）

| 变体 | 存活 | 右腿冻结帧（最长） | 5 段路径比 | 5 段净位移比 | 5 段滞后 | 5 段 / 3 段倾角 p95 | 5 段 / 3 段抖动 p95 | 5 段步态（`lo / ref / ext / sh / miss`） |
|---|---|---|---|---|---|---|---|---|
| `GMR`（默认 3v 基线） | 5/5 | 322（1.74 s） | 0.661¹ | 0.577¹ | 252 ms | 9.62° / 6.82° | 0.585° / 0.555° | 146 / 179 / 45 / 57 / 78 |
| `smpl_ik`（SMPL v1 基线） | 5/5 | 791（7.36 s） | 0.580 | 0.430 | 212 ms | 10.39° / 10.07° | 0.559° / 0.523° | 124 / 155 / 52 / 53 / 83 |
| **路线 1：`gmr_mhe` + v1.1 (0.25 s)** | 5/5 | **1（0.00 s）** | **0.686** | 0.486 | 252 ms | 9.88° / 7.12° | 0.592° / 0.576° | 142 / 189 / 41 / 50 / 88（3 段实采 `miss=22, sh=8`） |
| **路线 2：`smpl_ik_v2` neutral + lowlat (0.06 s)** | 5/5 | **3（0.08 s）** | 0.570 | **0.569** | **112 ms** | **8.78° / 6.15°** | 0.572° / 0.525° | 131 / 171 / 49 / 73 / 89（`seq2_sports` `sh=41`） |
| **路线 3：`smpl_ik_v2` fitted + v1.1 (0.18 s)** | 5/5 | **3（0.08 s）** | 0.540 | 0.478 | 204 ms | 9.27° / 8.13° | **0.461° / 0.396°** | 107 / 168 / **37 / 40** / 98 |

¹ 默认 3v `GMR` 在 `041508_turn` 上因长期双脚缺失，`track_share` 仅 `0.419`（其余各 2v 路线均为 `0.894`），导致默认 `GMR` 的 3 段实采 `miss` / 倾角包含大量原地保持期，不可直接当作遮挡期间的跟踪质量。

### Stage 3：336° 转身 16 s 右踝 2 视角遮挡（场景 A 正交 90° / 场景 B 并排 58°）

| 变体 | 右腿冻结帧（A / B） | 右膝 RMSE vs Oracle（A / B） | 右膝相关（A / B） | 滞后（A / B） | 倾角 p95（A / B） | 抖动 p95（A / B） | 右脚 `sh / ext / miss`（A / B） |
|---|---|---|---|---|---|---|---|
| `GMR`（默认 3v） | 126 / 126（`track 0.158`） | 3.40° / 3.40° | +0.069 / +0.069 | 280 / 280 ms | 2.71° / 2.71°（静止） | 0.095° / 0.095° | 0 / 0 / 6（全冻结） |
| `smpl_ik`（SMPL v1） | 800 / 800 | 2.62° / 2.62° | 0.000 / 0.000 | 380 / 380 ms | 8.37° / 8.37° | 0.628° / 0.628° | 5 / 3 / 4（左脚 `sh=11, ext=7`） |
| **路线 1：`gmr_mhe` + v1.1** | **0 / 4** | 2.92° / 2.21° | +0.588 / +0.767 | 260 / 260 ms | **5.03° / 4.92°** | **0.460° / 0.435°** | **2 / 3 / 2** \| **3 / 3 / 2** |
| **路线 2：`smpl_ik_v2` neutral + lowlat** | **0 / 4** | **1.50° / 1.01°** | **+0.775 / +0.891** | **160 / 160 ms** | 7.55° / 8.16° | 0.543° / 0.485° | 7 / 4 / 3 \| 5 / 2 / 3 |
| **路线 3：`smpl_ik_v2` fitted + v1.1** | **0 / 4** | 1.74° / **1.00°** | +0.699 / **+0.895** | 360 / 340 ms | 8.88° / 8.90° | 0.502° / 0.502° | 5 / 3 / 4 \| **2 / 2 / 4** |

### 完整 `G1Controller` 状态机闭环对照（6 段：4 段 50 Hz 真机会话 + 2 段 MPI3DHP）

按 [2026-11-20 报告](2026-11-20-smpl-switchable-integration.md) 同口径，全部 4 条路线经同一 `G1Controller(stage="ground", no_alignment=True, engage_after_s=3.0)`（3 s 站立接入、2 s 离合、35° 地面安全锁存、36 rad/s 速率限制器与真实 `loss_fallback`）运行，无任何按分支修改物理参数的行为（`exp8_full_controller_matrix.json`）：

| 路线 | 存活（ALL-6） | 右腿冻结帧（ALL-6 / REAL-4） | 倾角 p95（ALL-6 / REAL-4 / TURN-3） | 最大倾角（REAL-4 / ALL-6） | 抖动 p95（ALL-6 / REAL-4） | 最差 0.5 s 窗口均值（ALL-6 / TURN-3） | 肘误差（ALL-6 / REAL-4） | 滞后（ALL-6 / REAL-4） | 路径比（ALL-6） | 速率限幅拍数（REAL-4 / ALL-6） |
|---|---|---|---|---|---|---|---|---|---|---|
| `default`（3v GMR + v1.1） | 6/6 | 323 / 310 | 8.26° / 5.59° / 5.76° | 12.19° / 22.94° | 0.479° / 0.409° | 0.897° / 0.635° | 18.39° / 20.44° | 253 / 255 ms | **0.672** | **29 / 270** |
| **路线 1（`r1`：`gmr_mhe` + v1.1）** | **6/6** | **1 / 0** | 8.74° / 6.29° / 6.64° | 12.98° / 22.02° | 0.466° / 0.404° | 0.876° / 0.569° | 13.70° / 13.71° | 247 / 245 ms | **0.672** | 35 / 282 |
| **路线 2（`r2`：SMPL v2 neutral + lowlat）** | **6/6** | **1 / 0** | **8.00°** / 6.20° / **5.56°** | **10.63°** / 24.80° | 0.495° / 0.379° | 0.936° / 0.521° | 11.52° / 8.52° | **110 / 110 ms** | 0.580 | **126 / 1226**（偏高） |
| **路线 3（`r3`：SMPL v2 fitted + v1.1）** | **6/6** | **1 / 0** | 9.34° / 8.63° / 7.85° | 13.67° / **21.68°** | **0.401° / 0.322°** | **0.794° / 0.357°** | **10.36° / 7.74°** | 203 / 205 ms | 0.537 | 58 / 351 |

**完整控制器闭环补充发现（含负面结果）**：
- **全部 24 组零摔倒、零 35° 安全锁存**：三条新路线在 4 段 50 Hz 真机会话（含 `051351` 丢失-恢复段）上均把右腿冻结从 310 帧降到 **0 帧**。
- **路线 2 的新暴露负面项**：虽然 `r2` 在真实 50 Hz 片段上实现了最低滞后（`110 ms`）、最低转身倾角（`5.56°`）和最低真机最大倾角（`10.63°`），彻底扭转了 2026-11-20 旧版 SMPL 倾角偏高的问题，但经真实 `G1Controller` 后，其 36 rad/s 目标速率限幅触发次数明显偏高（REAL-4 `126` 拍对 `default/r1` 的 `29/35` 拍；ALL-6 `1226` 拍，且 `seq2_sports` 最差窗口 `1.441°`、`w>0.5° = 51`）。上真机前应先在吊架/站立及小幅动作中观察电机高频响应。
- **建议真机试跑顺序**：① **`r1`（`gmr_mhe`）最先试跑**（复用已上真机的 SONIC v1.1 Mode 0、限幅拍数与默认几乎一致、全指标持平或优于默认、且零右腿冻结）；② **`r3`（SMPL v2 fitted + v1.1）次之**（最丝滑、肘误差 7.74°、限幅仅 58 拍，需关注 8.6° 级倾角）；③ **`r2`（SMPL v2 neutral + lowlat）第三**（延迟减半且真机片段倾角最低，但 `sonic_lowlat` 未上过真机且速率限幅触发约 4×，需单独渐进验证）。

### 本机 50 Hz 视觉与 RTX 5090 TensorRT 推理耗时实测（`exp9`）

| 环节 | 配置 | p50 | p95 | p99 | max | 说明 |
|---|---|---|---|---|---|---|
| 视觉单帧（合成 50 Hz 跟踪态） | `default`（`gmr`） | 3.13 ms | 3.21 ms | 3.25 ms | 3.30 ms | 主线基线 |
| 视觉单帧 | `r1`（`gmr_mhe`） | 5.94 ms | 6.03 ms | 6.27 ms | 6.82 ms | 余裕充足 |
| 视觉单帧 | `r2` 双流（`gmr + smpl_ik_v2`） | 12.28 ms | 12.48 ms | 12.62 ms | 12.68 ms | 串行双跑，叠加感知逼近 20 ms |
| 视觉单帧 | `r2` / `r3` **`--smpl-only`** | **9.48 ms** | **9.66–9.67 ms** | **9.68–9.73 ms** | **9.70–9.75 ms** | 跳过 GMR 省去 2.8 ms（活跃行走省 4–6 ms） |
| 策略单步（CPU 1 线程） | `sonic` v1.1 (g1 / smpl) / `lowlat` | 7.38 / 7.28 / 7.06 ms | 7.56 / 7.49 / 7.19 ms | 7.71 / 7.69 / 7.30 ms | 8.31 / 7.98 / 10.28 ms | CPU 基线 |
| 策略单步（**RTX 5090 TensorRT**） | `sonic` v1.1 (`g1` / `smpl`) | **0.47 / 0.46 ms** | **0.48 / 0.47 ms** | **0.48 / 0.47 ms** | **0.49 / 0.48 ms** | 250 拍连续实测 |
| 策略单步（**RTX 5090 TensorRT**） | `sonic_lowlat` (`smpl`) | **0.38 ms** | **0.39 ms** | **0.40 ms** | **0.40 ms** | 比 v1.1 更快，20 ms 周期内占比 < 2% |

## 回归测试

- 视觉环境（Python 3.11，`outputs/local_cpu/runtime/bin/python -m pytest g1_teleop tests -q`）：**`803 passed, 8 skipped, 1 xfailed`**。
- 机器人环境（Python 3.10，`outputs/g1_robot/runtime/bin/python -m pytest` 覆盖 `test_anisotropic_mhe_routes`、`test_isolation`、`test_contracts`、`test_smpl_ik`、`test_smpl_controller`、`test_bus_shm`、`test_wbc_core_controller`、`test_wbc_core_reference_guard`、`test_robot_runner`、`test_replay_bus`）：**`203 passed, 2 skipped`**（跳过项为依赖 `mink` / `cv2` 的视觉专属测试）。

## 证据位置（忽略目录）

`outputs/g1_teleop/scheme1_scheme2_eval_20261122/`：`exp2_closed_loop_summary.json`、`exp3_synthetic_occlusion_summary.json`、`exp5_v2_summary.json`、`exp6_optionB_smpl_summary.json`、`exp7a_route1_feedback_summary.json`、`exp7b_route2_deep_summary.json`、`exp8_full_controller_matrix.json`（完整 `G1Controller` 24 组闭环矩阵）、`exp9_timing_vision.json` 与 `exp9_timing_policy.json`（视觉 `smpl-only` 与 RTX 5090 TensorRT 实测）。
