# Roban 2.2 Wi-Fi 遥操作初测与 `teleopctl` 集成（2026-12-02）

范围：乐聚 Roban 2.2（`roban_s17` / `biped_s17`，21 身体自由度，`Roban2` `192.168.50.27`，龙门架保护），工作站 4 相机 50 Hz 视觉 → `KeypointIKRetargeter` → 552 B CRC-32 UDP（`:28766`）→ 板载单文件中继 `scripts/roban_wifi_relay.py` → 本机 SHM CycloneDDS（`/etc/cyclonedds/cyclonedds_shm.xml`，未改动板载配置）。

## 结论

1. **Wi-Fi UDP → 板载 SHM DDS 链路实机打通**：在不修改板载 CycloneDDS 配置、不影响同网段其他 Roban 的前提下，完成了仅上肢 `arm`（90 s，4574/4574 帧零丢包）、`stand-test` 固定站立（4.2 min，12671/12671 帧零丢包）及 `heft_pico` 全身实时跟踪（45.86 s 连续运行，随后按安全机制回退 `amp`）。
2. **两次定位到的实机问题（如实记录负面现象）**：
   - **45.86 s 处自动回退 `amp`**：工作站日志 `outputs/g1_teleop/vision/live_3A_gmr_20261202_205905` 显示相机零丢帧（`3251/3251`，`dt_cap = 20.00–20.01 ms`）、算力充裕（`perception + retarget` p50 `6.54 ms` / p99 `10.95 ms`）。在 `t = 46.88–47.94 s`（54 帧 = `1.08 s`）操作员大幅前倾弯腰（躯干俯仰 `+17.2° ~ +41.4°`），2D 检测器对斜视角双髋的重投影偏差超过三角化 `15 px` 阈值，使双髋内点视角数跌到 `2`，触发 `retarget_keypoint_ik_roban_s17.json` 的 `min_trunk_views = 3`（整场 `243` 帧 `no_valid_reference` 中 `242` 帧为 `trunk_few_views`），连续无效超过 Roban2 `hold_timeout = 0.5 s`，触发 `heft_pico -> amp` 安全回退。
   - **左臂全程冻结（`2981/2981` 帧，活动幅度 `0.0°`）**：操作员面朝 `-Y` 且左手腕长期位于髋前偏左（对 `127/131` 相机重投影误差中位数 `34.5 / 45.0 px`），导致 `left_wrist` 在初始 0.5 s 标定窗内 `0/26` 帧达到 `≥ 3` 视角（整场 `93.6%` 帧不足 3 视角），叠加 `segment_refinement.enabled = false`，被手臂门控永久锁死为 `fore_uncalibrated`。
   - **丢失恢复首帧跳变**：正常连续跟踪单帧步进 p50 `1.32°` / p99 `6.68°`，但 `no_valid_reference -> tracking` 恢复首帧最大跳变 `43.4°`（`zarm_r4`），`KeypointIKRetargeter` 尚无恢复斜坡。
3. **统一启动框架集成**：已通过 `configs/real_robot_roban.json`、`roban_wifi_relay.py --interactive`、`scripts/g1_launcher.py`、`scripts/g1_session.py`、`scripts/teleopctl.py`（兼容旧别名 `g1ctl`）集成到统一命令 `teleopctl roban`（免密 SSH + `e` 开始 / `x` 暂停回 `amp` / `s` 查 `list` / `q` 或 `d` 安全退出），与 `teleopctl g1` 严格隔离。

## 实机中修复的工程缺陷

- **重启中继后帧被旧 `last_seq_` 丢弃**：`roban_wifi_relay.py` 与 `g1_teleop/bus/heft_dds.py` 改为每次启动用时间戳生成唯一 `calibration_epoch` 基址，触发 `LiveHeftReferenceProvider` 重置序列号缓存。
- **`vr_08_controller_cli` 首次管道超时**：`send_controller_cli_command` 等待 `0.5 s` CycloneDDS SEDP 发现后再发送命令（并检查 `Unknown command:` 判错）。
- **ARM 安全约束**：`/rt/arm_trajectory` 显式保持 `v=[]`、`acc=[]`（保留 `MultiModeArmController` 5 Hz LPF 与 2.0 rad/s 限速），且 `--interactive` 模式下 `STANDBY` 期间禁发 `/rt/arm_trajectory`。

## 回归测试与证据位置

- 视觉环境（Py3.11）：`tests/test_g1ctl.py`、`tests/test_g1_session.py`、`tests/test_g1_launcher.py`、`tests/test_tmux_tasks.py`、`g1_teleop/tests/test_roban_heft_bridge.py`、`g1_teleop/tests/test_roban_integration.py` → **`78 passed, 1 skipped`**（`cyclonedds`）。
- 机器人环境（Py3.10）：`g1_teleop/tests/test_roban_heft_bridge.py` → **`8 passed, 2 skipped`**（`mink`）。
- 实采视觉日志：`outputs/g1_teleop/vision/live_3A_gmr_20261202_205905/`（`log.npz`、`summary.json`）。
