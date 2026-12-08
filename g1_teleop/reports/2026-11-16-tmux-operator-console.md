# 操作与停止改走终端 + tmux，Web 改为只读（2026-11-16）

## 原因

- 停止依赖的链路太长：浏览器 → VS Code 端口转发 → SSH → HTTP 服务 → FIFO → `proc_host` → pty → 控制器。任何一环断开，"立即阻尼"按钮都会失效，页面却不会提示。
- 网页经常打不开：`bind_web_server` 在 8765 被占用时会静默换到 8766…，浏览器和 VS Code 的转发仍指向旧端口。
- 操作员一侧断开时机器人不会停（这一点本次未改变，见"未做"一节）。

## 改动

| 文件 | 改动 |
|---|---|
| `scripts/g1ctl.py`（新） | 终端操作入口：`status / probe / stream / ctrl / limp / preview / calib / calib-solve / v2p / bench / attach / log / key / d / stop / web`。命令与护栏沿用 `g1_launcher.dispatch_action`；原 Web 弹窗中的提醒改为终端打印，`limp` 要求输入 yes 确认。`d` 发送后在 1.5 s 内检查日志是否出现 DAMPING，没有就报警。`key yes` 只在控制器正在提示时才发送（原 Web 按钮也有同样的门控）。`--print` 只打印命令。 |
| `scripts/g1_launcher.py` | `proc_host` 换成 tmux：专用 socket `-L g1`，会话 `g1`，一个任务一个窗口，`remain-on-exit` 保留退出码，`pipe-pane` 由 tmux 把输出追加到 `outputs/launcher/<任务>.log`。窗口命令先等 pipe-pane 接好再启动任务，所以不丢开头的输出。`G1T_HARDWARE` 对每个任务显式设成 1 或 0，不会被继承。发键前先退出复制模式，并用 Ctrl+U 清掉半行输入。删除 GTK 界面。 |
| `scripts/g1_web_console.py` | 只读：删除所有按钮和 `/api/action`；POST/PUT/DELETE 一律返回 405。端口固定：被本监控的旧实例占用（`outputs/launcher/web.pid`）时先停掉旧实例，被其他程序占用时报错。 |
| `g1_teleop/runtime/robot_process.py` | `RobotLoopRunner.run` 把 SIGHUP / SIGTERM 当作 Ctrl+C 处理：锁存 DAMPING（`signal_SIGHUP` / `signal_SIGTERM`），并发出最后一帧阻尼。以前这两个信号会直接结束进程、不发阻尼帧。只响应第一个信号，后续信号不会打断阻尼退出路径。 |
| 删除 `scripts/proc_host.py`、`tests/test_proc_host.py` | 已被 tmux 取代；原文件备份在 `outputs/launcher_backup_20261116_pre_tmux/`。 |

## 验证（实测）

- `tests/`：30 passed（含新的 `test_tmux_tasks.py`，使用真实 tmux 3.2a；以及 `test_g1ctl.py`）。`test_tmux_tasks.py` 连续 50 次全部通过。
- `g1_teleop/tests`：668 passed，7 skipped，1 xfailed；`test_robot_runner.py` 在 Py3.10（g1_robot）与 Py3.11（local_cpu）下各 17 passed。
- 端到端（真实 `run_robot --target sim` + 一次性的静态站姿 LowState 发布器，DDS 域 1，lo；不含物理）：
  - `g1ctl key yes`（提示后发送）→ RAMP → STANCE；提示前发送被拒绝。
  - `g1ctl d`：从发出到日志中出现 DAMPING 用时 0.08 s；最后一帧 LowCmd 为 kp = 0、kd = 3；`damping_reason = operator_damping`。
  - STANCE 时关掉控制器的 tmux 窗口：STANCE → DAMPING（`signal_SIGHUP`），最后一帧 kp = 0、kd = 3，进程退出，没有残留。
  - 监控页：POST 返回 405；第二次启动在同一端口停掉旧实例后接管；在 headless Chrome 中桌面和手机宽度下渲染正常。

## 未验证 / 未做

- **遥控器 L2+B 未在实机核对**（`configs/wbc_controller.json` 的 `remote.notes`）。需在 `dry_run` 下按住 L2+B，确认日志出现 `remote_damping_combo`，之后才能把它当作首要停止手段。
- **控制器进程被 SIGKILL 或崩溃时**，LowCmd 直接中断，电机此时的行为未在实机测过；只能靠吊架和电源这层物理措施。
- run_robot 会把提示前就键入的 `yes` 当作上力确认（原有行为）。`g1ctl key yes` 已做门控，但在控制器窗口里手动提前输入仍然有效。建议后续在控制器打印提示前清空已排队的 `yes`。
- 操作员掉线时自动软停（松手即停）这次没有做。
- 桌面快捷方式 `~/.local/share/applications/g1-launcher.desktop` 仍指向 `g1_launcher.py`，现在运行它只会打印迁移提示后退出。
