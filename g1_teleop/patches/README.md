# 待应用补丁：50 Hz 主线的可选项

2026-11-17 已应用主线补丁 `vision50_1_mainline.patch`（文件已删除）：按帧数定义的参数换算到 50 Hz、30 Hz 说明文字更新、summary 字段 `budget_30hz` 改名为 `frame_budget`，`degraded_streak_frames` 按决定保持 5 帧（50 Hz 下 100 ms）。`vision50_2_backend_3a.patch` 也已清理。

目前仅余一个待决定的可选补丁：

| 补丁 | 内容 | 应用前提 |
|---|---|---|
| `vision50_3_clock_guards.patch` | 时钟漂移上限 2500→500 ppm、`latch_clock.window` 16→64，恢复原值。2500 ppm 的依据（冷锁定瞬态 −1264 到 −1922 ppm）没有留下记录，已保存的 48 次估计都在 ±145 ppm 以内 | 应用后先冷启动采集一次，确认 `skipped_late = 0` |

应用（在仓库根目录）：

```bash
git apply g1_teleop/patches/vision50_3_clock_guards.patch
```

撤销用 `git apply -R`。应用或放弃后可删除本目录。
