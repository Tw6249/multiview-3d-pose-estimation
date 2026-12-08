# Route 2 (SMPL-IK -> SONIC Mode 2) Opt-In Branch Evaluation

**Date:** 2026-11-19  
**Scope:** **SIMULATION ONLY** (MuJoCo `TwistPlant`, 1 ms PGS, `variant="wrist_implicit_damping"`). Nothing in this report is a hardware or real-robot validation.  
**Branch Status:** Strictly **opt-in** (`SonicPolicy(..., encoder_mode="smpl")` + `SmplIkRetargeter`). The default mainline (`GMR + SONIC Mode 0`, real-robot configs, 77-float64 bus layout) is untouched.

---

## 1. Architecture Delivered

1. **SMPL-24 Message Contract** ([g1_teleop/contracts/smpl.py](../contracts/smpl.py)):
   - Pure NumPy (`Python 3.10+` compatible for `g1_robot` isolation).
   - `SmplReference`: canonical 24-joint SMPL positions in per-frame root-local Z-up frame (`joints_local_m (24, 3)`, `pelvis = [0, 0, 0]`, `+X fwd / +Y left / +Z up`), world root orientation `root_quat_wxyz` (matching SONIC's `remove_smpl_base_rot(smpl_root_ytoz_up(q_yup))` convention), and 6 G1 wrist joint positions in SONIC IsaacLab order.
   - Verified SMPL-X 55-joint → SMPL-24 index mapping: `0..21` (`pelvis .. right_wrist`) plus `28` (`left_middle1` → `left_hand`) and `43` (`right_middle1` → `right_hand`) — avoiding SMPL-X indices `22, 23` (`jaw, left_eye`).
2. **Opt-In SONIC Mode 2 (`encoder_mode="smpl"`)** ([g1_teleop/wbc_deploy/policies/sonic.py](../wbc_deploy/policies/sonic.py)):
   - Reuses existing pinned ONNX weights (`sonic_v11` 1751-D and `sonic_lowlat` 1247-D) with `encoder_mode_4 = [2, 0, 0, 0]` and exact upstream offsets:
     - `sonic_v11`: 10-frame `step1` (0.18 s window), heading-normalized anchor (`[911:1631]` joints, `[1631:1691]` 6D anchor, `[1691:1751]` wrists).
     - `sonic_lowlat`: 4-frame `step1` (0.06 s window), body-frame anchor (`[911:1199]` joints, `[1199:1223]` 6D anchor, `[1223:1247]` wrists).
   - Coordinate convention verified in MuJoCo closed-loop physics before touching real vision data: neutral standing balance (`max_tilt = 7.1°–7.9°`), left-arm forward raise (`L_sh_pitch = -0.94 rad` vs `R_sh_pitch = +0.35 rad`), `+45°` CCW yaw turn (`yaw = +37.5°`), and forward walking (`pelvis_x = +0.571 m, y = +0.033 m`).
3. **Causal Real-Time SMPL-24 Kinematic IK Fitter** ([g1_teleop/retargeting/smpl_ik.py](../retargeting/smpl_ik.py), [g1_teleop/configs/retarget_smpl_ik.json](../configs/retarget_smpl_ik.json)):
   - Pure NumPy + SciPy (`Smpl24BodyModel` loads external `~/datasets/smplx/SMPLX_NEUTRAL.npz`, override via `G1_SMPLX_MODEL_PATH`; never copied into git).
   - Shared `OperatorCalibration` standing gate → causal regularized SMPL shape $\beta \in \mathbb{R}^{10}$ fit (`beta_reg = 3e-4`, fitting thigh/shank/trunk/upper_arm/forearm while excluding COCO outer hip width to avoid internal acetabulum bias).
   - Per-frame warm-started 60-DoF SO(3) Gauss-Newton / LM IK with vectorized analytical Jacobians (finite-difference max error `< 4e-7`), bone-vector residuals (immune to COCO surface hip/shoulder/toe offsets), `pelvis_trunk_share = 0.5` (matching `body_frames.json` so `spine1/2/3` absorb half of forward torso bend), strict knee/elbow zero-hyperextension bounds, strict `>= 3`-view limb holds + `0.3 s` release blend.
   - CPU latency (`OPENBLAS_NUM_THREADS=1`): **`4.50 ms` p50** (`~7.4 ms` p95), well inside the 20 ms 50 Hz budget.
4. **Closed-Loop A/B Benchmark Tool** ([g1_teleop/tools/smpl_sonic_benchmark.py](../tools/smpl_sonic_benchmark.py)):
   - Evaluates the exact same 10 recorded `Skeleton3D` episodes (`walk_w0..walk_w4`, `walk_edge`, `walk_cont_140s`, `mamma`, `seq2_up`, `seq2_sp`) under identical `TwistPlant(variant="wrist_implicit_damping")` physics, PD gains, `TargetSlewLimiter`, causal `rate_match` (`delay_s = 0.04 s`, `q_ema_tau_s = 0.045 s`), and minimum-jerk loss fallback.

---

## 2. Closed-Loop Simulation Results (10 Recorded Episodes)

Full JSON artifact: `outputs/g1_teleop/smpl_sonic_benchmark/summary.json`.

### 2.1 Fair Common-8 Summary (Episodes Survived by All Variants) + 10-Episode Survival

Common-8 episodes: `walk_w0`, `walk_w1`, `walk_w2`, `walk_w4`, `walk_edge`, `mamma`, `seq2_up`, `seq2_sp`.

| Variant | Survival (10 eps) | Common-8 `pathR` | Common-8 `tilt95` | Common-8 `shake95` | Common-8 `lag` | Common-8 `liftoffs / short / extra / miss` | `walk_w3` | `walk_cont_140s` fall |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **`gmr_sonic_v11`** (Mode 0, prev 0.25 s) | 8/10 | **0.753** | 9.86° | 0.535° | 262.5 ms | `188 / 78 / 63 / 80` | Fall 8.42 s | **106.62 s** |
| **`gmr_sonic_lowlat`** (Mode 0, prev 0.18 s) | 8/10 | 0.729 | 10.50° | 0.528° | 195.0 ms | `189 / 85 / 66 / 82` | Fall 8.72 s | **106.70 s** |
| **`smpl_sonic_v11`** (Mode 2, prev 0.18 s) | **9/10** | 0.631 | 10.04° | **0.408°** | 220.0 ms | **`132 / 59 / 49 / 85`** | **SURVIVED** | 24.60 s |
| **`smpl_sonic_lowlat`** (Mode 2, prev 0.06 s) | 8/10 | 0.605 | **9.38°** | 0.554° | **115.0 ms** | `160 / 88 / 72 / 80` | Fall 7.80 s | 24.52 s |
| **`smpl_sonic_lowlat_p0`** (Mode 2, prev 0.0 s) | 8/10 | 0.575 | 9.62° | 0.536° | **97.5 ms** | `155 / 88 / 67 / 80` | Fall 7.80 s | 24.58 s |
| **`smpl_sonic_lowlat_neutral`** (Mode 2, $\beta=0$) | 8/10 | 0.608 | 9.57° | 0.553° | 115.0 ms | `170 / 95 / 76 / 78` | Fall 7.80 s | 24.62 s |

### 2.2 Per-Episode Breakdown (`gmr_sonic_v11` vs `smpl_sonic_v11` vs `smpl_sonic_lowlat`)

| Episode | `gmr_sonic_v11` (surv / pathR / tilt95 / shk95 / shrt / xtra) | `smpl_sonic_v11` (surv / pathR / tilt95 / shk95 / shrt / xtra) | `smpl_sonic_lowlat` (surv / pathR / tilt95 / shk95 / shrt / xtra) |
|---|---|---|---|
| `walk_w0` | YES / 0.46 / 7.9° / 0.52° / 6 / 7 | YES / 0.36 / 9.0° / 0.37° / 9 / 9 | YES / 0.34 / 6.7° / 0.67° / 6 / 9 |
| `walk_w1` | YES / 0.85 / 6.4° / 0.38° / 5 / 3 | YES / 0.71 / 9.0° / 0.29° / 4 / 3 | YES / 0.69 / 7.3° / 0.36° / 4 / 4 |
| `walk_w2` | YES / 0.79 / 5.3° / 0.30° / 5 / 5 | YES / 0.58 / 8.3° / 0.30° / 8 / 4 | YES / 0.56 / 5.4° / 0.31° / 8 / 6 |
| `walk_w3` | NO (8.42 s) / 0.68 / 40.5° / 0.43° / 4 / 4 | **YES** / 0.53 / 43.6° / **0.29°** / 4 / 2 | NO (7.80 s) / 0.56 / 51.2° / 0.49° / 2 / 2 |
| `walk_w4` | YES / 0.93 / 5.7° / 0.43° / 3 / 2 | YES / 0.91 / 8.5° / **0.16°** / **0 / 0** | YES / 0.91 / 6.2° / 0.18° / **0 / 0** |
| `walk_edge` | YES / 0.64 / 7.3° / 0.85° / 3 / 2 | YES / **0.79** / 10.0° / **0.40°** / **1 / 3** | YES / 0.69 / 6.9° / 0.76° / 4 / 6 |
| `walk_cont_140s` | NO (**106.6 s**) / 0.78 / 16.3° / 0.64° | NO (**24.6 s**) / 0.48 / 33.7° / 0.47° | NO (**24.5 s**) / 0.44 / 34.2° / 0.61° |
| `mamma` | YES / 0.92 / 18.6° / 0.56° / 4 / 3 | YES / 0.81 / **13.7°** / 0.51° / 5 / 4 | YES / 0.73 / 17.3° / 0.81° / 8 / 6 |
| `seq2_up` | YES / 0.70 / 11.4° / 0.49° / 20 / 16 | YES / 0.43 / **8.1°** / **0.41°** / **8 / 7** | YES / 0.44 / **6.7°** / 0.45° / 19 / 11 |
| `seq2_sp` | YES / 0.74 / 16.3° / 0.74° / 32 / 25 | YES / 0.46 / **13.7°** / 0.81° / **24 / 19** | YES / 0.49 / 18.5° / 0.88° / 39 / 30 |

---

## 3. Honest Assessment: Gains vs. Negative Results

### Verified Gains of Route 2
1. **Higher survival on `sonic_v11` (`9/10` vs `8/10`)**: `smpl_sonic_v11` is the only tested configuration that survives `walk_w3` (`tilt95 = 43.6°`, `shake95 = 0.29°`).
2. **Markedly cleaner, calmer motion on `smpl_sonic_v11`**:
   - Common-8 `> 5 Hz` shaking dropped **24%** (`0.535° -> 0.408°`; on `walk_w4` `0.43° -> 0.16°`, on `walk_edge` `0.85° -> 0.40°`).
   - Common-8 short shuffle steps dropped **24%** (`78 -> 59`) and extra uncommanded liftoffs dropped **22%** (`63 -> 49`); `walk_w4` achieved `0 short / 0 extra`.
3. **Dramatically lower end-to-end latency on `smpl_sonic_lowlat`**:
   - Common-8 knee-tracking lag dropped from **`262.5 ms` (`gmr_sonic_v11`) -> `115.0 ms` (`smpl_sonic_lowlat`)** (and **`97.5 ms`** at `preview_s = 0.0 s`) while lowering common-8 `tilt95` (`9.86° -> 9.38°`).
4. **Pure NumPy/SciPy real-time retargeting (`4.5 ms` p50)** with zero Mink/DAQP/MuJoCo dependency and full Python 3.10 runtime compatibility.

### Honest Limitations & Negative Results (Why Route 2 Remains Opt-In, Not Replacing Mainline)
1. **Shorter horizontal walking distance (`pathR = 0.631` vs `0.753` on GMR Mode 0)**:
   - On `walk_w2` (`0.58` vs `0.79`), `seq2_up` (`0.43` vs `0.70`), and `seq2_sp` (`0.46` vs `0.74`), physical horizontal displacement is ~16–38% shorter than `GMR + SONIC Mode 0`.
   - Root cause: GMR applies `leg_reach_scale = 0.982`, deliberately biasing straight human legs into ~0.38 rad G1 knee bend (away from the straight-leg kinematic singularity), whereas SMPL Mode 2 passes unamplified human proportions into SONIC's learned SMPL-to-G1 retargeting, which produces more conservative stride lengths on short indoor steps.
2. **Earlier fall on `walk_cont_140s` (`24.6 s` vs `106.6 s` under GMR Mode 0)**:
   - At stream time `dt = 20–22.5 s`, the operator performs an ~80° deep forward stoop. With `pelvis_trunk_share = 0.5`, SMPL pelvis tilt matches GMR within `1°` (`38–40°`), yet SONIC Mode 2 tips slightly past the `45°` primary fall threshold at `24.6 s`, whereas GMR Mode 0 barely stays below `45°` until `106.6 s`. (Before adding `pelvis_trunk_share = 0.5`, SMPL pelvis tilt hit `68.7°` and fell at `22.7 s` — fixing that resolved `walk_w3` but left `walk_cont_140s` right at the 45° margin.)
3. **`smpl_sonic_lowlat` trades gait calm for latency**:
   - The 4-frame (60 ms) horizon cuts lag in half (`220 -> 115 ms`), but increases `shake95` (`0.408° -> 0.554°`) and short shuffles (`59 -> 88`) compared to `smpl_sonic_v11`'s 10-frame (180 ms) horizon.
4. **No hardware or `G1Controller` state-machine integration yet**:
   - Route 2 currently runs through the simulation path schedule (`SmplPathSchedule`); live deployment on G1 would require extending the inter-process bus / `G1Controller` alignment & clutch gates for `SmplReference` (or running SMPL Mode 2 alongside a safe stance/clutch bridge).

---

## 4. Verification Summary

- `OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m pytest g1_teleop/tests/test_smpl_ik.py g1_teleop/tests/test_sonic_policy.py g1_teleop/tests/test_isolation.py -q`: **all passed** (including Jacobian finite-difference `< 4e-7`, strict `>= 3`-view hold, causal prefix invariance, mirror symmetry, Mode 2 1751-D & 1247-D encoder layouts, failure atomicity, and portable config path checks).
- Full repo regression (`outputs/local_cpu/runtime/bin/python -m pytest g1_teleop tests -q`): **`767 passed, 8 skipped, 1 xfailed`** (after fixing portable `~` path in `retarget_smpl_ik.json`, up from `758 passed` baseline).
- Robot Py3.10 runtime (`outputs/g1_robot/runtime/bin/python -m pytest g1_teleop/tests/test_smpl_ik.py g1_teleop/tests/test_sonic_policy.py -q`): **`23 passed, 2 skipped`** (confirming zero Py3.10 or dependency-isolation breakage).
