"""runtime: process assemblies of g1_teleop (重构方案 §1.3).

vision_process.VisionProcess  FrameBundle source -> 2D backend (3A / 3B) -> triangulation / filter / gate ->
                              retargeter (GMR default, keypoint_ik baseline; 重构方案 §4.2) -> RobotReference ->
                              reference bus, with per-stage logs (vision runtime).
sources                       FrameBundle sources: MAMMA videos, raw recordings, the live rig (hardware).
Entry point: python -m g1_teleop.tools.run_vision. Nothing is imported here, so `import g1_teleop.runtime` costs nothing
and works in the robot runtime too.
"""
