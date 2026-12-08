"""g1_teleop: contract-driven rebuild of the four-camera markerless capture -> Unitree G1 whole-body teleoperation chain.

Design source: 重构方案.md (repository root). Layout, environments, rules and status: g1_teleop/README.md.
This package never imports the frozen g1_imitation package; verified pieces of it are ported with provenance
(g1_teleop/PROVENANCE.md) so the old pipeline stays available as an unchanged A/B baseline.
"""

__version__ = "0.1.0"
