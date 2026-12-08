"""Whole-body policy adapters behind one interface (wbc_deploy.interfaces.WholeBodyPolicy)."""
from __future__ import annotations

from ...config import load_config
from .heft import HeftPolicy
from .heft import default_reference as heft_default_reference
from .sonic import SonicPolicy
from .sonic import default_reference as sonic_default_reference
from .twist import TwistPolicy
from .twist import default_reference as twist_default_reference
from .twist2 import Twist2Policy
from .twist2 import default_reference as twist2_default_reference
from .yahmp import YahmpPolicy
from .yahmp import default_reference as yahmp_default_reference

POLICY_NAMES = ("twist2", "twist", "yahmp", "sonic", "sonic_lowlat", "heft_roban_s17")


def load_policy(
    policy_name: str = "twist2",
    *,
    sim: bool = False,
    model_asset: str | None = None,
    gains_variant: str | None = None,
    preview_s: float | None = None,
):
    """Instantiate a WholeBodyPolicy, its config dict, and its default_reference helper."""
    if policy_name == "twist2":
        cfg = load_config("wbc_twist2")
        gv = gains_variant or ("sim_mujoco" if sim else "real_robot_yaml")
        pol = Twist2Policy(cfg=cfg, model_asset=model_asset, gains_variant=gv)
        dref = twist2_default_reference
    elif policy_name == "yahmp":
        cfg = load_config("wbc_yahmp")
        gv = gains_variant or ("mjlab_default" if sim else "real_robot")
        pol = YahmpPolicy(cfg=cfg, model_asset=model_asset, gains_variant=gv)
        dref = yahmp_default_reference
    elif policy_name in ("sonic", "sonic_lowlat"):
        cfg_name = "wbc_sonic" if policy_name == "sonic" else "wbc_sonic_lowlat"
        cfg = load_config(cfg_name)
        gv = gains_variant or "sonic_default"
        pol = SonicPolicy(cfg=cfg, gains_variant=gv, preview_s=preview_s)
        dref = sonic_default_reference
    elif policy_name == "twist":
        cfg = load_config("wbc_twist")
        pol = TwistPolicy(cfg=cfg)
        dref = twist_default_reference
    elif policy_name == "heft_roban_s17":
        cfg = load_config("wbc_heft_roban_s17")
        gv = gains_variant or "heft_default"
        pol = HeftPolicy(cfg=cfg, model_asset=model_asset, gains_variant=gv, preview_s=preview_s)
        dref = heft_default_reference
    else:
        raise ValueError(f"unknown policy {policy_name!r}; expected one of {POLICY_NAMES}")
    if sim:
        from ..policy_binding import policy_sim_plant_variant
        policy_sim_plant_variant(pol, check_wrist_kd=True)
    return pol, cfg, dref


__all__ = ["HeftPolicy", "POLICY_NAMES", "SonicPolicy", "Twist2Policy", "TwistPolicy", "YahmpPolicy", "load_policy"]
