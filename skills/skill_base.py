"""Shared skill protocol, state containers, and kinematics helpers (zero PyTorch, zero CAN)."""
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCOMOTION_DIR = ROOT / "locomotion"
if str(LOCOMOTION_DIR) not in sys.path:
    sys.path.insert(0, str(LOCOMOTION_DIR))

from base_core import (  # noqa: E402
    ARM_NAMES,
    LEG_NAMES,
    POLICY_LEG_NAMES,
    legs_dls2_to_policy,
    legs_policy_to_dls2,
    vector,
)

# Unified home stance shared identically by nav_skill and climb_skill
HOME_LEGS_POLICY = np.array([0.0] * 4 + [0.9] * 4 + [-1.8] * 4, dtype=np.float32)
HOME_LEGS_DLS2 = legs_policy_to_dls2(HOME_LEGS_POLICY).astype(np.float32)
HOME_ARM = np.array([0.0, 1.0, -1.2, 0.0, 0.2, 0.0], dtype=np.float32)

DEFAULT_LEG_KP = 20.0
DEFAULT_LEG_KD = 1.5
CONTROL_DT = 0.02

# Unitree Go2 LowState.foot_force order is (FR, FL, RR, RL); climb_skill expects (FL, FR, RL, RR).
UNITREE_TO_POLICY_FEET = (1, 0, 3, 2)


def wrap_to_pi(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def euler_from_rotation(rot: np.ndarray) -> Tuple[float, float, float]:
    """Extract intrinsic ZYX (roll, pitch, yaw) in radians from a 3x3 body-to-world rotation matrix."""
    r = np.asarray(rot, dtype=np.float64)
    if r.shape != (3, 3) or not np.isfinite(r).all():
        raise ValueError("Expected finite (3, 3) rotation matrix")
    roll = wrap_to_pi(math.atan2(float(r[2, 1]), float(r[2, 2])))
    pitch = wrap_to_pi(math.asin(float(np.clip(-r[2, 0], -1.0, 1.0))))
    yaw = wrap_to_pi(math.atan2(float(r[1, 0]), float(r[0, 0])))
    return roll, pitch, yaw


def gravity_from_rotation(rot: np.ndarray) -> np.ndarray:
    """Project world unit gravity [0, 0, -1] into the robot base frame."""
    r = np.asarray(rot, dtype=np.float64)
    if r.shape != (3, 3) or not np.isfinite(r).all():
        raise ValueError("Expected finite (3, 3) rotation matrix")
    return (r.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)


def extract_foot_contacts(
    lowstate_foot_force: Optional[Sequence[float]] = None,
    base_stance_status: Optional[Sequence[bool]] = None,
    threshold: float = 20.0,
    source: str = "auto",
) -> np.ndarray:
    """Return 4-foot contact booleans in policy order (FL, FR, RL, RR).

    - LowState.foot_force is hardware-ordered (FR, FL, RR, RL) and reordered via UNITREE_TO_POLICY_FEET.
    - BaseState.stance_status from MUSE is already ordered (FL, FR, RL, RR).
    """
    if source not in ("auto", "lowstate", "stance_status"):
        raise ValueError("Unsupported foot contact source: %r" % (source,))

    def _from_lowstate() -> np.ndarray:
        forces = vector(lowstate_foot_force, 4)
        reordered = forces[list(UNITREE_TO_POLICY_FEET)]
        return (reordered > float(threshold)).astype(bool)

    def _from_stance() -> np.ndarray:
        arr = np.asarray(list(base_stance_status), dtype=bool)
        if arr.shape != (4,):
            raise ValueError("stance_status must have 4 entries, got %s" % (arr.shape,))
        return arr

    if source == "lowstate":
        if lowstate_foot_force is None:
            raise ValueError("Missing LowState.foot_force")
        return _from_lowstate()
    if source == "stance_status":
        if base_stance_status is None or len(base_stance_status) != 4:
            raise ValueError("Missing 4-element BaseState.stance_status")
        return _from_stance()

    # auto: prefer direct hardware foot_force when provided; fall back to MUSE stance_status
    if lowstate_foot_force is not None:
        return _from_lowstate()
    if base_stance_status is not None and len(base_stance_status) == 4:
        return _from_stance()
    return np.zeros(4, dtype=bool)


@dataclass
class RobotObservation:
    """Unified 50 Hz robot observation shared across nav_skill, climb_skill, and future skills."""

    timestamp: float
    base_pos_w: np.ndarray          # (3,) world position [m]
    base_rotation: np.ndarray       # (3, 3) body-to-world rotation matrix
    base_lin_vel_b: np.ndarray      # (3,) base linear velocity in base frame [m/s]
    base_ang_vel_b: np.ndarray      # (3,) base angular velocity in base frame [rad/s]
    leg_pos_dls2: np.ndarray        # (12,) leg joint positions in DLS2 per-leg order [rad]
    leg_vel_dls2: np.ndarray        # (12,) leg joint velocities in DLS2 per-leg order [rad/s]
    arm_pos: np.ndarray             # (6,) PiPER joint positions in ARM_NAMES order [rad]
    arm_vel: np.ndarray             # (6,) PiPER joint velocities in ARM_NAMES order [rad/s]
    foot_contact: np.ndarray        # (4,) bool contact in (FL, FR, RL, RR) order
    depth_58x87: Optional[np.ndarray] = None  # optional normalized (58, 87) float32 in [-0.5, 0.5]
    depth_stamp: float = -float("inf")
    dt: float = CONTROL_DT


@dataclass
class SkillOutput:
    """Unified skill output commanding BOTH 12-DoF legs and 6-DoF PiPER arm."""

    leg_target_dls2: np.ndarray     # (12,) leg joint targets in DLS2 per-leg order [rad]
    arm_target_rad: np.ndarray      # (6,) PiPER joint targets in ARM_NAMES order [rad]
    leg_kp: float = DEFAULT_LEG_KP
    leg_kd: float = DEFAULT_LEG_KD
    arm_max_speed_rad_s: Optional[float] = None
    info: Dict[str, Any] = field(default_factory=dict)


class BaseSkill:
    """Abstract base class for all skills managed by UnifiedSkillManager."""

    name = "base"
    requires_depth = False
    static_arm_pose = None  # type: Optional[np.ndarray]

    def reset(self) -> None:
        raise NotImplementedError

    def step(self, obs: RobotObservation) -> SkillOutput:
        raise NotImplementedError


__all__ = [
    "ARM_NAMES",
    "BaseSkill",
    "CONTROL_DT",
    "DEFAULT_LEG_KD",
    "DEFAULT_LEG_KP",
    "HOME_ARM",
    "HOME_LEGS_DLS2",
    "HOME_LEGS_POLICY",
    "LEG_NAMES",
    "POLICY_LEG_NAMES",
    "RobotObservation",
    "SkillOutput",
    "UNITREE_TO_POLICY_FEET",
    "euler_from_rotation",
    "extract_foot_contacts",
    "gravity_from_rotation",
    "legs_dls2_to_policy",
    "legs_policy_to_dls2",
    "vector",
    "wrap_to_pi",
]
