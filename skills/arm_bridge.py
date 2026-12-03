"""Safety-checked ROS JointTrajectory planner bridging skills to arm/run_executor.py.

Never accesses CAN or piper_sdk. Strictly respects standard PiPER limits (models/piper_limits.urdf)
and arm/arm_trajectory.py's 25 deg/s maximum joint rate so arm/run_executor.py remains the sole
CAN owner and accepts both static stow poses (HOME_ARM) and dynamic-arm skill trajectories.
"""
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCOMOTION_DIR = ROOT / "locomotion"
if str(LOCOMOTION_DIR) not in sys.path:
    sys.path.insert(0, str(LOCOMOTION_DIR))

from base_core import ARM_NAMES, arm_limits_from_urdf, vector  # noqa: E402

# Hard speed limit enforced by arm/arm_trajectory.py (25 deg/s)
EXECUTOR_MAX_SPEED_RAD_S = math.radians(25.0)
DEFAULT_PIPER_LIMITS_URDF = ROOT / "models/piper_limits.urdf"
ARM_TRAJECTORY_TOPIC = "/follower/arm_controller/joint_trajectory"
ARM_STATUS_TOPIC = "/follower/arm_controller/status"
ARM_FEEDBACK_TOPIC = "/follower/feedback/joint_states"


@dataclass
class ArmBridgeConfig:
    """Rate-limiting and safety parameters for publishing /follower/arm_controller/joint_trajectory."""

    # 88% of 25 deg/s (~22 deg/s) leaves comfortable transport/jitter headroom below executor's 25 deg/s gate.
    max_speed_rad_s: float = 0.88 * EXECUTOR_MAX_SPEED_RAD_S
    min_duration_s: float = 0.04
    duration_margin_s: float = 0.04
    min_publish_interval_s: float = 0.04
    hold_refresh_interval_s: float = 0.5
    target_change_tol_rad: float = 1e-3
    arrival_tol_rad: float = 0.03
    status_timeout_s: float = 0.25
    limit_margin_rad: float = 1e-4
    clamp_to_limits: bool = True

    def validate(self) -> None:
        if not math.isfinite(self.max_speed_rad_s) or not (0.0 < self.max_speed_rad_s < EXECUTOR_MAX_SPEED_RAD_S):
            raise ValueError(
                "max_speed_rad_s must be in (0, %.6f), got %r" % (EXECUTOR_MAX_SPEED_RAD_S, self.max_speed_rad_s)
            )
        if not math.isfinite(self.min_duration_s) or self.min_duration_s <= 0.0:
            raise ValueError("min_duration_s must be finite positive")
        if not math.isfinite(self.duration_margin_s) or self.duration_margin_s < 0.0:
            raise ValueError("duration_margin_s must be finite non-negative")
        if not math.isfinite(self.min_publish_interval_s) or self.min_publish_interval_s < 0.0:
            raise ValueError("min_publish_interval_s must be finite non-negative")
        if not math.isfinite(self.hold_refresh_interval_s) or self.hold_refresh_interval_s < 0.0:
            raise ValueError("hold_refresh_interval_s must be finite non-negative")
        if not math.isfinite(self.target_change_tol_rad) or self.target_change_tol_rad < 0.0:
            raise ValueError("target_change_tol_rad must be finite non-negative")
        if not math.isfinite(self.arrival_tol_rad) or self.arrival_tol_rad <= 0.0:
            raise ValueError("arrival_tol_rad must be finite positive")
        if not math.isfinite(self.status_timeout_s) or self.status_timeout_s <= 0.0:
            raise ValueError("status_timeout_s must be finite positive")
        if not math.isfinite(self.limit_margin_rad) or self.limit_margin_rad < 0.0:
            raise ValueError("limit_margin_rad must be finite non-negative")


@dataclass
class ArmTrajectoryCommand:
    """Single-point position-only JointTrajectory payload accepted by arm/run_executor.py."""

    joint_names: Tuple[str, ...]
    positions_rad: np.ndarray
    duration_s: float
    reason: str = "skill"

    def to_ros_joint_trajectory(self, traj_cls, point_cls):
        """Construct a ROS 2 trajectory_msgs/msg/JointTrajectory (zero stamp = immediate start)."""
        msg = traj_cls()
        msg.joint_names = list(self.joint_names)
        point = point_cls()
        point.positions = np.asarray(self.positions_rad, dtype=float).tolist()
        ns = max(1, int(math.ceil(float(self.duration_s) * 1e9)))
        point.time_from_start.sec = ns // 1000000000
        point.time_from_start.nanosec = ns % 1000000000
        msg.points = [point]
        return msg


class ArmTrajectoryBridge:
    """Tracks arm executor readiness/setpoints and emits smooth, limit-safe JointTrajectory commands."""

    def __init__(
        self,
        cfg: Optional[ArmBridgeConfig] = None,
        limits_urdf: Path = DEFAULT_PIPER_LIMITS_URDF,
    ):
        self.cfg = cfg if cfg is not None else ArmBridgeConfig()
        self.cfg.validate()
        self.limits_rad = arm_limits_from_urdf(limits_urdf)
        self.reset()

    def reset(self) -> None:
        self._executor_ready = False
        self._executor_phase = "unknown"
        self._executor_target_q = None  # type: Optional[np.ndarray]
        self._executor_error = ""
        self._status_at = -float("inf")
        self._last_sent_at = -float("inf")
        self._seg_start_q = None  # type: Optional[np.ndarray]
        self._seg_end_q = None  # type: Optional[np.ndarray]
        self._seg_start_at = -float("inf")
        self._seg_duration_s = 0.0

    def reset_command_state(self) -> None:
        """Clear pending trajectory tracking without erasing latest executor status."""
        self._last_sent_at = -float("inf")
        self._seg_start_q = None
        self._seg_end_q = None
        self._seg_start_at = -float("inf")
        self._seg_duration_s = 0.0

    def update_executor_status(self, status: Dict[str, Any], now: float) -> bool:
        """Parse JSON status dict from /follower/arm_controller/status."""
        if not isinstance(status, dict):
            return False
        ready = status.get("ready")
        phase = status.get("phase")
        if type(ready) is not bool or not isinstance(phase, str):
            return False
        prev_ready = self._executor_ready
        self._executor_ready = ready
        self._executor_phase = phase
        self._executor_error = str(status.get("error") or "")
        target = status.get("target_position")
        if target is not None:
            try:
                self._executor_target_q = vector(target, 6)
            except ValueError:
                self._executor_target_q = None
        else:
            self._executor_target_q = None
        self._status_at = float(now)
        if not ready or (ready and not prev_ready):
            self.reset_command_state()
        return True

    def is_executor_ready(self, now: float) -> bool:
        return (
            self._executor_ready
            and math.isfinite(self._status_at)
            and (float(now) - self._status_at) <= self.cfg.status_timeout_s
        )

    @property
    def executor_phase(self) -> str:
        return self._executor_phase

    @property
    def executor_error(self) -> str:
        return self._executor_error

    @property
    def last_target(self) -> Optional[np.ndarray]:
        return None if self._seg_end_q is None else self._seg_end_q.copy()

    def _predicted_command_q(self, now: float) -> Optional[np.ndarray]:
        if self._seg_start_q is None or self._seg_end_q is None:
            return None
        if self._seg_duration_s <= 0.0:
            return self._seg_end_q.copy()
        u = float(np.clip((float(now) - self._seg_start_at) / self._seg_duration_s, 0.0, 1.0))
        return self._seg_start_q * (1.0 - u) + self._seg_end_q * u

    def sanitize_target(self, desired_q: np.ndarray) -> np.ndarray:
        q = vector(desired_q, 6)
        lo = self.limits_rad[:, 0] + self.cfg.limit_margin_rad
        hi = self.limits_rad[:, 1] - self.cfg.limit_margin_rad
        if self.cfg.clamp_to_limits:
            return np.clip(q, lo, hi)
        if (q < self.limits_rad[:, 0] - 1e-9).any() or (q > self.limits_rad[:, 1] + 1e-9).any():
            raise ValueError("机械臂目标超出标准版 PiPER 关节限位")
        return q

    def is_at_pose(self, actual_arm_q: np.ndarray, target_q: np.ndarray, tol_rad: Optional[float] = None) -> bool:
        tol = self.cfg.arrival_tol_rad if tol_rad is None else float(tol_rad)
        q = vector(actual_arm_q, 6)
        t = vector(target_q, 6)
        return float(np.max(np.abs(q - t))) <= tol

    def plan_command(
        self,
        now: float,
        desired_arm_q: np.ndarray,
        actual_arm_q: np.ndarray,
        max_speed_override: Optional[float] = None,
        reason: str = "skill",
    ) -> Optional[ArmTrajectoryCommand]:
        """Compute next safe JointTrajectory command, or None if not ready / no update needed."""
        now = float(now)
        actual_q = vector(actual_arm_q, 6)
        target_q = self.sanitize_target(desired_arm_q)

        if not self.is_executor_ready(now):
            return None

        eff_speed = self.cfg.max_speed_rad_s
        if max_speed_override is not None:
            if not math.isfinite(max_speed_override) or max_speed_override <= 0.0:
                raise ValueError("max_speed_override must be finite positive")
            eff_speed = min(eff_speed, float(max_speed_override))
        # Hard guard strictly below arm_trajectory.MAX_SPEED_RAD_S
        eff_speed = min(eff_speed, 0.96 * EXECUTOR_MAX_SPEED_RAD_S)

        predicted_q = self._predicted_command_q(now)
        exec_drift = (
            self._executor_target_q is not None
            and float(np.max(np.abs(target_q - self._executor_target_q))) > self.cfg.target_change_tol_rad
        )
        # If executor already returned to 'held' well after our segment started while its held target
        # still differs from target_q (e.g. external hold/rejection), treat segment as no longer in flight.
        executor_cancelled = (
            self._executor_phase == "held"
            and exec_drift
            and (now - self._seg_start_at) >= 0.15
        )
        in_flight = (
            self._seg_end_q is not None
            and not executor_cancelled
            and 0.0 <= (now - self._seg_start_at) < self._seg_duration_s
        )

        # Decide whether we need to publish a new trajectory segment now.
        need_publish = False
        if self._seg_end_q is None:
            need_publish = True
        else:
            target_delta = float(np.max(np.abs(target_q - self._seg_end_q)))
            if target_delta > self.cfg.target_change_tol_rad:
                if (now - self._last_sent_at) >= self.cfg.min_publish_interval_s - 1e-9 or now < self._last_sent_at:
                    need_publish = True
            elif not in_flight:
                refresh_due = (
                    self.cfg.hold_refresh_interval_s > 0.0
                    and ((now - self._last_sent_at) >= self.cfg.hold_refresh_interval_s or now < self._last_sent_at)
                )
                if exec_drift or refresh_due:
                    need_publish = True

        if not need_publish:
            return None

        # Conservatively bound joint displacement across executor target, predicted interpolation, and actual pose
        # so JointTrajectoryPlan(message, executor_current, ...) ALWAYS satisfies delta / dt <= 25 deg/s.
        ref_candidates = [actual_q]
        if self._executor_target_q is not None:
            ref_candidates.append(self._executor_target_q)
        if predicted_q is not None:
            ref_candidates.append(predicted_q)

        worst_delta = max(float(np.max(np.abs(target_q - ref))) for ref in ref_candidates)
        duration_s = max(self.cfg.min_duration_s, worst_delta / eff_speed + self.cfg.duration_margin_s)

        start_ref = predicted_q if predicted_q is not None else (
            self._executor_target_q.copy() if self._executor_target_q is not None else actual_q.copy()
        )
        self._seg_start_q = start_ref
        self._seg_end_q = target_q.copy()
        self._seg_start_at = now
        self._seg_duration_s = duration_s
        self._last_sent_at = now

        return ArmTrajectoryCommand(
            joint_names=tuple(ARM_NAMES),
            positions_rad=target_q.astype(np.float64),
            duration_s=duration_s,
            reason=reason,
        )
