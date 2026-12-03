"""Real-robot NavSkill adapter wrapping StandardBasePolicy (pure ONNX, zero PyTorch).

Supports both 5D velocity commands and two-stage world/robot position goals while keeping
PiPER locked to HOME_ARM = (0.0, 1.0, -1.2, 0.0, 0.2, 0.0) for seamless transition to climb_skill.
"""
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCOMOTION_DIR = ROOT / "locomotion"
if str(LOCOMOTION_DIR) not in sys.path:
    sys.path.insert(0, str(LOCOMOTION_DIR))

from policy_adapter import DEFAULT_POLICY_DIR, StandardBasePolicy  # noqa: E402
from skills.skill_base import (  # noqa: E402
    DEFAULT_LEG_KD,
    DEFAULT_LEG_KP,
    HOME_ARM,
    BaseSkill,
    RobotObservation,
    SkillOutput,
    euler_from_rotation,
    gravity_from_rotation,
    wrap_to_pi,
)


@dataclass
class NavGoalConfig:
    """Tuning parameters for the two-stage position controller (aligned with nav_skill)."""

    near_radius: float = 0.35
    turn_in_place_angle: float = 0.45
    pos_tol: float = 0.08
    yaw_tol: float = 0.08
    hysteresis_factor: float = 1.8
    kp_vx_far: float = 0.9
    kp_vy_far: float = 0.5
    kp_wz_far: float = 1.3
    kp_vx_near: float = 1.1
    kp_vy_near: float = 1.0
    kp_wz_near: float = 1.3
    max_vx_far: float = 0.45
    max_vy_far: float = 0.15
    max_vx_near: float = 0.25
    max_vy_near: float = 0.20
    max_wz: float = 0.48


class PositionGoalController:
    """Converts a target pose (x, y, yaw=None) into smooth body-frame velocity commands (vx, vy, wz)."""

    def __init__(self, cfg: Optional[NavGoalConfig] = None):
        self.cfg = cfg if cfg is not None else NavGoalConfig()
        self.reset()

    def reset(self) -> None:
        self.goal_xy = None  # type: Optional[np.ndarray]
        self.goal_yaw = None  # type: Optional[float]
        self.reached = False

    def set_goal(
        self,
        x: float,
        y: float,
        yaw: Optional[float] = None,
        frame: str = "world",
        cur_pos: Optional[np.ndarray] = None,
        cur_yaw: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[float]]:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Goal (x, y) must be finite")
        if yaw is not None and not math.isfinite(yaw):
            raise ValueError("Goal yaw must be finite")
        if frame == "world":
            self.goal_xy = np.array([float(x), float(y)], dtype=np.float64)
            self.goal_yaw = None if yaw is None else wrap_to_pi(float(yaw))
        elif frame == "robot":
            if cur_pos is None or cur_yaw is None:
                raise ValueError("frame='robot' requires cur_pos and cur_yaw")
            c, s = math.cos(float(cur_yaw)), math.sin(float(cur_yaw))
            gx = float(cur_pos[0]) + c * float(x) - s * float(y)
            gy = float(cur_pos[1]) + s * float(x) + c * float(y)
            self.goal_xy = np.array([gx, gy], dtype=np.float64)
            self.goal_yaw = None if yaw is None else wrap_to_pi(float(cur_yaw) + float(yaw))
        else:
            raise ValueError("Unsupported frame %r; expected 'world' or 'robot'" % (frame,))
        self.reached = False
        return self.goal_xy.copy(), self.goal_yaw

    def compute(self, cur_pos_w: np.ndarray, cur_yaw: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        if self.goal_xy is None:
            return np.zeros(3, dtype=np.float32), {"reached": True, "pos_err": 0.0, "yaw_err": 0.0, "stage": "idle"}

        dx_w = float(self.goal_xy[0] - cur_pos_w[0])
        dy_w = float(self.goal_xy[1] - cur_pos_w[1])
        dist = math.hypot(dx_w, dy_w)

        c, s = math.cos(float(cur_yaw)), math.sin(float(cur_yaw))
        dx_b = c * dx_w + s * dy_w
        dy_b = -s * dx_w + c * dy_w
        yaw_err = 0.0 if self.goal_yaw is None else wrap_to_pi(self.goal_yaw - float(cur_yaw))

        if self.reached:
            if dist > self.cfg.pos_tol * self.cfg.hysteresis_factor or (
                self.goal_yaw is not None and abs(yaw_err) > self.cfg.yaw_tol * self.cfg.hysteresis_factor
            ):
                self.reached = False
            else:
                return np.zeros(3, dtype=np.float32), {
                    "reached": True,
                    "pos_err": dist,
                    "yaw_err": yaw_err,
                    "stage": "reached",
                }

        if dist <= self.cfg.pos_tol and (self.goal_yaw is None or abs(yaw_err) <= self.cfg.yaw_tol):
            self.reached = True
            return np.zeros(3, dtype=np.float32), {
                "reached": True,
                "pos_err": dist,
                "yaw_err": yaw_err,
                "stage": "reached",
            }

        if dist > self.cfg.near_radius:
            heading_to_goal = math.atan2(dy_w, dx_w)
            alpha = wrap_to_pi(heading_to_goal - float(cur_yaw))
            if abs(alpha) > self.cfg.turn_in_place_angle:
                vx = 0.0
                vy = 0.0
                wz = float(np.clip(self.cfg.kp_wz_far * alpha, -self.cfg.max_wz, self.cfg.max_wz))
                stage = "turn_to_goal"
            else:
                vx = float(np.clip(self.cfg.kp_vx_far * dist * max(0.0, math.cos(alpha)), 0.0, self.cfg.max_vx_far))
                vy = float(np.clip(self.cfg.kp_vy_far * dy_b, -self.cfg.max_vy_far, self.cfg.max_vy_far))
                wz = float(np.clip(self.cfg.kp_wz_far * alpha, -self.cfg.max_wz, self.cfg.max_wz))
                stage = "approach"
        else:
            vx = float(np.clip(self.cfg.kp_vx_near * dx_b, -self.cfg.max_vx_near, self.cfg.max_vx_near))
            vy = float(np.clip(self.cfg.kp_vy_near * dy_b, -self.cfg.max_vy_near, self.cfg.max_vy_near))
            wz = (
                0.0
                if self.goal_yaw is None
                else float(np.clip(self.cfg.kp_wz_near * yaw_err, -self.cfg.max_wz, self.cfg.max_wz))
            )
            stage = "fine_align"

        return np.array([vx, vy, wz], dtype=np.float32), {
            "reached": False,
            "pos_err": dist,
            "yaw_err": yaw_err,
            "stage": stage,
        }


class NavSkillAdapter(BaseSkill):
    """Unified-controller navigation skill backed by StandardBasePolicy (ONNX)."""

    name = "nav"
    requires_depth = False
    static_arm_pose = HOME_ARM.copy()

    def __init__(
        self,
        policy_dir: Path = DEFAULT_POLICY_DIR,
        goal_cfg: Optional[NavGoalConfig] = None,
        leg_kp: float = DEFAULT_LEG_KP,
        leg_kd: float = DEFAULT_LEG_KD,
        runner: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        prewarm: bool = True,
    ):
        self.policy = StandardBasePolicy(policy_dir=policy_dir, runner=runner, prewarm=prewarm)
        self.pos_controller = PositionGoalController(cfg=goal_cfg)
        self.leg_kp = float(leg_kp)
        self.leg_kd = float(leg_kd)
        self.reset()

    def reset(self) -> None:
        self.policy.reset()
        self.pos_controller.reset()
        self.mode = "velocity"
        self._vel_cmd = np.zeros(5, dtype=np.float32)
        self._pending_robot_goal = None  # type: Optional[Tuple[float, float, Optional[float]]]
        self._last_pose = None  # type: Optional[Tuple[np.ndarray, float]]

    def set_velocity(
        self,
        vx: float,
        vy: float = 0.0,
        wz: float = 0.0,
        pitch: float = 0.0,
        dh: float = 0.0,
    ) -> None:
        self.mode = "velocity"
        self._pending_robot_goal = None
        self.pos_controller.reset()
        raw = np.array([vx, vy, wz, pitch, dh], dtype=np.float64)
        self._vel_cmd = np.clip(raw, self.policy.command_low, self.policy.command_high).astype(np.float32)

    def set_command_5d(self, cmd_5d: np.ndarray) -> None:
        arr = np.asarray(cmd_5d, dtype=np.float64)
        if arr.shape != (5,) or not np.isfinite(arr).all():
            raise ValueError("cmd_5d must be a finite 5-vector")
        self.set_velocity(arr[0], arr[1], arr[2], arr[3], arr[4])

    def set_goal(
        self,
        x: float,
        y: float,
        yaw: Optional[float] = None,
        frame: str = "world",
        cur_pos: Optional[np.ndarray] = None,
        cur_yaw: Optional[float] = None,
    ) -> None:
        self.mode = "position"
        if frame == "robot":
            if cur_pos is None or cur_yaw is None:
                if self._last_pose is not None:
                    cur_pos, cur_yaw = self._last_pose
                else:
                    self._pending_robot_goal = (float(x), float(y), yaw)
                    self.pos_controller.reset()
                    return
            self._pending_robot_goal = None
            self.pos_controller.set_goal(x, y, yaw=yaw, frame="robot", cur_pos=cur_pos, cur_yaw=cur_yaw)
        elif frame == "world":
            self._pending_robot_goal = None
            self.pos_controller.set_goal(x, y, yaw=yaw, frame="world")
        else:
            raise ValueError("Unsupported frame %r; expected 'world' or 'robot'" % (frame,))

    def step(self, obs: RobotObservation, stop_velocity: bool = False) -> SkillOutput:
        _, _, yaw = euler_from_rotation(obs.base_rotation)
        pos_w = np.asarray(obs.base_pos_w, dtype=np.float64)
        self._last_pose = (pos_w.copy(), yaw)

        if stop_velocity:
            cmd_5d = np.zeros(5, dtype=np.float32)
            ctrl_info = {"reached": False, "pos_err": 0.0, "yaw_err": 0.0, "stage": "paused"}
        elif self.mode == "position":
            if self._pending_robot_goal is not None:
                rx, ry, ryaw = self._pending_robot_goal
                self.pos_controller.set_goal(rx, ry, yaw=ryaw, frame="robot", cur_pos=pos_w, cur_yaw=yaw)
                self._pending_robot_goal = None
            vel_3d, ctrl_info = self.pos_controller.compute(pos_w, yaw)
            cmd_5d = np.array([vel_3d[0], vel_3d[1], vel_3d[2], 0.0, 0.0], dtype=np.float32)
        else:
            cmd_5d = self._vel_cmd
            ctrl_info = {"reached": False, "pos_err": 0.0, "yaw_err": 0.0, "stage": "velocity"}

        gravity_b = gravity_from_rotation(obs.base_rotation)
        leg_target = self.policy.step(
            linear_b=obs.base_lin_vel_b,
            angular_b=obs.base_ang_vel_b,
            gravity_b=gravity_b,
            target_cmd_5d=cmd_5d,
            legs_dls2=obs.leg_pos_dls2,
            leg_vel_dls2=obs.leg_vel_dls2,
            arm_pos=obs.arm_pos,
            dt=obs.dt,
            stop_velocity=stop_velocity,
        )
        info = {
            "skill": self.name,
            "mode": self.mode,
            "ramped_cmd": self.policy.ramped_cmd.tolist(),
            "target_cmd": cmd_5d.tolist(),
        }
        info.update(ctrl_info)
        return SkillOutput(
            leg_target_dls2=np.asarray(leg_target, dtype=np.float32),
            arm_target_rad=HOME_ARM.copy(),
            leg_kp=self.leg_kp,
            leg_kd=self.leg_kd,
            info=info,
        )
