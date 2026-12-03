"""Single-skill leg+arm runner coordinating one active BaseSkill (nav, climb, or dynamic-arm skill).

Pure-Python/NumPy orchestration layer (zero rclpy, zero PyTorch, zero CAN):
- Runs ONE chosen skill per session (no mid-motion skill switching).
- Produces synchronized 12-DoF Go2 leg targets and rate-limited 6-DoF PiPER arm commands.
- No B-key pause: nav stops smoothly when sticks are released; climb runs strictly at fixed
  --climb-speed ignoring sticks and raises RuntimeError (triggering FAULT) on depth timeout.
- Enforces arm executor readiness and static stow-pose arrival before entering POLICY.
"""
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCOMOTION_DIR = ROOT / "locomotion"
if str(LOCOMOTION_DIR) not in sys.path:
    sys.path.insert(0, str(LOCOMOTION_DIR))

from base_core import neutral, validate_command_5d, vector  # noqa: E402
from skills.arm_bridge import ArmBridgeConfig, ArmTrajectoryBridge, ArmTrajectoryCommand  # noqa: E402
from skills.climb_skill import ClimbSkillAdapter  # noqa: E402
from skills.nav_skill import NavSkillAdapter  # noqa: E402
from skills.skill_base import BaseSkill, RobotObservation, euler_from_rotation  # noqa: E402


@dataclass
class SkillRunnerConfig:
    """Safety and runtime parameters for SingleSkillRunner."""

    max_depth_age_s: float = 0.5
    require_arm_home_on_start: bool = True
    arm_home_tol_rad: float = 0.15
    arm_publish_enabled: bool = True
    stick_vx_scale: float = 0.2
    stick_vy_scale: float = 0.15
    stick_wz_scale: float = 0.3
    ext_cmd_timeout_s: float = 0.25

    def validate(self) -> None:
        if not math.isfinite(self.max_depth_age_s) or self.max_depth_age_s <= 0.0:
            raise ValueError("max_depth_age_s must be finite positive")
        if not math.isfinite(self.arm_home_tol_rad) or self.arm_home_tol_rad <= 0.0:
            raise ValueError("arm_home_tol_rad must be finite positive")
        if not math.isfinite(self.ext_cmd_timeout_s) or self.ext_cmd_timeout_s <= 0.0:
            raise ValueError("ext_cmd_timeout_s must be finite positive")


@dataclass
class SkillStepResult:
    """Synchronized leg + arm outputs for one 50 Hz control step."""

    skill_name: str
    leg_target_dls2: np.ndarray
    leg_kp: float
    leg_kd: float
    arm_target_rad: np.ndarray
    arm_command: Optional[ArmTrajectoryCommand]
    info: Dict[str, Any] = field(default_factory=dict)


class SingleSkillRunner:
    """Runs one BaseSkill (nav, climb, or future dynamic-arm skill) with synchronized leg+arm control."""

    def __init__(
        self,
        skill: BaseSkill,
        cfg: Optional[SkillRunnerConfig] = None,
        arm_bridge: Optional[ArmTrajectoryBridge] = None,
    ):
        self.skill = skill
        self.cfg = cfg if cfg is not None else SkillRunnerConfig()
        self.cfg.validate()
        self.arm_bridge = arm_bridge if arm_bridge is not None else ArmTrajectoryBridge(ArmBridgeConfig())
        self._ext_cmd_5d = None  # type: Optional[np.ndarray]
        self._ext_cmd_at = -float("inf")
        self._fixed_climb_speed = None  # type: Optional[float]
        if isinstance(self.skill, ClimbSkillAdapter):
            self._fixed_climb_speed = float(self.skill.cfg.cmd_vx)
        self.reset()

    @property
    def skill_name(self) -> str:
        return str(self.skill.name)

    @property
    def stow_arm_pose(self) -> Optional[np.ndarray]:
        pose = getattr(self.skill, "static_arm_pose", None)
        if pose is None:
            return None
        return np.asarray(pose, dtype=np.float32).copy()

    def reset(self) -> None:
        self._ext_cmd_5d = None
        self._ext_cmd_at = -float("inf")
        self.skill.reset()
        if isinstance(self.skill, ClimbSkillAdapter) and self._fixed_climb_speed is not None:
            self.skill.set_speed(self._fixed_climb_speed)
        self.arm_bridge.reset_command_state()

    def update_arm_status(self, status_dict: Dict[str, Any], now: float) -> bool:
        return self.arm_bridge.update_executor_status(status_dict, now)

    def set_external_cmd_5d(self, cmd_5d: np.ndarray, now: float) -> None:
        if not isinstance(self.skill, NavSkillAdapter):
            raise RuntimeError("当前技能 %s 不接收五维底盘速度指令" % self.skill_name)
        arr = validate_command_5d(cmd_5d)
        arr = np.clip(arr, self.skill.policy.command_low, self.skill.policy.command_high)
        self._ext_cmd_5d = arr.astype(np.float32)
        self._ext_cmd_at = float(now)

    def set_nav_goal(
        self,
        x: float,
        y: float,
        yaw: Optional[float] = None,
        frame: str = "world",
        cur_pos: Optional[np.ndarray] = None,
        cur_yaw: Optional[float] = None,
    ) -> None:
        if not isinstance(self.skill, NavSkillAdapter):
            raise RuntimeError("当前技能 %s 不支持导航位置目标" % self.skill_name)
        self._ext_cmd_5d = None
        self._ext_cmd_at = -float("inf")
        self.skill.set_goal(x, y, yaw=yaw, frame=frame, cur_pos=cur_pos, cur_yaw=cur_yaw)

    def set_climb_speed(self, vx: float) -> float:
        if not isinstance(self.skill, ClimbSkillAdapter):
            raise RuntimeError("当前技能 %s 不支持爬楼速度设置" % self.skill_name)
        clamped = self.skill.set_speed(vx)
        self._fixed_climb_speed = clamped
        return clamped

    def _depth_is_fresh(self, obs: Optional[RobotObservation], now: float) -> Tuple[bool, float]:
        if obs is None or obs.depth_58x87 is None or not math.isfinite(obs.depth_stamp):
            return False, float("inf")
        age = float(now) - float(obs.depth_stamp)
        return (0.0 <= age <= self.cfg.max_depth_age_s), age

    def arm_stow_error(self, actual_arm_q: np.ndarray) -> Optional[float]:
        target = self.stow_arm_pose
        if target is None:
            return None
        q = vector(actual_arm_q, 6)
        return float(np.max(np.abs(q - target)))

    def is_arm_at_stow_pose(self, actual_arm_q: np.ndarray) -> bool:
        target = self.stow_arm_pose
        if target is None:
            return True
        return self.arm_bridge.is_at_pose(actual_arm_q, target, self.cfg.arm_home_tol_rad)

    def can_prepare_legs(self, now: float) -> Tuple[bool, str]:
        """Gate checked on WAIT -> RELEASE (L1) before HAL takes over Go2 legs."""
        if self.cfg.arm_publish_enabled and not self.arm_bridge.is_executor_ready(now):
            return (
                False,
                "机械臂执行节点尚未接管（ready=false），请先运行 tools/preflight.py 按 Enter 接管或 R 越界恢复",
            )
        return True, "ok"

    def can_start_policy(self, now: float, obs: Optional[RobotObservation]) -> Tuple[bool, str]:
        """Strict gate checked on READY -> POLICY (Y) before policy execution starts."""
        if obs is None:
            return False, "缺少完整机器人观测反馈"
        if self.cfg.arm_publish_enabled and not self.arm_bridge.is_executor_ready(now):
            return (
                False,
                "机械臂执行节点未就绪（ready=false），请先确保机械臂已接管",
            )
        target_stow = self.stow_arm_pose
        if self.cfg.require_arm_home_on_start and target_stow is not None:
            err = self.arm_stow_error(obs.arm_pos)
            if err is None or err > self.cfg.arm_home_tol_rad:
                return (
                    False,
                    "机械臂尚未收拢到技能收臂位（当前最大偏差 %.3f rad > %.2f rad），请等待收臂到位后再按 Y"
                    % (float("inf") if err is None else err, self.cfg.arm_home_tol_rad),
                )
        if self.skill.requires_depth:
            fresh, age = self._depth_is_fresh(obs, now)
            if not fresh:
                return (
                    False,
                    "前向深度相机数据缺失或超时（age=%.2fs），请确认 camera/depth_camera_node.py 正常运行" % age,
                )
        return True, "ok"

    def prepare_for_policy(self, now: float, obs: Optional[RobotObservation]) -> Tuple[bool, str]:
        """Validate all prerequisites and reset RL history on READY -> POLICY without disturbing arm stow."""
        ok, detail = self.can_start_policy(now, obs)
        if not ok:
            return False, detail
        self._ext_cmd_5d = None
        self._ext_cmd_at = -float("inf")
        self.skill.reset()
        if isinstance(self.skill, ClimbSkillAdapter) and self._fixed_climb_speed is not None:
            self.skill.set_speed(self._fixed_climb_speed)
        return True, "已启动技能：%s" % self.skill_name

    def plan_arm_stow(self, now: float, actual_arm_q: np.ndarray) -> Optional[ArmTrajectoryCommand]:
        """Smoothly slew PiPER toward the skill's required stow pose during STAND/READY."""
        if not self.cfg.arm_publish_enabled:
            return None
        target = self.stow_arm_pose
        if target is None:
            return None
        return self.arm_bridge.plan_command(now, target, actual_arm_q, reason="stow_home")

    def _apply_nav_commands(self, nav: NavSkillAdapter, now: float, axes: np.ndarray) -> None:
        if not neutral(axes):
            nav.set_velocity(
                vx=float(axes[1]) * self.cfg.stick_vx_scale,
                vy=float(axes[0]) * self.cfg.stick_vy_scale,
                wz=float(axes[2]) * self.cfg.stick_wz_scale,
            )
            return
        if self._ext_cmd_5d is not None and (now - self._ext_cmd_at) < self.cfg.ext_cmd_timeout_s:
            nav.set_command_5d(self._ext_cmd_5d)
            return
        if nav.mode == "velocity":
            nav.set_velocity(0.0, 0.0, 0.0, 0.0, 0.0)

    def step(
        self,
        obs: RobotObservation,
        remote_axes: Optional[np.ndarray] = None,
    ) -> SkillStepResult:
        """Advance one 50 Hz step and return synchronized leg + arm targets.

        Raises RuntimeError if a visual skill's forward depth stream times out (triggers FAULT stop).
        """
        now = float(obs.timestamp)
        axes = np.zeros(3, dtype=np.float64) if remote_axes is None else vector(remote_axes, 3)

        if self.skill.requires_depth:
            fresh, age = self._depth_is_fresh(obs, now)
            if not fresh:
                raise RuntimeError(
                    "前向深度相机断流或超时（age=%.2fs > %.2fs），触发安全停机"
                    % (age, self.cfg.max_depth_age_s)
                )

        if isinstance(self.skill, NavSkillAdapter):
            self._apply_nav_commands(self.skill, now, axes)
            out = self.skill.step(obs, stop_velocity=False)
        else:
            # ClimbSkill runs strictly at fixed --climb-speed (ignoring remote sticks);
            # future dynamic-arm BaseSkill subclasses run their own step(obs).
            out = self.skill.step(obs)

        arm_cmd = None  # type: Optional[ArmTrajectoryCommand]
        if self.cfg.arm_publish_enabled:
            arm_cmd = self.arm_bridge.plan_command(
                now=now,
                desired_arm_q=out.arm_target_rad,
                actual_arm_q=obs.arm_pos,
                max_speed_override=out.arm_max_speed_rad_s,
                reason=self.skill_name,
            )

        info = dict(out.info)
        info["arm_executor_ready"] = self.arm_bridge.is_executor_ready(now)
        info["arm_at_home"] = self.is_arm_at_stow_pose(obs.arm_pos)
        info["arm_command_emitted"] = arm_cmd is not None

        return SkillStepResult(
            skill_name=self.skill_name,
            leg_target_dls2=np.asarray(out.leg_target_dls2, dtype=np.float32),
            leg_kp=float(out.leg_kp),
            leg_kd=float(out.leg_kd),
            arm_target_rad=np.asarray(out.arm_target_rad, dtype=np.float32),
            arm_command=arm_cmd,
            info=info,
        )
