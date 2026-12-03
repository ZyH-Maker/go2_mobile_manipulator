"""ROS 2 Foxy single-skill leg+arm controller (nav, climb, or future dynamic-arm skills).

- Sole CAN owner remains arm/run_executor.py (this node NEVER opens CAN or imports piper_sdk).
- Pure ONNX Runtime inference (zero PyTorch); loads onnxruntime before MuJoCo/ROS for aarch64 TLS safety.
- Runs ONE chosen skill per session (no mid-motion skill switching, no B-key pause):
    * L1: verify arm executor ready -> release SportMode -> 5s stand + auto-stow PiPER to HOME_ARM -> READY
    * Y:  verify arm ready & stowed (+ fresh depth for climb) -> POLICY
    * L2/R2 (or any fault / climb depth timeout): latch FAULT -> HAL soft damping + PiPER hold
    * Long-press Start (1.5 s) in FAULT: restore native SportMode and exit cleanly
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import queue
import signal
import sys
import time
from typing import Any, Dict, Optional, Sequence, Tuple

# Load ONNX Runtime before MuJoCo/ROS consume aarch64 static TLS slots. Zero PyTorch required.
import onnxruntime  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCOMOTION_DIR = ROOT / "locomotion"
SIM2SIM_DIR = ROOT / "third_party/locomotion_policy/sim2sim"
for _p in (str(ROOT), str(LOCOMOTION_DIR), str(SIM2SIM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from base_core import (  # noqa: E402
    ARM_NAMES,
    L1,
    L2,
    LEG_NAMES,
    R2,
    RESTORE_SPORT_EXIT_CODE,
    Y,
    Lifecycle,
    SportRestoreGuard,
    arm_limits_from_urdf,
    check_feedback,
    clamp_leg_target,
    named_arm,
    neutral,
    remote,
    validate_command_5d,
    validate_policy_pd,
    vector,
)
from policy_adapter import DEFAULT_POLICY_DIR, DEFAULT_SCENE_XML  # noqa: E402
from skills.arm_bridge import (  # noqa: E402
    ARM_FEEDBACK_TOPIC,
    ARM_STATUS_TOPIC,
    ARM_TRAJECTORY_TOPIC,
    ArmBridgeConfig,
    ArmTrajectoryBridge,
)
from skills.climb_skill import (  # noqa: E402
    CLIMB_CMD_VX_MAX,
    CLIMB_CMD_VX_MIN,
    CLIMB_DEFAULT_CMD_VX,
    CLIMB_DEPTH_H,
    CLIMB_DEPTH_W,
    DEFAULT_CLIMB_POLICY_DIR,
    ClimbSkillAdapter,
    ClimbSkillConfig,
)
from skills.nav_skill import NavSkillAdapter  # noqa: E402
from skills.skill_base import (  # noqa: E402
    HOME_ARM,
    HOME_LEGS_DLS2,
    RobotObservation,
    euler_from_rotation,
    extract_foot_contacts,
)
from skills.skill_runner import SingleSkillRunner, SkillRunnerConfig  # noqa: E402


def parse_depth_multiarray(data: Sequence[float], layout_dims: Optional[Sequence[Any]] = None) -> np.ndarray:
    """Validate and reshape /forward_depth_image Float32MultiArray into (58, 87) float32."""
    if layout_dims is not None and len(layout_dims) == 2:
        h_dim = int(getattr(layout_dims[0], "size", 0))
        w_dim = int(getattr(layout_dims[1], "size", 0))
        if (h_dim > 0 or w_dim > 0) and (h_dim, w_dim) != (CLIMB_DEPTH_H, CLIMB_DEPTH_W):
            raise ValueError(
                "前向深度布局维度不匹配：期望 (%d, %d)，实际 (%d, %d)"
                % (CLIMB_DEPTH_H, CLIMB_DEPTH_W, h_dim, w_dim)
            )
    arr = np.asarray(data, dtype=np.float32)
    expected = CLIMB_DEPTH_H * CLIMB_DEPTH_W
    if arr.size != expected or not np.isfinite(arr).all():
        raise ValueError("前向深度数组无效：期望 %d 个有限 float32，实际 %d" % (expected, arr.size))
    if float(np.min(arr)) < -0.55 or float(np.max(arr)) > 0.55:
        raise ValueError(
            "前向深度数组超出归一化区间 [-0.5, 0.5]：[%.3f, %.3f]"
            % (float(np.min(arr)), float(np.max(arr)))
        )
    return np.clip(arr.reshape(CLIMB_DEPTH_H, CLIMB_DEPTH_W), -0.5, 0.5).astype(np.float32)


def parse_nav_goal_payload(data: Sequence[float]) -> Tuple[float, float, Optional[float], str]:
    """Parse /skills/nav_goal Float64MultiArray: [x, y], [x, y, yaw], or [x, y, yaw, frame_code].

    frame_code: 0 -> 'world', 1 -> 'robot'. Use NaN for yaw if heading is unconstrained.
    """
    vals = [float(v) for v in data]
    if len(vals) not in (2, 3, 4):
        raise ValueError("导航目标需要 2～4 个数值 [x, y[, yaw[, frame_code]]]")
    x, y = vals[0], vals[1]
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("导航目标 (x, y) 必须为有限数值")
    yaw = None  # type: Optional[float]
    if len(vals) >= 3 and not math.isnan(vals[2]):
        if not math.isfinite(vals[2]):
            raise ValueError("导航目标 yaw 必须为有限数值或 NaN")
        yaw = vals[2]
    frame = "world"
    if len(vals) == 4:
        if vals[3] == 0.0:
            frame = "world"
        elif vals[3] == 1.0:
            frame = "robot"
        else:
            raise ValueError("导航目标 frame_code 必须为 0 (world) 或 1 (robot)")
    return x, y, yaw, frame


def _create_controller_node_class():
    import mujoco
    import rclpy  # noqa: F401
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from dls2_interface.msg import BaseState, BlindState, TrajectoryGenerator
    from mujoco_state import refresh_base_state
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool, Float32MultiArray, Float64MultiArray, String
    from std_srvs.srv import SetBool, Trigger
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from unitree_api.msg import Request, Response
    from unitree_go.msg import LowState

    class SingleSkillController(Node):
        """ROS 2 Foxy single-skill controller publishing Go2 legs + PiPER arm via topics only."""

        def __init__(
            self,
            skill_name: str,
            output: Path,
            peer_pids=(),
            policy_kp: float = 20.0,
            policy_kd: float = 1.5,
            nav_policy_dir: Path = DEFAULT_POLICY_DIR,
            climb_policy_dir: Path = DEFAULT_CLIMB_POLICY_DIR,
            climb_speed: float = CLIMB_DEFAULT_CMD_VX,
            depth_topic: str = "/forward_depth_image",
            foot_contact_source: str = "auto",
            foot_force_threshold: float = 20.0,
            depth_timeout_s: float = 0.5,
            arm_publish: bool = True,
            stow_arm_on_ready: bool = True,
            require_arm_home_on_start: bool = True,
            arm_home_tol_rad: float = 0.15,
            restore_hold_s: float = 1.5,
        ):
            self.policy_kp, self.policy_kd = validate_policy_pd(policy_kp, policy_kd)
            if skill_name not in ("nav", "climb"):
                raise ValueError("不支持的技能名称：%r（可选：nav, climb）" % (skill_name,))
            super().__init__("go2_piper_skill_controller")
            self.skill_name = str(skill_name)
            self.life = Lifecycle()
            self.restore_guard = SportRestoreGuard(hold_seconds=restore_hold_s)
            self.restore_requested = False
            self.restore_report_at = 0.0
            self.peer_pids = tuple(peer_pids)
            self.hal_ack = False
            self.release_confirmed = False
            self.release_confirmed_at = None
            self.hal_enable_at = None
            self.output = output
            self.events = queue.Queue()
            self.receipts = {}  # type: Dict[str, float]
            self.raw = self.base = self.blind = self.arm = None
            self.depth_58x87 = None  # type: Optional[np.ndarray]
            self.depth_stamp = -float("inf")
            self.old_keys = None
            self.axes = np.zeros(3)
            self.keys = 0
            self.hal_active = False
            self.rpc = self.service_future = None
            self.started = self.dwell = None
            self.leg_start = None
            self.fault_stop_sent = False
            self.fault_hal_stop_sent = False
            self.fault_arm_hold_sent = False
            self.fault_logged = False
            self.foot_contact_source = str(foot_contact_source)
            self.foot_force_threshold = float(foot_force_threshold)
            self.arm_publish = bool(arm_publish)
            self.stow_arm_on_ready = bool(stow_arm_on_ready)
            self.last_phase = None
            self.wait_report_at = 0.0
            self.ready_report_at = 0.0
            self.last_status_pub_at = 0.0
            self.last_arm_conflict_warn_at = 0.0
            self._last_obs = None  # type: Optional[RobotObservation]

            # MuJoCo kinematics model for exact COM-in-base velocity matching training ABI
            self.scene_xml = DEFAULT_SCENE_XML
            self.model = mujoco.MjModel.from_xml_path(str(self.scene_xml))
            self.data = mujoco.MjData(self.model)
            self.base_id = self.model.body("base").id
            self.leg_qpos_ids = [self.model.joint(n).qposadr[0] for n in LEG_NAMES]
            self.leg_dof_ids = [self.model.joint(n).dofadr[0] for n in LEG_NAMES]
            self.arm_qpos_ids = [self.model.joint(n).qposadr[0] for n in ARM_NAMES]
            self.arm_dof_ids = [self.model.joint(n).dofadr[0] for n in ARM_NAMES]
            self.base_rotation = np.eye(3)
            self.base_lin_vel_b = np.zeros(3)
            self.base_ang_vel_b = np.zeros(3)
            self.base_pos_w = np.zeros(3)

            # Build and prewarm ONLY the selected skill BEFORE creating publishers/timers.
            if self.skill_name == "nav":
                self.skill = NavSkillAdapter(
                    policy_dir=nav_policy_dir,
                    leg_kp=self.policy_kp,
                    leg_kd=self.policy_kd,
                    prewarm=True,
                )
                self.stand_leg_target = self.skill.policy.default_joint_pos_leg.copy()
            else:
                clamped_speed = float(np.clip(float(climb_speed), CLIMB_CMD_VX_MIN, CLIMB_CMD_VX_MAX))
                self.skill = ClimbSkillAdapter(
                    policy_dir=climb_policy_dir,
                    cfg=ClimbSkillConfig(
                        cmd_vx=clamped_speed,
                        depth_lag_frames=0,
                        leg_kp=self.policy_kp,
                        leg_kd=self.policy_kd,
                    ),
                    prewarm=True,
                )
                self.stand_leg_target = HOME_LEGS_DLS2.astype(float).copy()

            self.arm_bridge = ArmTrajectoryBridge(ArmBridgeConfig())
            self.runner = SingleSkillRunner(
                skill=self.skill,
                cfg=SkillRunnerConfig(
                    max_depth_age_s=depth_timeout_s,
                    require_arm_home_on_start=require_arm_home_on_start,
                    arm_home_tol_rad=arm_home_tol_rad,
                    arm_publish_enabled=self.arm_publish,
                ),
                arm_bridge=self.arm_bridge,
            )

            self.joint_limits = np.array(
                [self.model.jnt_range[self.model.joint(n).id] for n in LEG_NAMES], dtype=float
            )
            self.leg_target_limits = None
            standard_urdf = ROOT / "models/piper_limits.urdf"
            self.arm_limits = arm_limits_from_urdf(standard_urdf)
            self.torque = (
                np.array(
                    [self.model.actuator_ctrlrange[self.model.actuator(n).id, 1] for n in LEG_NAMES],
                    dtype=float,
                )
                * 0.95
            )

            self.stream = output.open("w", buffering=1)
            self.stream.write(
                json.dumps(
                    {
                        "kind": "start",
                        "controller": "single_skill_controller",
                        "skill": self.skill_name,
                        "arm_publish": self.arm_publish,
                        "stow_arm_on_ready": self.stow_arm_on_ready,
                        "require_arm_home_on_start": require_arm_home_on_start,
                        "home_arm_rad": HOME_ARM.tolist(),
                        "policy_PD": [self.policy_kp, self.policy_kd],
                        "stand_PD": [60.0, 5.0],
                        "depth_topic": depth_topic if self.skill.requires_depth else None,
                        "depth_timeout_s": depth_timeout_s if self.skill.requires_depth else None,
                    }
                )
                + "\n"
            )

            # Core subscriptions
            self.create_subscription(LowState, "/lowstate", self.on_low, qos_profile_sensor_data)
            self.create_subscription(BaseState, "/base_state", lambda m: self.receive("base", m), 1)
            self.create_subscription(BlindState, "/blind_state", lambda m: self.receive("blind", m), 1)
            self.create_subscription(JointState, ARM_FEEDBACK_TOPIC, self.on_arm, 1)
            self.create_subscription(String, ARM_STATUS_TOPIC, self.on_arm_status, 1)
            self.create_subscription(Bool, "/locopilot/hal_active", self.on_hal, 1)
            self.create_subscription(Response, "/api/motion_switcher/response", self.on_response, 1)

            # Skill-specific subscriptions (no /skills/select mid-motion switching)
            if self.skill.requires_depth:
                self.create_subscription(Float32MultiArray, depth_topic, self.on_depth, 1)
            if isinstance(self.skill, NavSkillAdapter):
                self.create_subscription(Float64MultiArray, "/locopilot/cmd_5d", self.on_cmd_5d, 1)
                self.create_subscription(Float64MultiArray, "/skills/nav_goal", self.on_nav_goal, 1)

            # Publishers (simultaneous legs + arm topics; zero CAN access)
            self.api_pub = self.create_publisher(Request, "/api/motion_switcher/request", 1)
            self.leg_pub = self.create_publisher(TrajectoryGenerator, "/trajectory_generator", 1)
            self.arm_traj_pub = (
                self.create_publisher(JointTrajectory, ARM_TRAJECTORY_TOPIC, 1) if self.arm_publish else None
            )
            self.status_pub = self.create_publisher(String, "/skills/status", 1)

            # Service clients
            self.enable_hal = self.create_client(SetBool, "/locopilot/arm_lowlevel")
            self.stop_hal = self.create_client(SetBool, "/locopilot/arm_lowlevel")
            self.arm_hold_client = self.create_client(Trigger, "/follower/arm_controller/hold")

            self.timer = self.create_timer(0.02, self.tick)
            self.get_logger().info(
                "单技能控制器已启动：技能=%s，机械臂话题发布=%s（CAN 唯一归属 arm/run_executor.py）"
                % (self.skill_name, self.arm_publish)
            )

        def receive(self, name: str, msg) -> None:
            setattr(self, name, msg)
            self.receipts[name] = time.monotonic()

        def on_arm(self, msg) -> None:
            try:
                named_arm(msg.name, msg.position, msg.velocity)
            except (ValueError, IndexError):
                self.life.fault("机械臂反馈格式或关节名称无效")
                return
            self.receive("arm", msg)

        def on_arm_status(self, msg) -> None:
            try:
                status = json.loads(msg.data)
            except (ValueError, TypeError):
                return
            self.runner.update_arm_status(status, time.monotonic())

        def on_depth(self, msg) -> None:
            try:
                layout = getattr(msg, "layout", None)
                dims = getattr(layout, "dim", None) if layout is not None else None
                self.depth_58x87 = parse_depth_multiarray(msg.data, layout_dims=dims)
                self.depth_stamp = time.monotonic()
                self.receipts["depth"] = self.depth_stamp
            except (ValueError, TypeError) as exc:
                self.get_logger().warning("忽略无效前向深度消息：%s" % exc)

        def on_low(self, msg) -> None:
            self.receive("raw", msg)
            try:
                keys, axes = remote(msg.wireless_remote)
            except ValueError as exc:
                self.receipts.pop("remote", None)
                self.axes = np.zeros(3)
                self.keys = 0
                self.old_keys = None
                if self.life.phase != "WAIT":
                    self.life.fault("遥控器反馈无效或不可用：" + str(exc))
                return
            self.receipts["remote"] = time.monotonic()
            self.keys, self.axes = keys, axes
            if (keys & (L2 | R2)) and self.life.phase not in ("WAIT", "FAULT"):
                self.events.put("stop")
            if self.old_keys is not None:
                edges = keys & ~self.old_keys
                # Only L1 (prepare) and Y (start policy); B-key pause intentionally removed.
                for mask, event in [(L1, "prepare"), (Y, "rl")]:
                    if edges & mask:
                        self.events.put(event)
            self.old_keys = keys

        def on_hal(self, msg) -> None:
            self.hal_active = msg.data
            self.receipts["hal"] = time.monotonic()

        def on_cmd_5d(self, msg) -> None:
            try:
                cmd = validate_command_5d(msg.data)
                self.runner.set_external_cmd_5d(cmd, time.monotonic())
            except Exception as exc:
                self.get_logger().warning("忽略无效五维底盘指令：%s" % exc)

        def on_nav_goal(self, msg) -> None:
            try:
                x, y, yaw, frame = parse_nav_goal_payload(msg.data)
                cur_pos = None if self._last_obs is None else self._last_obs.base_pos_w
                cur_yaw = None if self._last_obs is None else euler_from_rotation(self._last_obs.base_rotation)[2]
                self.runner.set_nav_goal(x, y, yaw=yaw, frame=frame, cur_pos=cur_pos, cur_yaw=cur_yaw)
                self.get_logger().info("更新导航目标：(%.2f, %.2f, yaw=%s, frame=%s)" % (x, y, yaw, frame))
            except Exception as exc:
                self.get_logger().warning("忽略无效导航目标：%s" % exc)

        def call_service(self, client, value: bool, label: str) -> None:
            if not client.service_is_ready():
                raise ValueError("服务不可用：" + label)
            if label == "hal_enable":
                self.hal_enable_at = time.monotonic()
            req = SetBool.Request()
            req.data = value
            self.service_future = (client.call_async(req), time.monotonic(), label)

        def service_done(self) -> Optional[str]:
            future, at, label = self.service_future
            if future.done():
                response = future.result()
                if response is None or not response.success:
                    raise ValueError(
                        "服务拒绝：" + label + "；" + (response.message if response is not None else "未收到响应")
                    )
                self.service_future = None
                return label
            if time.monotonic() - at > 6.0:
                raise ValueError("服务响应超时：" + label)
            return None

        def api(self, api_id: int) -> None:
            req = Request()
            req.header.identity.id = time.time_ns()
            req.header.identity.api_id = api_id
            self.rpc = [req.header.identity.id, api_id, time.monotonic(), None]
            self.api_pub.publish(req)

        def on_response(self, msg) -> None:
            if self.rpc and msg.header.identity.id == self.rpc[0]:
                self.rpc[3] = msg

        def validate(self, now: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, RobotObservation]:
            for name in ("raw", "remote", "base", "blind", "hal", "arm"):
                try:
                    check_feedback(now, [self.receipts.get(name, -float("inf"))])
                except ValueError:
                    raise ValueError(
                        "遥控器不可用：请开启并配对遥控器，将摇杆回中" if name == "remote" else "反馈超时：" + name
                    )
            q, dq = named_arm(self.arm.name, self.arm.position, self.arm.velocity)
            legs = vector(self.blind.joints_position, 12)
            speeds = vector(self.blind.joints_velocity, 12)
            quat = vector(self.base.pose.orientation, 4)
            quat_norm = float(np.linalg.norm(quat))
            if quat_norm < 1e-6:
                raise ValueError("姿态四元数为零，无效")
            quat = quat / quat_norm
            vector(self.base.pose.position, 3)
            vector(self.base.velocity.linear, 3)
            vector(self.base.velocity.angular, 3)

            self.data.qpos[:3] = self.base.pose.position
            self.data.qpos[3:7] = np.roll(quat, 1)
            self.data.qpos[self.leg_qpos_ids] = legs
            self.data.qpos[self.arm_qpos_ids] = q
            self.data.qvel[:3] = self.base.velocity.linear
            self.data.qvel[3:6] = self.base.velocity.angular
            self.data.qvel[self.leg_dof_ids] = speeds
            self.data.qvel[self.arm_dof_ids] = dq
            (
                self.base_rotation,
                self.base_lin_vel_b,
                self.base_ang_vel_b,
                self.base_pos_w,
            ) = refresh_base_state(self.model, self.data, self.base_id)

            if (q < self.arm_limits[:, 0] - 0.02).any() or (q > self.arm_limits[:, 1] + 0.02).any():
                raise ValueError("机械臂位置超出标准版 Piper 范围")
            if (legs < self.joint_limits[:, 0] - 0.02).any() or (legs > self.joint_limits[:, 1] + 0.02).any():
                raise ValueError("腿部位置超出模型范围")
            if self.life.phase in ("STAND", "READY", "POLICY") and not self.hal_active:
                raise ValueError("HAL 已停止或看门狗故障已锁定")

            foot_force = getattr(self.raw, "foot_force", None)
            stance = getattr(self.base, "stance_status", None)
            contacts = extract_foot_contacts(
                lowstate_foot_force=foot_force,
                base_stance_status=stance,
                threshold=self.foot_force_threshold,
                source=self.foot_contact_source,
            )

            obs = RobotObservation(
                timestamp=now,
                base_pos_w=self.base_pos_w.copy(),
                base_rotation=self.base_rotation.copy(),
                base_lin_vel_b=self.base_lin_vel_b.copy(),
                base_ang_vel_b=self.base_ang_vel_b.copy(),
                leg_pos_dls2=legs.copy(),
                leg_vel_dls2=speeds.copy(),
                arm_pos=q.copy(),
                arm_vel=dq.copy(),
                foot_contact=contacts,
                depth_58x87=self.depth_58x87,
                depth_stamp=self.depth_stamp,
                dt=0.02,
            )
            self._last_obs = obs
            return q, dq, legs, speeds, obs

        def publish_legs(self, q: np.ndarray, kp: float, kd: float) -> None:
            msg = TrajectoryGenerator()
            msg.timestamp = float(self.get_clock().now().nanoseconds)
            msg.joints_position = vector(q, 12).tolist()
            msg.joints_velocity = [0.0] * 12
            msg.kp = [float(kp)] * 12
            msg.kd = [float(kd)] * 12
            self.leg_pub.publish(msg)

        def publish_arm_command(self, arm_cmd, now: float) -> bool:
            if arm_cmd is None or self.arm_traj_pub is None:
                return False
            if self.count_publishers(ARM_TRAJECTORY_TOPIC) != 1:
                self.arm_bridge.reset_command_state()
                if now - self.last_arm_conflict_warn_at >= 2.0:
                    self.last_arm_conflict_warn_at = now
                    self.get_logger().warning(
                        "跳过机械臂轨迹发布：%s 存在冲突发布者（请关闭键盘等其他机械臂发布节点）"
                        % ARM_TRAJECTORY_TOPIC
                    )
                return False
            msg = arm_cmd.to_ros_joint_trajectory(JointTrajectory, JointTrajectoryPoint)
            self.arm_traj_pub.publish(msg)
            return True

        def publish_status(self, now: float) -> None:
            if now - self.last_status_pub_at < 0.1:
                return
            self.last_status_pub_at = now
            depth_age = float("inf") if not math.isfinite(self.depth_stamp) else max(0.0, now - self.depth_stamp)
            arm_at_home = None
            if self._last_obs is not None:
                arm_at_home = self.runner.is_arm_at_stow_pose(self._last_obs.arm_pos)
            payload = {
                "phase": self.life.phase,
                "skill": self.skill_name,
                "arm_publish": self.arm_publish,
                "arm_executor_ready": self.arm_bridge.is_executor_ready(now),
                "arm_executor_phase": self.arm_bridge.executor_phase,
                "arm_at_home": arm_at_home,
                "depth_required": self.skill.requires_depth,
                "depth_ready": self.depth_58x87 is not None and depth_age <= self.runner.cfg.max_depth_age_s,
                "depth_age_s": None if not math.isfinite(depth_age) else round(depth_age, 3),
                "reason": self.life.reason,
            }
            msg = String()
            msg.data = json.dumps(payload, ensure_ascii=False)
            self.status_pub.publish(msg)

        def tick(self) -> None:
            now = time.monotonic()
            try:
                while not self.events.empty():
                    event = self.events.get_nowait()
                    if event == "prepare" and self.life.phase == "WAIT":
                        try:
                            q, dq, legs, speeds, _ = self.validate(now)
                            if not neutral(self.axes):
                                raise ValueError("准备前请将摇杆回中")
                        except ValueError as exc:
                            self.get_logger().warning("准备条件未满足，继续等待：" + str(exc))
                            continue
                        ok_arm, detail_arm = self.runner.can_prepare_legs(now)
                        if not ok_arm:
                            self.get_logger().warning("准备条件未满足，继续等待：" + detail_arm)
                            continue
                        if not self.enable_hal.service_is_ready():
                            self.get_logger().warning("准备条件未满足，继续等待：HAL 接管服务不可用")
                            continue
                        if self.count_publishers("/trajectory_generator") != 1:
                            self.get_logger().warning("准备条件未满足，继续等待：腿部轨迹发布者缺失或冲突")
                            continue
                        if self.arm_publish and self.count_publishers(ARM_TRAJECTORY_TOPIC) != 1:
                            self.get_logger().warning(
                                "准备条件未满足，继续等待：%s 存在冲突发布者（请先关闭键盘等节点）"
                                % ARM_TRAJECTORY_TOPIC
                            )
                            continue
                        self.leg_start = legs.copy()
                        self.life.phase = "RELEASE"
                        self.started = now
                        self.publish_legs(self.leg_start, 60.0, 5.0)
                        self.stream.write(
                            json.dumps({"kind": "handover_start", "at": now, "leg_start": self.leg_start.tolist()}) + "\n"
                        )
                        self.api(1003)
                        self.get_logger().info("正在释放 Go2 原控制器，接管后站立并自动收拢机械臂到技能收臂位")
                        continue
                    elif event == "rl" and self.life.phase == "READY":
                        if not neutral(self.axes):
                            self.get_logger().warning("启动策略前请先将摇杆回中，保持 READY")
                            continue
                        try:
                            _, _, _, _, ready_obs = self.validate(now)
                        except ValueError as exc:
                            self.get_logger().warning("启动策略前反馈校验未通过，保持 READY：%s" % exc)
                            continue
                        ok, detail = self.runner.prepare_for_policy(now, ready_obs)
                        if not ok:
                            self.get_logger().warning("启动策略条件未满足，保持 READY：%s" % detail)
                            continue
                        self.life.action("rl", True)
                    elif event == "stop":
                        self.life.action("stop", True)

                if self.life.phase == "WAIT":
                    if now - self.wait_report_at > 2.0:
                        self.wait_report_at = now
                        try:
                            self.validate(now)
                            ok_arm, detail_arm = self.runner.can_prepare_legs(now)
                            depth_txt = (
                                "，深度就绪=%s"
                                % (
                                    self.depth_58x87 is not None
                                    and (now - self.depth_stamp) <= self.runner.cfg.max_depth_age_s
                                )
                                if self.skill.requires_depth
                                else ""
                            )
                            if ok_arm:
                                self.get_logger().info(
                                    "等待中，反馈正常；技能=%s；机械臂已接管%s；摇杆回中按 L1 开始站立与自动收臂"
                                    % (self.skill_name, depth_txt)
                                )
                            else:
                                self.get_logger().info("等待中，%s" % detail_arm)
                        except ValueError as exc:
                            self.get_logger().info("等待中，条件未满足：" + str(exc))
                    self.publish_status(now)
                    return

                if self.life.phase == "FAULT":
                    self.stop_outputs()
                    if not self.restore_requested:
                        self._check_sport_restore(now)
                    self.publish_status(now)
                    return

                for pid in self.peer_pids:
                    try:
                        os.kill(pid, 0)
                        if Path("/proc/%d/stat" % pid).read_text().split()[2] == "Z":
                            raise ProcessLookupError()
                    except (ProcessLookupError, FileNotFoundError):
                        raise ValueError("必要控制进程已退出：%d" % pid)

                q, dq, legs, speeds, obs = self.validate(now)
                phase = self.life.phase
                if phase == "RELEASE":
                    self.publish_legs(self.leg_start, 60.0, 5.0)
                    if self.rpc:
                        if now - self.rpc[2] > 3.0:
                            raise ValueError("原控制器切换请求超时")
                        response = self.rpc[3]
                        if response is not None:
                            api_id = self.rpc[1]
                            self.rpc = None
                            if response.header.status.code != 0:
                                raise ValueError("原控制器拒绝切换请求")
                            if api_id == 1003:
                                self.api(1001)
                            else:
                                if json.loads(response.data).get("name") != "":
                                    raise ValueError("原控制器仍处于活动状态")
                                self.release_confirmed = True
                                self.release_confirmed_at = now
                    elif self.service_future:
                        self.hal_ack = self.service_done() == "hal_enable"
                    if self.release_confirmed and not self.hal_ack and self.service_future is None:
                        self.call_service(self.enable_hal, True, "hal_enable")
                    if self.hal_ack and self.hal_active:
                        self.stream.write(
                            json.dumps(
                                {
                                    "kind": "handover_active",
                                    "at": now,
                                    "release_confirmed_at": self.release_confirmed_at,
                                    "hal_enable_at": self.hal_enable_at,
                                    "leg_start": self.leg_start.tolist(),
                                    "leg_q": legs.tolist(),
                                }
                            )
                            + "\n"
                        )
                        self.started = now
                        self.dwell = None
                        self.life.action("lowlevel_confirmed")
                    elif self.hal_ack and now - self.hal_enable_at > 8.0:
                        raise ValueError("等待 HAL 接管状态超时")
                elif phase == "STAND":
                    alpha = float(np.clip((now - self.started) / 5.0, 0.0, 1.0))
                    target = (1.0 - alpha) * self.leg_start + alpha * self.stand_leg_target
                    sent_target = clamp_leg_target(target, legs, speeds, 60.0, 5.0, self.torque, self.leg_target_limits)
                    self.publish_legs(sent_target, 60.0, 5.0)
                    if self.stow_arm_on_ready:
                        self.publish_arm_command(self.runner.plan_arm_stow(now, q), now)
                    error = float(np.max(np.abs(legs - target)))
                    speed = float(np.max(np.abs(speeds)))
                    ready = alpha == 1.0 and error < 0.30 and speed < 0.2
                    self.dwell = now if ready and self.dwell is None else (self.dwell if ready else None)
                    if self.dwell is not None and now - self.dwell >= 0.5:
                        self.life.action("stand_ready")
                    elif now - self.started > 13.0:
                        raise ValueError("站立到位超时：最大误差 %.3f rad，最大速度 %.3f rad/s" % (error, speed))
                elif phase == "READY":
                    sent_target = clamp_leg_target(
                        self.stand_leg_target, legs, speeds, 60.0, 5.0, self.torque, self.leg_target_limits
                    )
                    self.publish_legs(sent_target, 60.0, 5.0)
                    if self.stow_arm_on_ready:
                        self.publish_arm_command(self.runner.plan_arm_stow(now, q), now)
                    if now - self.ready_report_at > 2.0:
                        self.ready_report_at = now
                        ok_start, detail_start = self.runner.can_start_policy(now, obs)
                        if ok_start:
                            self.get_logger().info(
                                "READY 已全部就绪（技能=%s，机械臂已到达技能收臂位）；摇杆回中按 Y 启动"
                                % self.skill_name
                            )
                        else:
                            self.get_logger().info("READY 等待中：%s" % detail_start)
                elif phase == "POLICY":
                    res = self.runner.step(obs, remote_axes=self.axes)
                    leg_cmd = clamp_leg_target(
                        res.leg_target_dls2, legs, speeds, res.leg_kp, res.leg_kd, self.torque, self.leg_target_limits
                    )
                    self.publish_legs(leg_cmd, res.leg_kp, res.leg_kd)
                    arm_sent = self.publish_arm_command(res.arm_command, now)
                    self.stream.write(
                        json.dumps(
                            {
                                "kind": "policy",
                                "at": now,
                                "skill": res.skill_name,
                                "leg_target": leg_cmd.tolist(),
                                "arm_q": q.tolist(),
                                "arm_target": res.arm_target_rad.tolist(),
                                "arm_sent": arm_sent,
                            }
                        )
                        + "\n"
                    )

                if self.last_phase != self.life.phase:
                    self.get_logger().info("阶段：%s（技能=%s）" % (self.life.phase, self.skill_name))
                    self.stream.write(json.dumps({"kind": "phase", "at": now, "phase": self.life.phase}) + "\n")
                    self.last_phase = self.life.phase
                self.publish_status(now)
            except Exception as exc:
                self.life.fault(exc)
                self.get_logger().error(str(exc))
                self.stop_outputs()
                self.publish_status(now)

        def _check_sport_restore(self, now: float) -> None:
            quat_wxyz = None
            leg_dq = None
            if self.raw is not None:
                imu = getattr(self.raw, "imu_state", None)
                if imu is not None:
                    quat_wxyz = getattr(imu, "quaternion", None)
                motors = getattr(self.raw, "motor_state", None)
                if motors is not None and len(motors) >= 12:
                    leg_dq = [m.dq for m in motors[:12]]
            raw_age = now - self.receipts.get("raw", -float("inf"))
            remote_age = now - self.receipts.get("remote", -float("inf"))
            triggered, status, elapsed = self.restore_guard.update(
                now, self.life.phase, self.keys, self.axes, quat_wxyz, leg_dq, raw_age, remote_age
            )
            if triggered:
                self.restore_requested = True
                self.get_logger().info("已满足全部安全条件并长按 Start，正在退出以停止 HAL 并恢复原生 Sport...")
                self.stream.write(
                    json.dumps({"kind": "restore_sport_requested", "at": now, "reason": self.life.reason}) + "\n"
                )
                return
            if status != "idle" and now - self.restore_report_at >= 0.5:
                self.restore_report_at = now
                if status == "holding":
                    self.get_logger().info(
                        "检测到长按 Start，请保持摇杆回中与机身静止（%.1f / %.1f 秒）..."
                        % (elapsed, self.restore_guard.hold_seconds)
                    )
                else:
                    self.get_logger().warning("恢复 Sport 被阻止：%s" % status)

        def stop_outputs(self) -> None:
            if self.last_phase != "FAULT":
                self.get_logger().error("故障已锁定：%s" % self.life.reason)
                self.last_phase = "FAULT"
            if not self.fault_hal_stop_sent and self.stop_hal.service_is_ready():
                req = SetBool.Request()
                req.data = False
                self.stop_hal.call_async(req)
                self.fault_hal_stop_sent = True
                self.fault_stop_sent = True
            if self.arm_publish and not self.fault_arm_hold_sent and self.arm_hold_client.service_is_ready():
                self.arm_hold_client.call_async(Trigger.Request())
                self.fault_arm_hold_sent = True
            if not self.fault_logged and (self.fault_hal_stop_sent or self.fault_arm_hold_sent):
                self.fault_logged = True
                self.stream.write(json.dumps({"kind": "stop", "reason": self.life.reason}) + "\n")

    return SingleSkillController


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", choices=["nav", "climb"], required=True, help="本次运行的单个技能")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runtime/logs/base" / ("skill_%s.jsonl" % time.strftime("%Y%m%d_%H%M%S")),
    )
    parser.add_argument("--nav-policy", type=Path, default=DEFAULT_POLICY_DIR)
    parser.add_argument("--climb-policy", type=Path, default=DEFAULT_CLIMB_POLICY_DIR)
    parser.add_argument(
        "--climb-speed",
        type=float,
        default=CLIMB_DEFAULT_CMD_VX,
        help="climb 模式固定前爬速度 [0.30, 0.60] m/s（完全忽略摇杆）",
    )
    parser.add_argument("--policy-kp", type=float, default=20.0)
    parser.add_argument("--policy-kd", type=float, default=1.5)
    parser.add_argument("--depth-topic", default="/forward_depth_image")
    parser.add_argument("--foot-contact-source", choices=["auto", "lowstate", "stance_status"], default="auto")
    parser.add_argument("--foot-force-threshold", type=float, default=20.0)
    parser.add_argument("--depth-timeout-s", type=float, default=0.5)
    parser.add_argument("--arm-home-tol-rad", type=float, default=0.15)
    parser.add_argument("--no-arm-publish", action="store_true", help="禁用机械臂轨迹发布（只读机械臂）")
    parser.add_argument("--no-stow-arm-on-ready", action="store_true", help="禁用 L1/READY 自动收臂")
    parser.add_argument("--no-require-arm-home", action="store_true", help="禁用按 Y 前强制机械臂到位门禁")
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument("--peer-pid", type=int, action="append", default=[])
    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_policy_pd(args.policy_kp, args.policy_kd)
    except ValueError as exc:
        parser.error(str(exc))
    if not math.isfinite(args.climb_speed) or not (CLIMB_CMD_VX_MIN <= args.climb_speed <= CLIMB_CMD_VX_MAX):
        parser.error("--climb-speed 必须在 [%.2f, %.2f] m/s 范围内" % (CLIMB_CMD_VX_MIN, CLIMB_CMD_VX_MAX))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.lock_fd is None:
        lock = open("/tmp/go2_piper_s2r_live.lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        lock = os.fdopen(args.lock_fd, "a")

    import rclpy

    node_cls = _create_controller_node_class()
    rclpy.init()
    exiting = [False]

    def stop(signum, frame):
        exiting[0] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    node = node_cls(
        skill_name=args.skill,
        output=args.output,
        peer_pids=args.peer_pid,
        policy_kp=args.policy_kp,
        policy_kd=args.policy_kd,
        nav_policy_dir=args.nav_policy,
        climb_policy_dir=args.climb_policy,
        climb_speed=args.climb_speed,
        depth_topic=args.depth_topic,
        foot_contact_source=args.foot_contact_source,
        foot_force_threshold=args.foot_force_threshold,
        depth_timeout_s=args.depth_timeout_s,
        arm_publish=not args.no_arm_publish,
        stow_arm_on_ready=not args.no_stow_arm_on_ready,
        require_arm_home_on_start=not args.no_require_arm_home,
        arm_home_tol_rad=args.arm_home_tol_rad,
    )
    if args.skill == "nav":
        print(
            "单技能控制器已就绪（nav 平地导航）：L1 准备并自动收臂；机械臂到位后按 Y 启动；"
            "松摇杆即停稳；L2/R2 急停；故障后长按 Start 1.5 秒恢复原生 Sport。",
            flush=True,
        )
    else:
        print(
            "单技能控制器已就绪（climb 视觉爬楼梯，固定速度 %.2f m/s，完全忽略摇杆）："
            "L1 准备并自动收臂；机械臂到位且深度就绪后按 Y 启动；深度超时或 L2/R2 立即安全停机；"
            "故障后长按 Start 1.5 秒恢复原生 Sport。" % args.climb_speed,
            flush=True,
        )
    try:
        while rclpy.ok() and not exiting[0] and not node.restore_requested:
            rclpy.spin_once(node, timeout_sec=0.02)
    finally:
        if not node.restore_requested:
            node.life.fault("操作者退出")
            until = time.monotonic() + 1.0
            while rclpy.ok() and time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.02)
        node.stream.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        lock.close()
    if node.restore_requested and not exiting[0]:
        raise SystemExit(RESTORE_SPORT_EXIT_CODE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
