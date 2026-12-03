"""Go2 + PiPER + 前向深度相机统一中文交互式起飞前体检程序（无需分技能参数）。

安全原则：
- 绝不访问 CAN（can0 永远独占归属 arm/run_executor.py）。
- 绝不发布 /follower/arm_controller/joint_trajectory（零发布者冲突，不驱动机械臂做任意运动）。
- 仅通过 ROS 2 订阅状态，并在需要时通过按钮调用机械臂 enable / recover / hold 服务，
  彻底替代手动执行 ros2 service call。

检查项与结论：
- Go2 底盘：/lowstate 频率、遥控器在线与摇杆回中、未按 L2/R2、机身倾角、腿角有限性、足端力读数。
- PiPER 机械臂：反馈在线、限位检查（正常 / 轻微越界 <=5° 可按 R 恢复 / 严重越界 >5° 拦截）、
  接管状态（未接管按 Enter）、轨迹发布者冲突检测。
- 前向深度相机：/forward_depth_image 帧率、58x87 维度与归一化范围、终端字符预览与按 S 保存预览图；
  未检测到相机时仍明确提示可运行 nav，仅 climb 暂不可用。
"""
import argparse
from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import select
import signal
import sys
import termios
import time
import tty
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCOMOTION_DIR = ROOT / "locomotion"
for _p in (str(ROOT), str(LOCOMOTION_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from base_core import (  # noqa: E402
    L2,
    R2,
    arm_limits_from_urdf,
    named_arm,
    neutral,
    remote,
    roll_pitch_from_wxyz,
    vector,
)
from skills.arm_bridge import ARM_FEEDBACK_TOPIC, ARM_STATUS_TOPIC, ARM_TRAJECTORY_TOPIC  # noqa: E402
from skills.skill_base import HOME_ARM, UNITREE_TO_POLICY_FEET  # noqa: E402
from skills.skill_controller import parse_depth_multiarray  # noqa: E402

ARM_SERVICE_PREFIX = "/follower/arm_controller"
DEFAULT_PREVIEW_DIR = ROOT / "runtime/reports/preflight"
DEFAULT_ARM_LIMITS_URDF = ROOT / "models/piper_limits.urdf"

# Match arm/arm_config.py exactly: RANGE_TOLERANCE_DEG=1.0, RECOVERY_MAX_DEG=5.0
ARM_RANGE_TOL_DEG = 1.0
ARM_RECOVERY_MAX_DEG = 5.0
DEPTH_MAX_DIST_M = 3.5

# Exact Unitree Go2 joint bounds (+0.05 rad tolerance) in LowState.motor_state order:
# FR (0..2), FL (3..5), RR (6..8), RL (9..11). Rear thighs allow up to +4.54 rad when crouched.
_FRONT_LEG_BOUNDS_RAD = ((-1.10, 1.10), (-1.62, 3.55), (-2.78, -0.78))
_REAR_LEG_BOUNDS_RAD = ((-1.10, 1.10), (-0.58, 4.59), (-2.78, -0.78))
GO2_LEG_BOUNDS_RAD = _FRONT_LEG_BOUNDS_RAD * 2 + _REAR_LEG_BOUNDS_RAD * 2


@dataclass
class PreflightConfig:
    go2_timeout_s: float = 0.3
    arm_timeout_s: float = 0.5
    depth_timeout_s: float = 0.8
    max_tilt_deg: float = 25.0
    arm_range_tol_deg: float = ARM_RANGE_TOL_DEG
    arm_recovery_max_deg: float = ARM_RECOVERY_MAX_DEG
    depth_max_distance_m: float = DEPTH_MAX_DIST_M


@dataclass
class PreflightSnapshot:
    """All live sensor/status data observed by preflight at timestamp `now`."""

    now: float
    # Go2 /lowstate
    lowstate_stamp: float = -float("inf")
    lowstate_hz: float = 0.0
    remote_stamp: float = -float("inf")
    remote_keys: int = 0
    remote_axes: Optional[np.ndarray] = None
    remote_error: str = ""
    imu_quat_wxyz: Optional[Sequence[float]] = None
    leg_q_unitree: Optional[Sequence[float]] = None
    foot_force_unitree: Optional[Sequence[float]] = None
    # PiPER arm
    arm_feedback_stamp: float = -float("inf")
    arm_q_rad: Optional[np.ndarray] = None
    arm_feedback_error: str = ""
    arm_status_stamp: float = -float("inf")
    arm_status: Optional[Dict[str, Any]] = None
    arm_traj_publishers: int = 0
    # Forward depth camera
    depth_stamp: float = -float("inf")
    depth_hz: float = 0.0
    depth_58x87: Optional[np.ndarray] = None
    depth_error: str = ""
    # Last interactive action notice
    notice: str = ""


@dataclass
class PreflightReport:
    go2_ok: bool
    arm_ok: bool
    camera_ok: bool
    nav_ready: bool
    climb_ready: bool
    arm_action_hint: str  # "ready", "enable", "recover", "blocked"
    go2_lines: List[str] = field(default_factory=list)
    arm_lines: List[str] = field(default_factory=list)
    camera_lines: List[str] = field(default_factory=list)
    summary_line: str = ""


def load_arm_limits_deg(urdf_path: Path = DEFAULT_ARM_LIMITS_URDF) -> np.ndarray:
    """Load standard PiPER joint limits in degrees, shape (6, 2)."""
    return np.rad2deg(arm_limits_from_urdf(urdf_path))


def _is_fresh(now: float, stamp: float, timeout_s: float) -> Tuple[bool, float]:
    if not math.isfinite(stamp):
        return False, float("inf")
    age = float(now) - float(stamp)
    return (0.0 <= age <= float(timeout_s)), age


def evaluate_preflight(
    snap: PreflightSnapshot,
    cfg: Optional[PreflightConfig] = None,
    arm_limits_deg: Optional[np.ndarray] = None,
) -> PreflightReport:
    """Pure-Python evaluation of Go2 + PiPER + Camera readiness (no ROS / CAN / hardware)."""
    cfg = cfg if cfg is not None else PreflightConfig()
    limits_deg = load_arm_limits_deg() if arm_limits_deg is None else np.asarray(arm_limits_deg, dtype=float)

    # ===== 1. Go2 底盘检查 =====
    go2_lines = []  # type: List[str]
    go2_ok = True
    low_fresh, low_age = _is_fresh(snap.now, snap.lowstate_stamp, cfg.go2_timeout_s)
    if not low_fresh:
        go2_ok = False
        go2_lines.append("  [异常] 未收到 /lowstate 反馈（请检查 Go2 电源、网线及 GMM_INTERFACE 网卡）")
    else:
        go2_lines.append("  [正常] /lowstate 在线（约 %.0f Hz，延迟 %.0f ms）" % (snap.lowstate_hz, low_age * 1000.0))

        # 遥控器检查
        rem_fresh, _ = _is_fresh(snap.now, snap.remote_stamp, cfg.go2_timeout_s)
        if snap.remote_error or not rem_fresh or snap.remote_axes is None:
            go2_ok = False
            reason = snap.remote_error or "未收到有效遥控器数据"
            go2_lines.append("  [异常] 遥控器不可用：%s（请开启并配对遥控器）" % reason)
        else:
            axes = vector(snap.remote_axes, 3)
            if snap.remote_keys & (L2 | R2):
                go2_ok = False
                go2_lines.append("  [异常] 检测到急停键 L2/R2 被按下，请松开后再启动")
            elif not neutral(axes):
                go2_ok = False
                go2_lines.append(
                    "  [异常] 遥控器摇杆未回中（lx=%.2f, ly=%.2f, rx=%.2f），请将摇杆回中"
                    % (axes[0], axes[1], axes[2])
                )
            else:
                go2_lines.append("  [正常] 遥控器在线、摇杆回中、未按急停")

        # IMU 倾角检查
        if snap.imu_quat_wxyz is None:
            go2_ok = False
            go2_lines.append("  [异常] 缺少 IMU 姿态四元数")
        else:
            try:
                roll, pitch = roll_pitch_from_wxyz(snap.imu_quat_wxyz)
                roll_deg, pitch_deg = math.degrees(roll), math.degrees(pitch)
                if abs(roll_deg) >= cfg.max_tilt_deg or abs(pitch_deg) >= cfg.max_tilt_deg:
                    go2_ok = False
                    go2_lines.append(
                        "  [异常] 机身倾角过大（roll=%.1f°, pitch=%.1f°，上限 %.0f°），请放平机身"
                        % (roll_deg, pitch_deg, cfg.max_tilt_deg)
                    )
                else:
                    go2_lines.append("  [正常] 机身姿态平稳（roll=%+.1f°, pitch=%+.1f°）" % (roll_deg, pitch_deg))
            except ValueError as exc:
                go2_ok = False
                go2_lines.append("  [异常] IMU 姿态无效：%s" % exc)

        # 12 腿关节角度检查
        if snap.leg_q_unitree is None or len(snap.leg_q_unitree) < 12:
            go2_ok = False
            go2_lines.append("  [异常] 缺少 12 路腿部电机角度反馈")
        else:
            try:
                leg_q = vector(snap.leg_q_unitree[:12], 12)
                bad_legs = []
                for idx in range(12):
                    lo, hi = GO2_LEG_BOUNDS_RAD[idx]
                    if not (lo <= float(leg_q[idx]) <= hi):
                        bad_legs.append("M%d=%.2f" % (idx, float(leg_q[idx])))
                if bad_legs:
                    go2_ok = False
                    go2_lines.append("  [异常] 腿关节角度超常规安全范围：%s" % ", ".join(bad_legs))
                else:
                    go2_lines.append("  [正常] 12 路腿关节角度均在安全范围内")
            except ValueError as exc:
                go2_ok = False
                go2_lines.append("  [异常] 腿关节反馈含无效值：%s" % exc)

        # 足端力展示（参考）
        if snap.foot_force_unitree is not None and len(snap.foot_force_unitree) >= 4:
            try:
                ff = vector(snap.foot_force_unitree[:4], 4)[list(UNITREE_TO_POLICY_FEET)]
                go2_lines.append(
                    "  [信息] 足端力 (FL/FR/RL/RR)：[%.0f, %.0f, %.0f, %.0f]"
                    % (ff[0], ff[1], ff[2], ff[3])
                )
            except ValueError:
                pass

    # ===== 2. PiPER 机械臂检查 =====
    arm_lines = []  # type: List[str]
    arm_ok = True
    arm_action_hint = "ready"

    fb_fresh, _ = _is_fresh(snap.now, snap.arm_feedback_stamp, cfg.arm_timeout_s)
    st_fresh, _ = _is_fresh(snap.now, snap.arm_status_stamp, cfg.arm_timeout_s)

    if not st_fresh or snap.arm_status is None:
        arm_ok = False
        arm_action_hint = "blocked"
        arm_lines.append("  [异常] 未收到机械臂执行节点状态（请先在终端 1 启动 arm/run_executor.py --can can0）")
    else:
        ready = bool(snap.arm_status.get("ready", False))
        phase = str(snap.arm_status.get("phase", "unknown"))
        err_txt = str(snap.arm_status.get("error", "") or "").strip()

        # 关节角度与越界检查
        max_over_deg = 0.0
        over_details = []  # type: List[str]
        if not fb_fresh or snap.arm_q_rad is None or snap.arm_feedback_error:
            arm_ok = False
            arm_action_hint = "blocked"
            arm_lines.append(
                "  [异常] 机械臂关节反馈缺失或无效：%s（请检查 can0 线缆与机械臂供电）"
                % (snap.arm_feedback_error or "超时")
            )
        else:
            q_deg = np.rad2deg(vector(snap.arm_q_rad, 6))
            for i in range(6):
                lo_d, hi_d = float(limits_deg[i, 0]), float(limits_deg[i, 1])
                val = float(q_deg[i])
                over = max(0.0, lo_d - val, val - hi_d)
                if over > cfg.arm_range_tol_deg:
                    over_details.append("J%d=%.1f°(越界 %.1f°)" % (i + 1, val, over))
                max_over_deg = max(max_over_deg, over)

            arm_lines.append(
                "  [信息] 六轴角度(度)：[%s]"
                % ", ".join("J%d=%+.1f" % (i + 1, q_deg[i]) for i in range(6))
            )
            home_err_deg = float(np.max(np.abs(q_deg - np.rad2deg(HOME_ARM))))
            if home_err_deg <= 8.5:
                arm_lines.append("  [正常] 已位于技能收臂位 HOME_ARM 附近（最大差 %.1f°）" % home_err_deg)
            else:
                arm_lines.append(
                    "  [信息] 距技能收臂位 HOME_ARM 最大差 %.1f°（启动技能按 L1 后将自动平滑收臂）"
                    % home_err_deg
                )

        # 状态机与越界分级诊断
        if phase == "fault":
            arm_ok = False
            arm_action_hint = "blocked"
            arm_lines.append("  [异常] 机械臂执行节点处于故障锁定态（fault）：%s；需重启 arm/run_executor.py" % (err_txt or "未知故障"))
        elif max_over_deg > cfg.arm_recovery_max_deg:
            arm_ok = False
            arm_action_hint = "blocked"
            arm_lines.append(
                "  [异常] 机械臂严重越界（> %.0f°）：%s；禁止自动恢复，请人工核对姿态与零位！"
                % (cfg.arm_recovery_max_deg, "、".join(over_details))
            )
        elif max_over_deg > cfg.arm_range_tol_deg and not ready:
            arm_ok = False
            arm_action_hint = "recover"
            arm_lines.append(
                "  [待处理] 检测到机械臂轻微越界（<= %.0f°）：%s → 请按 [R] 低速恢复并接管"
                % (cfg.arm_recovery_max_deg, "、".join(over_details))
            )
        elif not ready:
            arm_ok = False
            arm_action_hint = "enable"
            if phase in ("reset_pending", "resetting", "enabling", "activating", "recovering"):
                arm_lines.append("  [进行中] 机械臂正在执行接管/恢复（阶段=%s），请稍候..." % phase)
            else:
                arm_lines.append("  [待处理] 机械臂尚未使能/接管（阶段=%s）→ 确认空间安全后按 [Enter] 接管当前位置" % phase)
        else:
            arm_lines.append("  [正常] 机械臂已接管并保持（ready=true，阶段=%s）" % phase)
            if err_txt:
                arm_lines.append("  [提示] 最近消息：%s" % err_txt)

        # 检查是否存在冲突发布者（如忘记关闭的键盘节点）
        if snap.arm_traj_publishers > 0:
            arm_ok = False
            if arm_action_hint == "ready":
                arm_action_hint = "blocked"
            arm_lines.append(
                "  [异常] 检测到 %d 个其他节点正在发布 %s（如键盘程序），启动技能前请先关闭以避免冲突！"
                % (snap.arm_traj_publishers, ARM_TRAJECTORY_TOPIC)
            )

    # ===== 3. 前向深度相机检查（不阻断 nav，仅影响 climb）=====
    camera_lines = []  # type: List[str]
    camera_ok = False
    depth_fresh, depth_age = _is_fresh(snap.now, snap.depth_stamp, cfg.depth_timeout_s)
    if not depth_fresh or snap.depth_58x87 is None:
        if snap.depth_error:
            camera_lines.append("  [未就绪] 前向深度图消息无效：%s" % snap.depth_error)
        else:
            camera_lines.append(
                "  [未检测到] 暂未收到前向深度相机话题 /forward_depth_image"
                "（不影响 nav 平地导航；若需跑 climb 爬楼梯，请先启动 camera/depth_camera_node.py）"
            )
    else:
        d = np.asarray(snap.depth_58x87, dtype=np.float32)
        if d.shape != (58, 87) or not np.isfinite(d).all():
            camera_lines.append("  [异常] 深度图尺寸或数值异常：%s" % (d.shape,))
        else:
            d_min_m = float((np.min(d) + 0.5) * cfg.depth_max_distance_m)
            d_max_m = float((np.max(d) + 0.5) * cfg.depth_max_distance_m)
            d_std = float(np.std(d))
            camera_ok = True
            camera_lines.append(
                "  [正常] /forward_depth_image 在线（58x87，约 %.1f Hz，延迟 %.0f ms，等效距离 %.2f ~ %.2f m）"
                % (snap.depth_hz, depth_age * 1000.0, d_min_m, d_max_m)
            )
            if d_std < 1e-4:
                camera_lines.append("  [提示] 当前画面几乎完全平坦/纯色（std=%.4f），请确认镜头盖已取下或未紧贴遮挡" % d_std)
            else:
                camera_lines.append("  [提示] 可按 [S] 保存一帧深度预览图，核对相机是否正装（下方近、上方远）")

    # ===== 4. 综合就绪结论 =====
    nav_ready = bool(go2_ok and arm_ok)
    climb_ready = bool(nav_ready and camera_ok)
    if climb_ready:
        summary = "✅ 全部就绪：可启动 nav（平地导航）或 climb（视觉爬楼梯）！"
    elif nav_ready:
        summary = "✅ 可运行 nav（平地导航）｜ ⚠️ 未检测到有效前向深度相机，暂不可运行 climb（视觉爬楼梯）"
    else:
        if arm_action_hint == "enable":
            summary = "⛔ 暂不可启动：请先按 [Enter] 接管机械臂（并确保上方 Go2 检查项全为正常）"
        elif arm_action_hint == "recover":
            summary = "⛔ 暂不可启动：机械臂轻微越界，请先按 [R] 执行 5° 内低速恢复"
        else:
            summary = "⛔ 暂不可启动：请先处理上方标记为 [异常] 的检查项"

    return PreflightReport(
        go2_ok=go2_ok,
        arm_ok=arm_ok,
        camera_ok=camera_ok,
        nav_ready=nav_ready,
        climb_ready=climb_ready,
        arm_action_hint=arm_action_hint,
        go2_lines=go2_lines,
        arm_lines=arm_lines,
        camera_lines=camera_lines,
        summary_line=summary,
    )


def render_depth_ascii(depth_58x87: np.ndarray, rows: int = 8, cols: int = 29) -> List[str]:
    """Render a compact ASCII preview of normalized (58, 87) depth (near='@', far=' ')."""
    arr = np.asarray(depth_58x87, dtype=np.float32)
    if arr.shape != (58, 87):
        raise ValueError("Expected (58, 87) depth array, got %s" % (arr.shape,))
    # Near (-0.5) -> dense char '@', Far (+0.5) -> light char '.'
    palette = "@#%*+=-:."
    ys = np.linspace(0, 57, rows).astype(int)
    xs = np.linspace(0, 86, cols).astype(int)
    sub = np.clip(arr[np.ix_(ys, xs)] + 0.5, 0.0, 1.0)
    idx = np.clip((sub * (len(palette) - 1)).astype(int), 0, len(palette) - 1)
    lines = ["  深度预览（近=@  远=.；正常正装应下方偏近、上方偏远）："]
    for r in range(rows):
        lines.append("    |" + "".join(palette[c] for c in idx[r]) + "|")
    return lines


def save_depth_preview_pgm(
    depth_58x87: np.ndarray,
    out_dir: Path = DEFAULT_PREVIEW_DIR,
    stamp_str: Optional[str] = None,
) -> Tuple[Path, Path]:
    """Save normalized (58, 87) depth as a binary grayscale PGM image + raw .npy (zero OpenCV/PIL)."""
    arr = np.asarray(depth_58x87, dtype=np.float32)
    if arr.shape != (58, 87) or not np.isfinite(arr).all():
        raise ValueError("Expected finite (58, 87) depth array")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = stamp_str or time.strftime("%Y%m%d_%H%M%S")
    pgm_path = out_dir / ("depth_preview_%s.pgm" % tag)
    npy_path = out_dir / ("depth_preview_%s.npy" % tag)

    # Upscale 4x nearest-neighbor (232x348) so it is comfortable to inspect in any image viewer.
    u8 = np.clip((arr + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
    big = np.repeat(np.repeat(u8, 4, axis=0), 4, axis=1)
    h, w = big.shape
    header = ("P5\n%d %d\n255\n" % (w, h)).encode("ascii")
    pgm_path.write_bytes(header + big.tobytes())
    np.save(str(npy_path), arr)
    return pgm_path, npy_path


def render_preflight_screen(report: PreflightReport, snap: PreflightSnapshot) -> str:
    """Format the full Chinese preflight dashboard for terminal display."""
    lines = [
        "======================================================================",
        "  Go2 + PiPER 起飞前统一状态体检（只读零 CAN，不发布机械臂轨迹）",
        "======================================================================",
        "[1] Go2 机械狗底盘：",
    ]
    lines.extend(report.go2_lines)
    lines.append("")
    lines.append("[2] PiPER 机械臂（由 arm/run_executor.py 独占 CAN）：")
    lines.extend(report.arm_lines)
    lines.append("")
    lines.append("[3] 前向深度相机（可选，climb 爬楼梯必需）：")
    lines.extend(report.camera_lines)
    if report.camera_ok and snap.depth_58x87 is not None:
        lines.extend(render_depth_ascii(snap.depth_58x87))
    lines.append("----------------------------------------------------------------------")
    lines.append("结论：" + report.summary_line)
    if snap.notice:
        lines.append("操作提示：" + snap.notice)
    lines.append("----------------------------------------------------------------------")
    lines.append("按键：[Enter] 接管机械臂  [R] 5°内越界恢复  [P] 取消/保持  [S] 保存深度图  [Q] 退出")
    return "\n".join(lines)


def _estimate_hz(stamps: deque) -> float:
    if len(stamps) < 2:
        return 0.0
    dt = float(stamps[-1] - stamps[0])
    if dt <= 1e-6:
        return 0.0
    return float(len(stamps) - 1) / dt


def _create_preflight_node_class():
    import rclpy  # noqa: F401
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float32MultiArray, String
    from std_srvs.srv import Trigger
    from unitree_go.msg import LowState

    class PreflightNode(Node):
        """Read-only ROS 2 preflight monitor + arm enable/recover service trigger."""

        def __init__(self, depth_topic: str = "/forward_depth_image", preview_dir: Path = DEFAULT_PREVIEW_DIR):
            super().__init__("go2_piper_preflight_checker")
            self.depth_topic = str(depth_topic)
            self.preview_dir = Path(preview_dir)
            self.low_stamps = deque(maxlen=60)
            self.depth_stamps = deque(maxlen=20)

            self.lowstate_stamp = -float("inf")
            self.remote_stamp = -float("inf")
            self.remote_keys = 0
            self.remote_axes = None  # type: Optional[np.ndarray]
            self.remote_error = ""
            self.imu_quat_wxyz = None
            self.leg_q_unitree = None
            self.foot_force_unitree = None

            self.arm_feedback_stamp = -float("inf")
            self.arm_q_rad = None  # type: Optional[np.ndarray]
            self.arm_feedback_error = ""
            self.arm_status_stamp = -float("inf")
            self.arm_status = None  # type: Optional[Dict[str, Any]]

            self.depth_stamp = -float("inf")
            self.depth_58x87 = None  # type: Optional[np.ndarray]
            self.depth_error = ""
            self.notice = "实时体检中；如机械臂未接管请按 Enter，轻微越界请按 R，确认完成后按 Q 退出"
            self._inflight = None

            # Strictly subscriptions + arm Trigger service clients; ZERO trajectory publishers!
            self.create_subscription(LowState, "/lowstate", self.on_lowstate, qos_profile_sensor_data)
            self.create_subscription(JointState, ARM_FEEDBACK_TOPIC, self.on_arm_feedback, 1)
            self.create_subscription(String, ARM_STATUS_TOPIC, self.on_arm_status, 1)
            self.create_subscription(Float32MultiArray, self.depth_topic, self.on_depth, 1)

            self.arm_clients = {
                name: self.create_client(Trigger, ARM_SERVICE_PREFIX + "/" + name)
                for name in ("enable", "recover", "hold")
            }

        def on_lowstate(self, msg) -> None:
            now = time.monotonic()
            self.lowstate_stamp = now
            self.low_stamps.append(now)
            try:
                keys, axes = remote(msg.wireless_remote)
                self.remote_keys = keys
                self.remote_axes = axes
                self.remote_stamp = now
                self.remote_error = ""
            except ValueError as exc:
                self.remote_error = str(exc)
                self.remote_axes = None
            imu = getattr(msg, "imu_state", None)
            self.imu_quat_wxyz = None if imu is None else list(getattr(imu, "quaternion", []))
            motors = getattr(msg, "motor_state", None)
            if motors is not None and len(motors) >= 12:
                self.leg_q_unitree = [float(m.q) for m in motors[:12]]
            ff = getattr(msg, "foot_force", None)
            self.foot_force_unitree = None if ff is None else list(ff[:4])

        def on_arm_feedback(self, msg) -> None:
            now = time.monotonic()
            try:
                q, _ = named_arm(msg.name, msg.position, msg.velocity)
                self.arm_q_rad = q
                self.arm_feedback_stamp = now
                self.arm_feedback_error = ""
            except (ValueError, IndexError) as exc:
                self.arm_feedback_error = str(exc)

        def on_arm_status(self, msg) -> None:
            try:
                status = json.loads(msg.data)
                if isinstance(status, dict):
                    self.arm_status = status
                    self.arm_status_stamp = time.monotonic()
            except (ValueError, TypeError):
                pass

        def on_depth(self, msg) -> None:
            now = time.monotonic()
            try:
                layout = getattr(msg, "layout", None)
                dims = getattr(layout, "dim", None) if layout is not None else None
                self.depth_58x87 = parse_depth_multiarray(msg.data, layout_dims=dims)
                self.depth_stamp = now
                self.depth_stamps.append(now)
                self.depth_error = ""
            except (ValueError, TypeError) as exc:
                self.depth_error = str(exc)

        def snapshot(self) -> PreflightSnapshot:
            now = time.monotonic()
            return PreflightSnapshot(
                now=now,
                lowstate_stamp=self.lowstate_stamp,
                lowstate_hz=_estimate_hz(self.low_stamps),
                remote_stamp=self.remote_stamp,
                remote_keys=self.remote_keys,
                remote_axes=self.remote_axes,
                remote_error=self.remote_error,
                imu_quat_wxyz=self.imu_quat_wxyz,
                leg_q_unitree=self.leg_q_unitree,
                foot_force_unitree=self.foot_force_unitree,
                arm_feedback_stamp=self.arm_feedback_stamp,
                arm_q_rad=self.arm_q_rad,
                arm_feedback_error=self.arm_feedback_error,
                arm_status_stamp=self.arm_status_stamp,
                arm_status=self.arm_status,
                arm_traj_publishers=int(self.count_publishers(ARM_TRAJECTORY_TOPIC)),
                depth_stamp=self.depth_stamp,
                depth_hz=_estimate_hz(self.depth_stamps),
                depth_58x87=self.depth_58x87,
                depth_error=self.depth_error,
                notice=self.notice,
            )

        def call_arm_service(self, op_name: str) -> None:
            client = self.arm_clients[op_name]
            if not client.service_is_ready():
                self.notice = "机械臂服务 %s 不可用，请确认 arm/run_executor.py 已启动" % op_name
                return
            if self._inflight is not None and not self._inflight.done():
                self.notice = "上一机械臂服务请求尚未返回，请稍候"
                return
            self.notice = "已发送机械臂请求：%s ..." % op_name
            fut = client.call_async(Trigger.Request())
            self._inflight = fut

            def _on_done(done_fut):
                try:
                    res = done_fut.result()
                    if res is None:
                        self.notice = "机械臂服务 %s 无响应" % op_name
                    else:
                        prefix = "成功" if res.success else "被拒绝"
                        self.notice = "机械臂 %s %s：%s" % (op_name, prefix, res.message)
                except Exception as exc:
                    self.notice = "机械臂 %s 调用异常：%s" % (op_name, exc)

            fut.add_done_callback(_on_done)

        def handle_key(self, ch: str) -> bool:
            """Process one key press; returns True if the user requested exit."""
            if ch in ("q", "Q", "\x03"):
                return True
            if ch in ("\n", "\r"):
                self.call_arm_service("enable")
            elif ch in ("r", "R"):
                self.call_arm_service("recover")
            elif ch in ("p", "P"):
                self.call_arm_service("hold")
            elif ch in ("s", "S"):
                if self.depth_58x87 is None:
                    self.notice = "暂无可保存的前向深度图（未检测到相机节点）"
                else:
                    pgm_path, _ = save_depth_preview_pgm(self.depth_58x87, self.preview_dir)
                    self.notice = "已保存深度预览图：%s" % pgm_path
            return False

    return PreflightNode


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="", help="可选：覆盖 Go2 DDS 网卡（默认沿用 env.sh）")
    parser.add_argument("--depth-topic", default="/forward_depth_image", help="前向深度话题名")
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR, help="按 S 保存深度预览图的目录")
    parser.add_argument("--once", action="store_true", help="非交互模式：采样并打印一次体检报告后退出")
    parser.add_argument("--wait-s", type=float, default=1.5, help="--once 模式采样时长（秒）")
    parser.add_argument("--save-preview", action="store_true", help="--once 模式下若检测到相机则同时保存一帧预览图")
    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.interface:
        os.environ["ROS_LOCALHOST_ONLY"] = "0"
        os.environ["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
        os.environ["CYCLONEDDS_URI"] = (
            '<CycloneDDS><Domain><General><Interfaces>'
            '<NetworkInterface name="%s"/></Interfaces></General></Domain></CycloneDDS>' % args.interface
        )

    import rclpy

    cfg = PreflightConfig()
    arm_limits_deg = load_arm_limits_deg()
    node_cls = _create_preflight_node_class()
    rclpy.init()
    node = node_cls(depth_topic=args.depth_topic, preview_dir=args.preview_dir)
    exiting = [False]

    def _stop(signum, frame):
        exiting[0] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    try:
        if args.once or not sys.stdin.isatty():
            deadline = time.monotonic() + max(0.2, float(args.wait_s))
            while rclpy.ok() and not exiting[0] and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
            snap = node.snapshot()
            report = evaluate_preflight(snap, cfg=cfg, arm_limits_deg=arm_limits_deg)
            if args.save_preview and report.camera_ok and snap.depth_58x87 is not None:
                pgm_path, _ = save_depth_preview_pgm(snap.depth_58x87, args.preview_dir)
                snap.notice = "已保存深度预览图：%s" % pgm_path
            print(render_preflight_screen(report, snap), flush=True)
            return 0 if report.nav_ready else 1

        fd = sys.stdin.fileno()
        old_tty = termios.tcgetattr(fd)
        last_draw = 0.0
        try:
            tty.setcbreak(fd)
            while rclpy.ok() and not exiting[0]:
                rclpy.spin_once(node, timeout_sec=0.03)
                while select.select([sys.stdin], [], [], 0.0)[0]:
                    ch = sys.stdin.read(1)
                    if node.handle_key(ch):
                        exiting[0] = True
                        break
                now = time.monotonic()
                if now - last_draw >= 0.2:
                    last_draw = now
                    snap = node.snapshot()
                    report = evaluate_preflight(snap, cfg=cfg, arm_limits_deg=arm_limits_deg)
                    sys.stdout.write("\033[2J\033[H" + render_preflight_screen(report, snap) + "\n")
                    sys.stdout.flush()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
