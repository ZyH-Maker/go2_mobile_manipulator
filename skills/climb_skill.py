"""Real-robot pure-ONNX ClimbSkill adapter (zero PyTorch, explicit GRU hidden state).

Consumes preprocessed (58, 87) float32 depth in [-0.5, 0.5] at 10 Hz + 50 Hz proprioception
and foot contact, outputs 12-DoF DLS2 leg targets + fixed PiPER HOME_ARM = (0, 1.0, -1.2, 0, 0.2, 0).
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from skills.skill_base import (
    ARM_NAMES,
    DEFAULT_LEG_KD,
    DEFAULT_LEG_KP,
    HOME_ARM,
    HOME_LEGS_POLICY,
    POLICY_LEG_NAMES,
    BaseSkill,
    RobotObservation,
    SkillOutput,
    euler_from_rotation,
    legs_dls2_to_policy,
    legs_policy_to_dls2,
    vector,
)
from base_core import validate_policy_pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLIMB_POLICY_DIR = ROOT / "models/policies/go2_piper_climb"

CLIMB_SCHEMA = "go2-standard-piper-visual-stairs-climb-v1"
CLIMB_ACTION_SCALE = 0.25
CLIMB_ACTION_CLIP = 4.8
CLIMB_OBS_CLIP = 100.0
CLIMB_NUM_PROP = 53
CLIMB_NUM_SCAN = 198
CLIMB_NUM_PRIV_EXPLICIT = 9
CLIMB_NUM_PRIV_LATENT = 29
CLIMB_NUM_HIST = 10
CLIMB_NUM_OBS = (
    CLIMB_NUM_PROP
    + CLIMB_NUM_SCAN
    + CLIMB_NUM_PRIV_EXPLICIT
    + CLIMB_NUM_PRIV_LATENT
    + CLIMB_NUM_PROP * CLIMB_NUM_HIST
)  # 819
CLIMB_DEPTH_H = 58
CLIMB_DEPTH_W = 87
CLIMB_DEPTH_LATENT_DIM = 32
CLIMB_DEPTH_OUT_DIM = 34
CLIMB_GRU_HIDDEN_SIZE = 512
CLIMB_CMD_VX_MIN = 0.30
CLIMB_CMD_VX_MAX = 0.60
CLIMB_DEFAULT_CMD_VX = 0.45


def validate_climb_contract(policy_dir: Path) -> Dict[str, Any]:
    """Strictly validate climb_contract.json before loading ONNX sessions."""
    manifest_path = Path(policy_dir) / "climb_contract.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("缺少爬楼策略契约文件：%s" % manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != CLIMB_SCHEMA:
        raise ValueError("爬楼策略 schema 不匹配：%r != %r" % (manifest.get("schema"), CLIMB_SCHEMA))
    joints = manifest.get("joint_order", {})
    if tuple(joints.get("legs", ())) != POLICY_LEG_NAMES:
        raise ValueError("爬楼策略腿部关节顺序与部署适配器不匹配")
    if tuple(joints.get("arms", ())) != tuple(ARM_NAMES):
        raise ValueError("爬楼策略机械臂关节顺序与部署适配器不匹配")
    cam = manifest.get("depth_camera", {})
    if list(cam.get("processed_hw", [])) != [CLIMB_DEPTH_H, CLIMB_DEPTH_W]:
        raise ValueError("爬楼策略深度输入尺寸不匹配：%r" % (cam.get("processed_hw"),))
    ctrl = manifest.get("control", {})
    if abs(float(ctrl.get("action_scale", -1.0)) - CLIMB_ACTION_SCALE) > 1e-6:
        raise ValueError("爬楼策略 action_scale 不匹配")
    if abs(float(ctrl.get("action_clip", -1.0)) - CLIMB_ACTION_CLIP) > 1e-6:
        raise ValueError("爬楼策略 action_clip 不匹配")
    return manifest


@dataclass
class ClimbSkillConfig:
    """Runtime configuration for real-robot visual stair climbing."""

    cmd_vx: float = CLIMB_DEFAULT_CMD_VX
    use_action_delay: bool = True
    depth_update_decimation: int = 5  # 50 Hz / 5 = 10 Hz
    # RealSense + filter + ROS topic already adds ~100 ms natural latency; keep 0 on real robot
    # and set 1 when reproducing zero-latency simulator episodes.
    depth_lag_frames: int = 0
    leg_kp: float = DEFAULT_LEG_KP
    leg_kd: float = DEFAULT_LEG_KD

    def validate(self) -> None:
        if not math.isfinite(self.cmd_vx):
            raise ValueError("ClimbSkillConfig.cmd_vx must be finite")
        if int(self.depth_update_decimation) < 1:
            raise ValueError("depth_update_decimation must be >= 1, got %r" % (self.depth_update_decimation,))
        if int(self.depth_lag_frames) < 0:
            raise ValueError("depth_lag_frames must be >= 0, got %r" % (self.depth_lag_frames,))
        validate_policy_pd(self.leg_kp, self.leg_kd)


class ClimbSkillAdapter(BaseSkill):
    """Pure-ONNX visual stair-climbing skill adapter for UnifiedSkillManager."""

    name = "climb"
    requires_depth = True
    static_arm_pose = HOME_ARM.copy()

    def __init__(
        self,
        policy_dir: Path = DEFAULT_CLIMB_POLICY_DIR,
        cfg: Optional[ClimbSkillConfig] = None,
        policy_runner: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        depth_runner: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
        prewarm: bool = True,
    ):
        self.policy_dir = Path(policy_dir).resolve()
        self.cfg = cfg if cfg is not None else ClimbSkillConfig()
        self.cfg.validate()
        self.manifest = validate_climb_contract(self.policy_dir)
        self.policy_name = self.policy_dir.name
        self.schema = self.manifest["schema"]

        self._policy_sess = None
        self._depth_sess = None
        self._policy_runner = policy_runner
        self._depth_runner = depth_runner

        if policy_runner is None or depth_runner is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1

            if policy_runner is None:
                policy_path = self.policy_dir / "policy.onnx"
                if not policy_path.is_file():
                    raise FileNotFoundError("缺少爬楼策略 ONNX 文件：%s" % policy_path)
                self._policy_sess = ort.InferenceSession(
                    str(policy_path), sess_options=options, providers=["CPUExecutionProvider"]
                )
                p_in = [(i.name, i.shape, i.type) for i in self._policy_sess.get_inputs()]
                p_out = [(o.name, o.shape) for o in self._policy_sess.get_outputs()]
                if p_in != [
                    ("obs", [1, CLIMB_NUM_OBS], "tensor(float)"),
                    ("scandots_latent", [1, CLIMB_DEPTH_LATENT_DIM], "tensor(float)"),
                ]:
                    raise ValueError("爬楼策略 policy.onnx 输入签名不匹配：%s" % (p_in,))
                if p_out != [("actions", [1, 12])]:
                    raise ValueError("爬楼策略 policy.onnx 输出签名不匹配：%s" % (p_out,))
                self._policy_runner = self._run_policy_onnx

            if depth_runner is None:
                depth_path = self.policy_dir / "depth_latest.onnx"
                if not depth_path.is_file():
                    raise FileNotFoundError("缺少爬楼深度编码器 ONNX 文件：%s" % depth_path)
                self._depth_sess = ort.InferenceSession(
                    str(depth_path), sess_options=options, providers=["CPUExecutionProvider"]
                )
                d_in = [(i.name, i.shape, i.type) for i in self._depth_sess.get_inputs()]
                d_out = [(o.name, o.shape) for o in self._depth_sess.get_outputs()]
                if d_in != [
                    ("depth_image", [1, CLIMB_DEPTH_H, CLIMB_DEPTH_W], "tensor(float)"),
                    ("proprioception", [1, CLIMB_NUM_PROP], "tensor(float)"),
                    ("h_in", [1, 1, CLIMB_GRU_HIDDEN_SIZE], "tensor(float)"),
                ]:
                    raise ValueError("爬楼深度编码器 depth_latest.onnx 输入签名不匹配：%s" % (d_in,))
                if d_out != [
                    ("depth_latent_and_yaw", [1, CLIMB_DEPTH_OUT_DIM]),
                    ("h_out", [1, 1, CLIMB_GRU_HIDDEN_SIZE]),
                ]:
                    raise ValueError("爬楼深度编码器 depth_latest.onnx 输出签名不匹配：%s" % (d_out,))
                self._depth_runner = self._run_depth_onnx

        self._dummy_scan = np.zeros(CLIMB_NUM_SCAN, dtype=np.float32)
        self._dummy_priv_explicit = np.zeros(CLIMB_NUM_PRIV_EXPLICIT, dtype=np.float32)
        self._dummy_priv_latent = np.zeros(CLIMB_NUM_PRIV_LATENT, dtype=np.float32)
        self.reset()

        if prewarm:
            d0 = np.zeros((1, CLIMB_DEPTH_H, CLIMB_DEPTH_W), dtype=np.float32)
            p0 = np.zeros((1, CLIMB_NUM_PROP), dtype=np.float32)
            h0 = np.zeros((1, 1, CLIMB_GRU_HIDDEN_SIZE), dtype=np.float32)
            dy, hout = self._depth_runner(d0, p0, h0)
            if dy.shape != (1, CLIMB_DEPTH_OUT_DIM) or hout.shape != (1, 1, CLIMB_GRU_HIDDEN_SIZE):
                raise ValueError("深度编码器预热输出维度异常：%s, %s" % (dy.shape, hout.shape))
            if not (np.isfinite(dy).all() and np.isfinite(hout).all()):
                raise ValueError("深度编码器预热输出含非有限数")
            obs0 = np.zeros((1, CLIMB_NUM_OBS), dtype=np.float32)
            act0 = self._policy_runner(obs0, dy[:, :-2].astype(np.float32))
            if act0.shape != (12,) or not np.isfinite(act0).all():
                raise ValueError("爬楼策略预热输出异常：%s" % (act0.shape,))

    def _run_policy_onnx(self, obs_1x819: np.ndarray, latent_1x32: np.ndarray) -> np.ndarray:
        out = self._policy_sess.run(
            None,
            {
                "obs": obs_1x819.astype(np.float32, copy=False),
                "scandots_latent": latent_1x32.astype(np.float32, copy=False),
            },
        )[0][0]
        return np.asarray(out, dtype=np.float32)

    def _run_depth_onnx(
        self, depth_1x58x87: np.ndarray, prop_1x53: np.ndarray, h_in: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        out, h_out = self._depth_sess.run(
            ["depth_latent_and_yaw", "h_out"],
            {
                "depth_image": depth_1x58x87.astype(np.float32, copy=False),
                "proprioception": prop_1x53.astype(np.float32, copy=False),
                "h_in": h_in.astype(np.float32, copy=False),
            },
        )
        return np.asarray(out, dtype=np.float32), np.asarray(h_out, dtype=np.float32)

    def reset(self) -> None:
        self._step_count = 0
        self._cmd_vx = float(np.clip(self.cfg.cmd_vx, CLIMB_CMD_VX_MIN, CLIMB_CMD_VX_MAX))
        self._obs_history = np.zeros((CLIMB_NUM_HIST, CLIMB_NUM_PROP), dtype=np.float32)
        self._action_history = np.zeros((8, 12), dtype=np.float32)
        self._prev_contact = np.zeros(4, dtype=bool)
        self._has_prev_contact = False
        self._depth_latent = None  # type: Optional[np.ndarray]
        self._depth_h = np.zeros((1, 1, CLIMB_GRU_HIDDEN_SIZE), dtype=np.float32)
        self._yaw_pred = np.zeros(2, dtype=np.float32)
        self._depth_buffer = []  # type: List[np.ndarray]

    def set_speed(self, vx: float) -> float:
        if not np.isfinite(vx):
            raise ValueError("Climb speed vx must be finite")
        self._cmd_vx = float(np.clip(vx, CLIMB_CMD_VX_MIN, CLIMB_CMD_VX_MAX))
        return self._cmd_vx

    def _push_depth(self, depth_58x87: np.ndarray) -> np.ndarray:
        frame = np.asarray(depth_58x87, dtype=np.float32)
        if frame.shape != (CLIMB_DEPTH_H, CLIMB_DEPTH_W) or not np.isfinite(frame).all():
            raise ValueError("Invalid preprocessed depth frame shape=%s" % (frame.shape,))
        frame = np.clip(frame, -0.5, 0.5).copy()
        lag = max(0, int(self.cfg.depth_lag_frames))
        if lag == 0:
            self._depth_buffer = [frame]
            return frame
        if not self._depth_buffer:
            self._depth_buffer = [frame.copy() for _ in range(lag + 1)]
        else:
            self._depth_buffer = self._depth_buffer[1:] + [frame]
        return self._depth_buffer[0]

    def step(self, obs: RobotObservation) -> SkillOutput:
        roll, pitch, _ = euler_from_rotation(obs.base_rotation)
        ang_vel_b = vector(obs.base_ang_vel_b, 3).astype(np.float32)
        leg_q = legs_dls2_to_policy(obs.leg_pos_dls2).astype(np.float32)
        leg_qd = legs_dls2_to_policy(obs.leg_vel_dls2).astype(np.float32)
        cur_contact = np.asarray(obs.foot_contact).reshape(4) > 0.5
        if not self._has_prev_contact:
            self._prev_contact = cur_contact.copy()
            self._has_prev_contact = True
        contact_filt = np.logical_or(cur_contact, self._prev_contact).astype(np.float32) - np.float32(0.5)
        self._prev_contact = cur_contact

        obs_prop = np.concatenate(
            [
                ang_vel_b * np.float32(0.25),
                np.array([roll, pitch], dtype=np.float32),
                np.array([0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, self._cmd_vx], dtype=np.float32),
                np.array([1.0, 0.0], dtype=np.float32),
                leg_q - HOME_LEGS_POLICY,
                leg_qd * np.float32(0.05),
                self._action_history[-1],
                contact_filt,
            ]
        ).astype(np.float32)

        depth_updated = False
        need_depth = (self._step_count % self.cfg.depth_update_decimation == 0) or (self._depth_latent is None)
        if need_depth:
            if obs.depth_58x87 is None:
                raise ValueError("ClimbSkill requires a preprocessed (58, 87) depth frame at 10 Hz")
            d_in = self._push_depth(obs.depth_58x87)
            out, h_out = self._depth_runner(d_in[None, ...], obs_prop[None, ...], self._depth_h)
            if not (np.isfinite(out).all() and np.isfinite(h_out).all()):
                raise ValueError("深度编码器输出包含非有限数")
            self._depth_h = h_out.astype(np.float32, copy=False)
            self._depth_latent = out[:, :-2].astype(np.float32).copy()
            self._yaw_pred = out[0, -2:].astype(np.float32).copy()
            depth_updated = True

        obs_for_policy = obs_prop.copy()
        obs_for_policy[6:8] = np.float32(1.5) * self._yaw_pred
        obs_819 = np.concatenate(
            [
                obs_for_policy,
                self._dummy_scan,
                self._dummy_priv_explicit,
                self._dummy_priv_latent,
                self._obs_history.reshape(-1),
            ]
        )
        obs_819 = np.clip(obs_819, -CLIMB_OBS_CLIP, CLIMB_OBS_CLIP).astype(np.float32)

        raw_action = np.asarray(self._policy_runner(obs_819[None, :], self._depth_latent), dtype=np.float32)
        if raw_action.shape != (12,) or not np.isfinite(raw_action).all():
            raise ValueError("爬楼策略输出维度错误或含非有限数")

        # Update 10-frame history with yaw slots zeroed (exact IsaacLab contract)
        if self._step_count <= 1:
            self._obs_history[:] = obs_prop[None, :]
        else:
            self._obs_history[:-1] = self._obs_history[1:]
            self._obs_history[-1] = obs_prop

        self._action_history[:-1] = self._action_history[1:]
        self._action_history[-1] = raw_action
        applied_raw = (
            self._action_history[-2]
            if (self.cfg.use_action_delay and self._step_count >= 1)
            else self._action_history[-1]
        )
        applied_raw = np.clip(applied_raw, -CLIMB_ACTION_CLIP, CLIMB_ACTION_CLIP)
        leg_target_policy = (applied_raw * np.float32(CLIMB_ACTION_SCALE) + HOME_LEGS_POLICY).astype(np.float32)
        leg_target_dls2 = legs_policy_to_dls2(leg_target_policy).astype(np.float32)

        self._step_count += 1
        return SkillOutput(
            leg_target_dls2=leg_target_dls2,
            arm_target_rad=HOME_ARM.copy(),
            leg_kp=self.cfg.leg_kp,
            leg_kd=self.cfg.leg_kd,
            info={
                "skill": self.name,
                "step": self._step_count,
                "cmd_vx": self._cmd_vx,
                "depth_updated": depth_updated,
                "yaw_pred": self._yaw_pred.tolist(),
            },
        )
