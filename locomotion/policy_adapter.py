"""Hardware deployment adapter for the Go2 + standard PiPER locomotion policy."""
from pathlib import Path
import sys
import numpy as np

from base_core import (
    ARM_NAMES,
    POLICY_LEG_NAMES,
    legs_dls2_to_policy,
    legs_policy_to_dls2,
    validate_command_5d,
    vector,
)

ROOT = Path(__file__).resolve().parents[1]
POLICY_SUBTREE = ROOT / 'third_party/locomotion_policy'
SIM2SIM_DIR = POLICY_SUBTREE / 'sim2sim'
DEFAULT_POLICY_DIR = ROOT / 'models/policies/go2_piper_hip095'
DEFAULT_SCENE_XML = SIM2SIM_DIR / 'assets/scene_flat.xml'

for _path in (str(POLICY_SUBTREE), str(SIM2SIM_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import policy_contract as spec  # noqa: E402


def build_observation_frame(linear_b, angular_b, gravity_b, commands_5d,
                            legs_policy, leg_vel_policy, previous_action, phase, arm_pos):
    """Assemble one 60-element float32 frame matching policy_contract.py."""
    return np.concatenate((
        np.asarray(linear_b, dtype=np.float32),
        np.asarray(angular_b, dtype=np.float32),
        np.asarray(gravity_b, dtype=np.float32),
        np.asarray(commands_5d, dtype=np.float32),
        np.asarray(legs_policy, dtype=np.float32) - np.asarray(spec.HOME_LEGS, dtype=np.float32),
        np.asarray(leg_vel_policy, dtype=np.float32),
        np.asarray(previous_action, dtype=np.float32),
        np.asarray(phase, dtype=np.float32),
        np.asarray(arm_pos, dtype=np.float32) - np.asarray(spec.ARM_OBSERVATION_REFERENCE, dtype=np.float32),
    )).astype(np.float32)


class StandardBasePolicy:
    """Adapter between DLS2/ROS hardware order and the standard-PiPER ONNX policy."""

    GAIT_FREQ_HZ = 1.4

    def __init__(self, policy_dir=DEFAULT_POLICY_DIR, runner=None, prewarm=True):
        self.policy_dir = Path(policy_dir).resolve()
        manifest_path = self.policy_dir / 'policy_contract.json'
        if not manifest_path.is_file():
            raise FileNotFoundError('缺少策略契约文件：%s' % manifest_path)
        self.manifest = spec.validate_manifest(manifest_path)
        if tuple(self.manifest['leg_names']) != POLICY_LEG_NAMES:
            raise ValueError('策略腿关节顺序与部署适配器不匹配')
        if tuple(self.manifest['arm_names']) != tuple(ARM_NAMES):
            raise ValueError('策略机械臂关节顺序与部署适配器不匹配')

        self.policy_name = self.policy_dir.name
        self.schema = self.manifest['schema']
        self.control_dt = float(spec.CONTROL_DT)
        self.rl_freq = 1.0 / self.control_dt
        self.default_leg_policy = np.asarray(spec.HOME_LEGS, dtype=float)
        self.default_joint_pos_leg = legs_policy_to_dls2(self.default_leg_policy)
        self.default_arm_pose = np.asarray(spec.HOME_ARM, dtype=float)
        self.arm_observation_reference = np.asarray(spec.ARM_OBSERVATION_REFERENCE, dtype=float)
        self.command_low = np.asarray(spec.COMMAND_LOW, dtype=float)
        self.command_high = np.asarray(spec.COMMAND_HIGH, dtype=float)
        self.command_rate = np.asarray(spec.COMMAND_RATE, dtype=float)

        self.session = None
        self.input_name = None
        self._runner = runner
        if runner is None:
            import onnxruntime as ort

            onnx_path = self.policy_dir / 'policy.onnx'
            if not onnx_path.is_file():
                raise FileNotFoundError('缺少 ONNX 策略文件：%s' % onnx_path)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(onnx_path),
                sess_options=options,
                providers=['CPUExecutionProvider'],
            )
            inputs = self.session.get_inputs()
            outputs = self.session.get_outputs()
            if len(inputs) != 1 or inputs[0].shape != [1, spec.HISTORY * spec.FRAME_SIZE] or inputs[0].type != 'tensor(float)':
                raise ValueError('期望单输入 float32 (1, %d)，实际为 %s' % (spec.HISTORY * spec.FRAME_SIZE, [(i.shape, i.type) for i in inputs]))
            if len(outputs) != 1 or outputs[0].shape != [1, 12]:
                raise ValueError('期望单输出 (1, 12)，实际为 %s' % [o.shape for o in outputs])
            self.input_name = inputs[0].name
            self._runner = self._run_onnx

        self.reset()
        if prewarm:
            probe = np.zeros((1, spec.HISTORY * spec.FRAME_SIZE), dtype=np.float32)
            out = np.asarray(self._runner(probe), dtype=np.float32)
            if out.shape != (12,) or not np.isfinite(out).all():
                raise ValueError('策略预热输出无效：%s' % (out.shape,))

    def _run_onnx(self, obs_1x300):
        return self.session.run(None, {self.input_name: obs_1x300})[0][0]

    def reset(self):
        """Reset 5-frame history, previous action, ramped command and gait clock."""
        self.history = np.zeros((spec.HISTORY, spec.FRAME_SIZE), dtype=np.float32)
        self.previous_action = np.zeros(12, dtype=np.float32)
        self.ramped_cmd = np.zeros(5, dtype=np.float32)
        # Match LocomotionManipulationEnv._get_observations(): phase advances once before step 0.
        self.phase = ((np.array([0.0, 0.5, 0.5, 0.0], dtype=np.float64)
                       + self.GAIT_FREQ_HZ * self.control_dt) % 1.0).astype(np.float32)

    @property
    def _observation_history(self):
        return self.history

    def step(self, linear_b, angular_b, gravity_b, target_cmd_5d,
             legs_dls2, leg_vel_dls2, arm_pos, dt=None, stop_velocity=False):
        """Run one 50 Hz inference step and return 12 leg joint targets in DLS2 order."""
        step_dt = self.control_dt if dt is None else float(dt)
        if not np.isfinite(step_dt) or step_dt <= 0.0:
            raise ValueError('控制步长 dt 必须为有限正数')

        linear_b = vector(linear_b, 3)
        angular_b = vector(angular_b, 3)
        gravity_b = vector(gravity_b, 3)
        target_cmd = np.clip(validate_command_5d(target_cmd_5d), self.command_low, self.command_high)
        legs_policy = legs_dls2_to_policy(legs_dls2)
        leg_vel_policy = legs_dls2_to_policy(leg_vel_dls2)
        arm_pos = vector(arm_pos, 6)

        max_delta = self.command_rate * step_dt
        next_cmd = self.ramped_cmd.astype(np.float64) + np.clip(
            target_cmd - self.ramped_cmd.astype(np.float64), -max_delta, max_delta
        )
        if stop_velocity:
            next_cmd[:3] = 0.0
        self.ramped_cmd = next_cmd.astype(np.float32)

        clocks = (
            self.phase.copy()
            if float(np.linalg.norm(self.ramped_cmd[:3])) > 0.01
            else np.full(4, -1.0, dtype=np.float32)
        )

        frame = build_observation_frame(
            linear_b, angular_b, gravity_b, self.ramped_cmd,
            legs_policy, leg_vel_policy, self.previous_action, clocks, arm_pos,
        )
        if frame.shape != (spec.FRAME_SIZE,) or not np.isfinite(frame).all():
            raise ValueError('观测帧维度或数值无效')

        self.history[:-1] = self.history[1:]
        self.history[-1] = frame

        raw_action = np.asarray(self._runner(self.history.reshape(1, -1)), dtype=np.float32)
        if raw_action.shape != (12,) or not np.isfinite(raw_action).all():
            raise ValueError('策略输出非有限数或维度错误')
        raw_action = np.clip(raw_action, -spec.ACTION_CLIP, spec.ACTION_CLIP)

        filtered = spec.ACTION_ALPHA * raw_action + (1.0 - spec.ACTION_ALPHA) * self.previous_action
        target_policy = self.default_leg_policy + spec.ACTION_SCALE * filtered
        self.previous_action = raw_action.copy()
        self.phase = ((self.phase.astype(np.float64) + self.GAIT_FREQ_HZ * step_dt) % 1.0).astype(np.float32)
        return legs_policy_to_dls2(target_policy)
