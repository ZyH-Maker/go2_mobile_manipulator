"""Offline unit tests for single-skill leg+arm control, pure-ONNX inference, ArmTrajectoryBridge, and preflight.

Runs completely offline (no ROS 2 runtime, no CAN, no PyTorch).
"""
import ast
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "locomotion"), str(ROOT / "arm"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arm_trajectory import JointTrajectoryPlan, MAX_SPEED_RAD_S  # noqa: E402
from base_core import L2  # noqa: E402
from skills.arm_bridge import ArmBridgeConfig, ArmTrajectoryBridge  # noqa: E402
from skills.climb_skill import (  # noqa: E402
    CLIMB_CMD_VX_MAX,
    CLIMB_CMD_VX_MIN,
    DEFAULT_CLIMB_POLICY_DIR,
    ClimbSkillAdapter,
    ClimbSkillConfig,
    validate_climb_contract,
)
from skills.nav_skill import NavSkillAdapter, PositionGoalController  # noqa: E402
from skills.skill_base import (  # noqa: E402
    ARM_NAMES,
    HOME_ARM,
    HOME_LEGS_DLS2,
    BaseSkill,
    RobotObservation,
    SkillOutput,
    extract_foot_contacts,
)
from skills.skill_controller import parse_depth_multiarray, parse_nav_goal_payload  # noqa: E402
from skills.skill_runner import SingleSkillRunner, SkillRunnerConfig  # noqa: E402
import preflight  # noqa: E402


def _make_obs(
    t: float = 1.0,
    arm_pos: np.ndarray = None,
    depth_58x87: np.ndarray = None,
    depth_stamp: float = -float("inf"),
    base_pos_w: np.ndarray = None,
    yaw: float = 0.0,
) -> RobotObservation:
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return RobotObservation(
        timestamp=t,
        base_pos_w=np.zeros(3) if base_pos_w is None else np.asarray(base_pos_w, dtype=np.float64),
        base_rotation=rot,
        base_lin_vel_b=np.zeros(3),
        base_ang_vel_b=np.zeros(3),
        leg_pos_dls2=HOME_LEGS_DLS2.astype(np.float64).copy(),
        leg_vel_dls2=np.zeros(12),
        arm_pos=HOME_ARM.astype(np.float64).copy() if arm_pos is None else np.asarray(arm_pos, dtype=np.float64),
        arm_vel=np.zeros(6),
        foot_contact=np.array([True, True, True, True], dtype=bool),
        depth_58x87=depth_58x87,
        depth_stamp=depth_stamp,
        dt=0.02,
    )


class _FakeDuration:
    def __init__(self):
        self.sec = 0
        self.nanosec = 0


class _FakeJointTrajectoryPoint:
    def __init__(self):
        self.positions = []
        self.velocities = []
        self.accelerations = []
        self.effort = []
        self.time_from_start = _FakeDuration()


class _FakeJointTrajectory:
    def __init__(self):
        self.joint_names = []
        self.points = []


class _DynamicWaveArmSkill(BaseSkill):
    """Example future dynamic-arm skill proving SingleSkillRunner supports moving PiPER joints."""

    name = "dynamic_wave"
    requires_depth = False
    static_arm_pose = None

    def __init__(self):
        self._step = 0

    def reset(self) -> None:
        self._step = 0

    def step(self, obs: RobotObservation) -> SkillOutput:
        self._step += 1
        arm_target = HOME_ARM.copy()
        arm_target[0] = float(0.25 * math.sin(0.1 * self._step))
        arm_target[4] = float(0.20 + 0.15 * math.cos(0.1 * self._step))
        return SkillOutput(
            leg_target_dls2=HOME_LEGS_DLS2.copy(),
            arm_target_rad=arm_target,
            leg_kp=20.0,
            leg_kd=1.5,
            info={"wave_step": self._step},
        )


class TestSingleSkillArchitecture(unittest.TestCase):
    def test_foot_contact_unitree_to_policy_reordering(self):
        # Unitree order is (FR, FL, RR, RL); policy expects (FL, FR, RL, RR)
        contacts = extract_foot_contacts(lowstate_foot_force=[5.0, 30.0, 25.0, 2.0], threshold=20.0, source="lowstate")
        np.testing.assert_array_equal(contacts, np.array([True, False, False, True], dtype=bool))

        # MUSE stance_status is already (FL, FR, RL, RR)
        stance = extract_foot_contacts(base_stance_status=[True, False, True, False], source="stance_status")
        np.testing.assert_array_equal(stance, np.array([True, False, True, False], dtype=bool))

    def test_arm_bridge_validates_against_real_arm_trajectory_plan(self):
        bridge = ArmTrajectoryBridge(ArmBridgeConfig())
        bridge.update_executor_status({"ready": True, "phase": "held", "error": ""}, now=10.0)
        actual = np.zeros(6, dtype=np.float64)
        cmd = bridge.plan_command(now=10.0, desired_arm_q=HOME_ARM, actual_arm_q=actual, reason="stow_home")
        self.assertIsNotNone(cmd)
        ros_msg = cmd.to_ros_joint_trajectory(_FakeJointTrajectory, _FakeJointTrajectoryPoint)
        plan = JointTrajectoryPlan(ros_msg, actual, 10.0)
        self.assertEqual(len(plan.positions), 2)
        speed = np.max(np.abs(plan.positions[1] - plan.positions[0])) / max(cmd.duration_s, 1e-6)
        self.assertLessEqual(speed, MAX_SPEED_RAD_S + 1e-6)

        # In-flight segment deduplication avoids spamming arm_executor
        self.assertIsNone(bridge.plan_command(now=10.02, desired_arm_q=HOME_ARM, actual_arm_q=actual))

    def test_nav_position_goal_and_stick_release_stop(self):
        pos_ctrl = PositionGoalController()
        pos_ctrl.set_goal(1.5, 0.0, yaw=0.0, frame="world")
        vel, info = pos_ctrl.compute(np.array([0.0, 0.0, 0.3]), 0.0)
        self.assertFalse(info["reached"])
        self.assertGreater(vel[0], 0.1)

        nav = NavSkillAdapter(runner=lambda obs: np.zeros(12, dtype=np.float32), prewarm=False)
        runner = SingleSkillRunner(nav, cfg=SkillRunnerConfig())
        runner.update_arm_status({"ready": True, "phase": "held", "error": ""}, now=1.0)

        # Pushing stick moves; releasing stick stops smoothly (no B-key pause needed)
        res_move = runner.step(_make_obs(t=1.0), remote_axes=np.array([0.0, 0.8, 0.0]))
        self.assertGreater(res_move.info["target_cmd"][0], 0.1)
        res_stop = runner.step(_make_obs(t=1.02), remote_axes=np.zeros(3))
        self.assertAlmostEqual(res_stop.info["target_cmd"][0], 0.0, places=6)
        np.testing.assert_allclose(res_stop.arm_target_rad, HOME_ARM)

    def test_climb_real_onnx_inference_and_parity_with_climb_skill(self):
        manifest = validate_climb_contract(DEFAULT_CLIMB_POLICY_DIR)
        self.assertEqual(manifest["schema"], "go2-standard-piper-visual-stairs-climb-v1")

        adapter = ClimbSkillAdapter(
            policy_dir=DEFAULT_CLIMB_POLICY_DIR,
            cfg=ClimbSkillConfig(cmd_vx=0.45, depth_lag_frames=1),
            prewarm=True,
        )
        rng = np.random.default_rng(7)
        depth = rng.uniform(-0.5, 0.5, size=(58, 87)).astype(np.float32)

        outs = []
        for step_idx in range(7):
            obs = _make_obs(t=1.0 + 0.02 * step_idx, depth_58x87=depth, depth_stamp=1.0 + 0.02 * step_idx)
            out = adapter.step(obs)
            self.assertEqual(out.leg_target_dls2.shape, (12,))
            self.assertTrue(np.isfinite(out.leg_target_dls2).all())
            np.testing.assert_allclose(out.arm_target_rad, HOME_ARM)
            outs.append(out.leg_target_dls2.copy())

        # Cross-check exact numerical parity against training repo's ClimbSkill(backend='onnx') if present
        train_pkg = Path("/workspace/project/go2-piper-RL-Sim2Sim2Real/climb_skill")
        if train_pkg.is_dir():
            if str(train_pkg) not in sys.path:
                sys.path.insert(0, str(train_pkg))
            from climb_skill import ClimbConfig, ClimbSkill, ClimbState
            from base_core import legs_dls2_to_policy, legs_policy_to_dls2

            ref = ClimbSkill(policy_dir=train_pkg / "policy", cfg=ClimbConfig(cmd_vx=0.45, depth_lag_frames=1), backend="onnx")
            ref.reset()
            for step_idx in range(7):
                st = ClimbState(
                    roll=0.0,
                    pitch=0.0,
                    ang_vel_b=np.zeros(3, dtype=np.float32),
                    leg_pos=legs_dls2_to_policy(HOME_LEGS_DLS2).astype(np.float32),
                    leg_vel=np.zeros(12, dtype=np.float32),
                    foot_contact=np.ones(4, dtype=bool),
                )
                ref_leg_pol, _, _ = ref.step(st, depth, depth_is_preprocessed=True)
                ref_leg_dls2 = legs_policy_to_dls2(ref_leg_pol)
                self.assertLess(float(np.max(np.abs(outs[step_idx] - ref_leg_dls2))), 1e-5)

    def test_single_skill_runner_gates_fixed_climb_speed_and_depth_timeout_fault(self):
        climb = ClimbSkillAdapter(
            policy_dir=DEFAULT_CLIMB_POLICY_DIR,
            cfg=ClimbSkillConfig(cmd_vx=0.42, depth_lag_frames=0),
            policy_runner=lambda obs, lat: np.zeros(12, dtype=np.float32),
            depth_runner=lambda d, p, h: (np.zeros((1, 34), dtype=np.float32), h),
            prewarm=False,
        )
        runner = SingleSkillRunner(climb, cfg=SkillRunnerConfig(max_depth_age_s=0.5, require_arm_home_on_start=True))
        depth = np.zeros((58, 87), dtype=np.float32)

        # Gate 1: arm executor not ready blocks both L1 (can_prepare_legs) and Y (can_start_policy)
        ok_prep, _ = runner.can_prepare_legs(now=10.0)
        self.assertFalse(ok_prep)
        ok_start, _ = runner.can_start_policy(now=10.0, obs=_make_obs(t=10.0, depth_58x87=depth, depth_stamp=10.0))
        self.assertFalse(ok_start)

        # Executor ready, but arm far from HOME_ARM -> L1 passes (to allow stow!), Y still blocked!
        runner.update_arm_status({"ready": True, "phase": "held", "error": ""}, now=10.0)
        ok_prep, _ = runner.can_prepare_legs(now=10.0)
        self.assertTrue(ok_prep)
        obs_arm_zero = _make_obs(t=10.0, arm_pos=np.zeros(6), depth_58x87=depth, depth_stamp=10.0)
        ok_start, msg_arm = runner.can_start_policy(now=10.0, obs=obs_arm_zero)
        self.assertFalse(ok_start)
        self.assertIn("技能收臂位", msg_arm)

        # plan_arm_stow produces trajectory toward HOME_ARM
        stow_cmd = runner.plan_arm_stow(now=10.0, actual_arm_q=np.zeros(6))
        self.assertIsNotNone(stow_cmd)
        np.testing.assert_allclose(stow_cmd.positions_rad, HOME_ARM)

        # Arm at HOME_ARM, but missing depth -> Y blocked
        ok_start, msg_depth = runner.can_start_policy(now=10.0, obs=_make_obs(t=10.0))
        self.assertFalse(ok_start)
        self.assertIn("深度", msg_depth)

        # Arm at HOME_ARM + fresh depth -> Y passes!
        obs_ok = _make_obs(t=10.0, depth_58x87=depth, depth_stamp=9.95)
        ok_start, _ = runner.prepare_for_policy(now=10.0, obs=obs_ok)
        self.assertTrue(ok_start)

        # Climb strictly ignores remote sticks (forward, backward, turn) and keeps fixed 0.42 m/s
        for stick in (np.array([0.0, -1.0, 0.0]), np.array([0.5, 1.0, -0.8])):
            res = runner.step(_make_obs(t=10.02, depth_58x87=depth, depth_stamp=10.0), remote_axes=stick)
            self.assertEqual(res.skill_name, "climb")
            self.assertAlmostEqual(res.info["cmd_vx"], 0.42, places=6)

        # Depth timeout (> 0.5s) raises RuntimeError -> triggers FAULT stop (no hidden fallback to nav)
        with self.assertRaises(RuntimeError):
            runner.step(_make_obs(t=11.0, depth_58x87=depth, depth_stamp=10.0), remote_axes=np.zeros(3))

    def test_future_dynamic_arm_skill_works_through_single_skill_runner(self):
        wave = _DynamicWaveArmSkill()
        runner = SingleSkillRunner(wave, cfg=SkillRunnerConfig(require_arm_home_on_start=True))
        runner.update_arm_status({"ready": True, "phase": "held", "error": ""}, now=5.0)
        # Dynamic-arm skill (static_arm_pose=None) is allowed to start from arbitrary valid arm pose
        ok, _ = runner.prepare_for_policy(now=5.0, obs=_make_obs(t=5.0, arm_pos=np.zeros(6)))
        self.assertTrue(ok)
        res = runner.step(_make_obs(t=5.02, arm_pos=HOME_ARM))
        self.assertEqual(res.skill_name, "dynamic_wave")
        self.assertFalse(np.allclose(res.arm_target_rad, HOME_ARM))
        self.assertIsNotNone(res.arm_command)

    def test_payload_parsers(self):
        arr = parse_depth_multiarray(np.zeros(58 * 87, dtype=np.float32))
        self.assertEqual(arr.shape, (58, 87))
        with self.assertRaises(ValueError):
            parse_depth_multiarray(np.ones(58 * 87, dtype=np.float32) * 2.0)

        self.assertEqual(parse_nav_goal_payload([1.0, -2.0]), (1.0, -2.0, None, "world"))
        self.assertEqual(parse_nav_goal_payload([1.0, 2.0, float("nan"), 1.0]), (1.0, 2.0, None, "robot"))
        with self.assertRaises(ValueError):
            parse_nav_goal_payload([1.0])

    def test_preflight_evaluator_all_states_and_preview_export(self):
        # Unitree Go2 motor_state order: FR, FL, RR, RL. Include crouched rear thighs (+4.1 rad) -> valid!
        crouched_legs = [0.0, 1.2, -2.4, 0.0, 1.2, -2.4, 0.0, 4.1, -2.5, 0.0, 4.1, -2.5]
        valid_depth = np.linspace(-0.4, 0.4, 58 * 87, dtype=np.float32).reshape(58, 87)

        def base_snap(**overrides):
            kwargs = dict(
                now=20.0,
                lowstate_stamp=19.98,
                lowstate_hz=500.0,
                remote_stamp=19.98,
                remote_keys=0,
                remote_axes=np.zeros(3),
                imu_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
                leg_q_unitree=crouched_legs,
                foot_force_unitree=[40.0, 42.0, 38.0, 39.0],
                arm_feedback_stamp=19.98,
                arm_q_rad=HOME_ARM.astype(float),
                arm_status_stamp=19.98,
                arm_status={"ready": True, "phase": "held", "error": ""},
                arm_traj_publishers=0,
                depth_stamp=19.92,
                depth_hz=10.0,
                depth_58x87=valid_depth,
            )
            kwargs.update(overrides)
            return preflight.PreflightSnapshot(**kwargs)

        # 1) All green -> both nav and climb ready
        rep_all = preflight.evaluate_preflight(base_snap())
        self.assertTrue(rep_all.go2_ok and rep_all.arm_ok and rep_all.camera_ok)
        self.assertTrue(rep_all.nav_ready and rep_all.climb_ready)
        screen = preflight.render_preflight_screen(rep_all, base_snap())
        self.assertIn("全部就绪", screen)
        self.assertIn("深度预览", screen)

        # 2) Missing camera -> nav STILL ready, climb clearly marked unavailable
        snap_no_cam = base_snap(depth_stamp=-float("inf"), depth_58x87=None, depth_hz=0.0)
        rep_no_cam = preflight.evaluate_preflight(snap_no_cam)
        self.assertTrue(rep_no_cam.nav_ready)
        self.assertFalse(rep_no_cam.climb_ready)
        self.assertFalse(rep_no_cam.camera_ok)
        self.assertIn("可运行 nav", rep_no_cam.summary_line)
        self.assertIn("climb", rep_no_cam.summary_line)

        # 3) Arm un-enabled -> hints Enter
        rep_mon = preflight.evaluate_preflight(base_snap(arm_status={"ready": False, "phase": "monitor", "error": ""}))
        self.assertFalse(rep_mon.arm_ok)
        self.assertFalse(rep_mon.nav_ready)
        self.assertEqual(rep_mon.arm_action_hint, "enable")

        # 4) Arm slightly out of range (J2 = -2.0 deg, 2 deg below 0 deg limit, <= 5 deg) -> hints R
        slight_out = np.deg2rad([0.0, -2.0, -60.0, 0.0, 10.0, 0.0])
        rep_slight = preflight.evaluate_preflight(
            base_snap(arm_q_rad=slight_out, arm_status={"ready": False, "phase": "monitor", "error": ""})
        )
        self.assertFalse(rep_slight.arm_ok)
        self.assertEqual(rep_slight.arm_action_hint, "recover")
        self.assertIn("[R]", rep_slight.summary_line)

        # 5) Arm severely out of range (J2 = -8.0 deg, > 5 deg) -> blocked
        severe_out = np.deg2rad([0.0, -8.0, -60.0, 0.0, 10.0, 0.0])
        rep_severe = preflight.evaluate_preflight(
            base_snap(arm_q_rad=severe_out, arm_status={"ready": False, "phase": "monitor", "error": ""})
        )
        self.assertFalse(rep_severe.arm_ok)
        self.assertEqual(rep_severe.arm_action_hint, "blocked")

        # 6) Conflicting trajectory publisher (leftover keyboard) -> arm blocked
        rep_pub = preflight.evaluate_preflight(base_snap(arm_traj_publishers=1))
        self.assertFalse(rep_pub.arm_ok)
        self.assertFalse(rep_pub.nav_ready)

        # 7) Go2 L2 pressed / tilted / non-neutral stick -> go2_ok=False
        self.assertFalse(preflight.evaluate_preflight(base_snap(remote_keys=L2)).go2_ok)
        self.assertFalse(preflight.evaluate_preflight(base_snap(remote_axes=np.array([0.5, 0.0, 0.0]))).go2_ok)
        tilted_q = [math.cos(math.radians(20.0)), math.sin(math.radians(20.0)), 0.0, 0.0]  # 40 deg roll
        self.assertFalse(preflight.evaluate_preflight(base_snap(imu_quat_wxyz=tilted_q)).go2_ok)

        # 8) Depth PGM + NPY preview export (zero OpenCV/PIL)
        with tempfile.TemporaryDirectory() as tmpdir:
            pgm_path, npy_path = preflight.save_depth_preview_pgm(valid_depth, Path(tmpdir), stamp_str="test")
            self.assertTrue(pgm_path.is_file() and npy_path.is_file())
            raw = pgm_path.read_bytes()
            self.assertTrue(raw.startswith(b"P5\n348 232\n255\n"))
            self.assertEqual(len(raw) - len(b"P5\n348 232\n255\n"), 348 * 232)
            loaded = np.load(str(npy_path))
            np.testing.assert_allclose(loaded, valid_depth)

    def test_python38_syntax_and_zero_forbidden_imports(self):
        checked_files = (
            list((ROOT / "camera").glob("*.py"))
            + list((ROOT / "skills").glob("*.py"))
            + [ROOT / "tools/preflight.py"]
        )
        self.assertGreaterEqual(len(checked_files), 10)
        forbidden = {"torch", "torchvision", "can", "piper_sdk", "cv2", "ros2_numpy"}
        for path in checked_files:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path), feature_version=(3, 8))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden, "%s imports forbidden module %s" % (path, top))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden, "%s imports forbidden module %s" % (path, top))


if __name__ == "__main__":
    unittest.main()
