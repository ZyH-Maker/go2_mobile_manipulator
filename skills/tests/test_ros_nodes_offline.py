"""Offline ROS 2 node lifecycle tests using lightweight mocked rclpy/message modules.

Exercises:
- ForwardDepthCameraNode (camera/depth_camera_node.py)
- SingleSkillController (skills/skill_controller.py):
    * L1 arm-ready gate, STAND/READY auto arm stow, Y arm-at-home + depth gate
    * B-key ignored in both nav and climb
    * climb fixed speed ignoring sticks, depth timeout -> FAULT + HAL stop + arm hold
    * L2/R2 emergency stop & Start 1.5s Sport restore
- PreflightNode (tools/preflight.py):
    * Zero CAN, zero trajectory publisher
    * Enter -> enable, R -> recover, P -> hold, S -> save preview, Q -> exit
"""
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import time
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "locomotion"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from base_core import B, L1, L2, START, Y  # noqa: E402
from skills.arm_bridge import ARM_FEEDBACK_TOPIC, ARM_STATUS_TOPIC, ARM_TRAJECTORY_TOPIC  # noqa: E402
from skills.skill_base import ARM_NAMES, HOME_ARM, HOME_LEGS_DLS2  # noqa: E402


def _pack_remote(keys: int = 0, lx: float = 0.0, ly: float = 0.0, rx: float = 0.0, ry: float = 0.0) -> bytes:
    buf = bytearray(40)
    buf[0:2] = b"\x55\x51"
    struct.pack_into("<H", buf, 2, keys)
    struct.pack_into("<5f", buf, 4, lx, rx, ry, 0.0, ly)
    return bytes(buf)


class _FakeFuture:
    def __init__(self, result=None, done=True):
        self._result = result
        self._done = done
        self._callbacks = []

    def done(self):
        return self._done

    def result(self):
        return self._result

    def add_done_callback(self, fn):
        self._callbacks.append(fn)
        if self._done:
            fn(self)


class _FakeClient:
    def __init__(self, srv_type, name):
        self.srv_type = srv_type
        self.name = name
        self.ready = True
        self.calls = []
        self.next_response = types.SimpleNamespace(success=True, message="ok")

    def service_is_ready(self):
        return self.ready

    def call_async(self, req):
        self.calls.append(req)
        return _FakeFuture(self.next_response, done=True)


class _FakePublisher:
    def __init__(self, msg_type, topic, qos):
        self.msg_type = msg_type
        self.topic = topic
        self.qos = qos
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class _FakeLogger:
    def __init__(self):
        self.records = []

    def info(self, msg):
        self.records.append(("info", msg))

    def warning(self, msg):
        self.records.append(("warning", msg))

    def error(self, msg):
        self.records.append(("error", msg))


class _FakeClock:
    def now(self):
        ns = time.time_ns()
        return types.SimpleNamespace(
            nanoseconds=ns,
            to_msg=lambda: types.SimpleNamespace(sec=ns // 1000000000, nanosec=ns % 1000000000),
        )


class _FakeNode:
    def __init__(self, name):
        self.node_name = name
        self.subs = {}
        self.pubs = {}
        self.clients = {}
        self.timers = []
        self.logger = _FakeLogger()
        self.pub_counts = {}

    def create_subscription(self, msg_type, topic, cb, qos):
        self.subs[topic] = (msg_type, cb, qos)
        return self.subs[topic]

    def create_publisher(self, msg_type, topic, qos):
        pub = _FakePublisher(msg_type, topic, qos)
        self.pubs[topic] = pub
        return pub

    def create_client(self, srv_type, name):
        client = _FakeClient(srv_type, name)
        self.clients[name] = client
        return client

    def create_timer(self, period, cb):
        self.timers.append((period, cb))
        return (period, cb)

    def count_publishers(self, topic):
        if topic in self.pub_counts:
            return self.pub_counts[topic]
        return 1 if topic in self.pubs else 0

    def get_logger(self):
        return self.logger

    def get_clock(self):
        return _FakeClock()

    def destroy_node(self):
        pass


class _MsgBase:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def _install_fake_ros_modules():
    saved = {}
    mods = {}

    def add_mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        mods[name] = m

    class _Duration:
        def __init__(self):
            self.sec = 0
            self.nanosec = 0

    class _Header:
        def __init__(self):
            self.stamp = _Duration()
            self.frame_id = ""
            self.identity = types.SimpleNamespace(id=0, api_id=0)
            self.status = types.SimpleNamespace(code=0)

    class _MultiArrayDimension:
        def __init__(self, label="", size=0, stride=0):
            self.label = label
            self.size = size
            self.stride = stride

    class _MultiArrayLayout:
        def __init__(self):
            self.dim = []
            self.data_offset = 0

    class _Float32MultiArray(_MsgBase):
        def __init__(self, **kwargs):
            self.layout = _MultiArrayLayout()
            self.data = []
            super().__init__(**kwargs)

    class _Float64MultiArray(_MsgBase):
        def __init__(self, **kwargs):
            self.data = []
            super().__init__(**kwargs)

    class _String(_MsgBase):
        def __init__(self, data=""):
            self.data = data

    class _Bool(_MsgBase):
        def __init__(self, data=False):
            self.data = data

    class _Image(_MsgBase):
        def __init__(self, **kwargs):
            self.header = _Header()
            self.height = 0
            self.width = 0
            self.encoding = ""
            self.is_bigendian = 0
            self.step = 0
            self.data = b""
            super().__init__(**kwargs)

    class _CameraInfo(_MsgBase):
        def __init__(self, **kwargs):
            self.k = [0.0] * 9
            super().__init__(**kwargs)

    class _JointState(_MsgBase):
        def __init__(self, **kwargs):
            self.name = []
            self.position = []
            self.velocity = []
            super().__init__(**kwargs)

    class _JointTrajectoryPoint(_MsgBase):
        def __init__(self):
            self.positions = []
            self.time_from_start = _Duration()

    class _JointTrajectory(_MsgBase):
        def __init__(self):
            self.joint_names = []
            self.points = []

    class _TrajectoryGenerator(_MsgBase):
        def __init__(self):
            self.timestamp = 0.0
            self.joints_position = []
            self.joints_velocity = []
            self.kp = []
            self.kd = []

    class _Request(_MsgBase):
        def __init__(self):
            self.header = _Header()
            self.parameter = ""

    class _Response(_MsgBase):
        def __init__(self, req_id=0, code=0, data='{"name": ""}'):
            self.header = _Header()
            self.header.identity.id = req_id
            self.header.status.code = code
            self.data = data

    class _SetBool:
        class Request:
            def __init__(self):
                self.data = False

    class _Trigger:
        class Request:
            pass

    add_mod("rclpy", ok=lambda: True, init=lambda: None, shutdown=lambda: None, spin_once=lambda *a, **k: None)
    add_mod("rclpy.node", Node=_FakeNode)
    add_mod("rclpy.qos", qos_profile_sensor_data="sensor_data")
    add_mod("std_msgs")
    add_mod(
        "std_msgs.msg",
        Bool=_Bool,
        Float32MultiArray=_Float32MultiArray,
        Float64MultiArray=_Float64MultiArray,
        MultiArrayDimension=_MultiArrayDimension,
        String=_String,
    )
    add_mod("std_srvs")
    add_mod("std_srvs.srv", SetBool=_SetBool, Trigger=_Trigger)
    add_mod("sensor_msgs")
    add_mod("sensor_msgs.msg", CameraInfo=_CameraInfo, Image=_Image, JointState=_JointState)
    add_mod("trajectory_msgs")
    add_mod("trajectory_msgs.msg", JointTrajectory=_JointTrajectory, JointTrajectoryPoint=_JointTrajectoryPoint)
    add_mod("dls2_interface")
    add_mod("dls2_interface.msg", BaseState=_MsgBase, BlindState=_MsgBase, TrajectoryGenerator=_TrajectoryGenerator)
    add_mod("unitree_api")
    add_mod("unitree_api.msg", Request=_Request, Response=_Response)
    add_mod("unitree_go")
    add_mod("unitree_go.msg", LowState=_MsgBase)

    for name, mod in mods.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
    return saved


def _restore_modules(saved):
    for name, prev in saved.items():
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev


class TestOfflineRosNodes(unittest.TestCase):
    def setUp(self):
        self._saved_mods = _install_fake_ros_modules()

    def tearDown(self):
        _restore_modules(self._saved_mods)

    def _feed_controller(self, node, keys=0, lx=0.0, ly=0.0, rx=0.0, arm_q=None, arm_ready=True, depth=None):
        q_arm = HOME_ARM.tolist() if arm_q is None else list(arm_q)
        raw = types.SimpleNamespace(
            wireless_remote=_pack_remote(keys=keys, lx=lx, ly=ly, rx=rx),
            foot_force=[30.0, 30.0, 30.0, 30.0],
            imu_state=types.SimpleNamespace(quaternion=[1.0, 0.0, 0.0, 0.0]),
            motor_state=[types.SimpleNamespace(q=0.0, dq=0.0) for _ in range(12)],
        )
        base = types.SimpleNamespace(
            pose=types.SimpleNamespace(position=[0.0, 0.0, 0.30], orientation=[0.0, 0.0, 0.0, 1.0]),
            velocity=types.SimpleNamespace(linear=[0.0, 0.0, 0.0], angular=[0.0, 0.0, 0.0]),
            stance_status=[True, True, True, True],
        )
        blind = types.SimpleNamespace(
            joints_position=HOME_LEGS_DLS2.tolist(),
            joints_velocity=[0.0] * 12,
        )
        arm = types.SimpleNamespace(name=list(ARM_NAMES), position=q_arm, velocity=[0.0] * 6)

        node.on_low(raw)
        node.receive("base", base)
        node.receive("blind", blind)
        node.on_arm(arm)
        node.on_arm_status(types.SimpleNamespace(data=json.dumps({"ready": arm_ready, "phase": "held" if arm_ready else "monitor", "error": ""})))
        node.on_hal(types.SimpleNamespace(data=node.hal_active))
        if depth is not None and hasattr(node, "on_depth"):
            d_msg = types.SimpleNamespace(data=np.asarray(depth, dtype=np.float32).ravel().tolist(), layout=None)
            node.on_depth(d_msg)

    def test_depth_camera_node_ros_image_pipeline(self):
        from camera.depth_camera_node import _create_node_class
        from camera.depth_pipeline import DepthCameraConfig

        node_cls = _create_node_class()
        node = node_cls(source="ros_image", cfg=DepthCameraConfig())
        img_mm = np.full((60, 106), 1750, dtype=np.uint16)
        msg = types.SimpleNamespace(
            height=60, width=106, encoding="16UC1", step=106 * 2, is_bigendian=0, data=img_mm.tobytes()
        )
        node._on_ros_image(msg)

        pub = node.pubs["/forward_depth_image"]
        self.assertEqual(len(pub.messages), 1)
        self.assertEqual(len(pub.messages[0].data), 58 * 87)
        self.assertEqual(len(node.pubs["/camera/forward_depth"].messages), 1)

    def test_climb_controller_gates_no_b_pause_and_depth_timeout_fault(self):
        from skills.skill_controller import _create_controller_node_class

        node_cls = _create_controller_node_class()
        with tempfile.TemporaryDirectory() as tmpdir:
            node = node_cls(
                skill_name="climb",
                output=Path(tmpdir) / "climb.jsonl",
                climb_speed=0.44,
                depth_timeout_s=0.3,
            )
            # No /skills/select mid-motion switching subscription!
            self.assertNotIn("/skills/select", node.subs)
            self.assertIn("/forward_depth_image", node.subs)

            # Prime edge detector with keys=0
            self._feed_controller(node, keys=0, arm_q=[0.0] * 6, arm_ready=False)
            node.tick()
            self.assertEqual(node.life.phase, "WAIT")

            # L1 rejected while arm_executor is not ready!
            self._feed_controller(node, keys=L1, arm_q=[0.0] * 6, arm_ready=False)
            node.tick()
            self.assertEqual(node.life.phase, "WAIT")

            # Release L1, set arm_ready=True, press L1 -> RELEASE
            self._feed_controller(node, keys=0, arm_q=[0.0] * 6, arm_ready=True)
            node.tick()
            self._feed_controller(node, keys=L1, arm_q=[0.0] * 6, arm_ready=True)
            node.tick()
            self.assertEqual(node.life.phase, "RELEASE")

            # Complete SportMode release + HAL handover -> STAND -> READY
            req1 = node.api_pub.messages[-1]
            node.on_response(sys.modules["unitree_api.msg"].Response(req_id=req1.header.identity.id, code=0, data="{}"))
            self._feed_controller(node, keys=0, arm_q=[0.0] * 6, arm_ready=True)
            node.tick()
            req2 = node.api_pub.messages[-1]
            node.on_response(
                sys.modules["unitree_api.msg"].Response(req_id=req2.header.identity.id, code=0, data='{"name": ""}')
            )
            self._feed_controller(node, keys=0, arm_q=[0.0] * 6, arm_ready=True)
            node.tick()
            node.hal_active = True
            self._feed_controller(node, keys=0, arm_q=[0.0] * 6, arm_ready=True)
            node.tick()
            self.assertEqual(node.life.phase, "STAND")

            # STAND auto-stows arm toward HOME_ARM
            self._feed_controller(node, keys=0, arm_q=[0.0] * 6, arm_ready=True)
            node.tick()
            self.assertGreaterEqual(len(node.arm_traj_pub.messages), 1)
            np.testing.assert_allclose(node.arm_traj_pub.messages[-1].points[0].positions, HOME_ARM)

            # Force transition to READY
            node.life.action("stand_ready")
            self.assertEqual(node.life.phase, "READY")

            # Y rejected while arm is still at zero (not at HOME_ARM)
            depth = np.zeros((58, 87), dtype=np.float32)
            self._feed_controller(node, keys=Y, arm_q=[0.0] * 6, arm_ready=True, depth=depth)
            node.tick()
            self.assertEqual(node.life.phase, "READY")

            # Release Y, move arm to HOME_ARM, press Y -> POLICY!
            self._feed_controller(node, keys=0, arm_q=HOME_ARM, arm_ready=True, depth=depth)
            node.tick()
            self._feed_controller(node, keys=Y, arm_q=HOME_ARM, arm_ready=True, depth=depth)
            node.tick()
            self.assertEqual(node.life.phase, "POLICY")

            # Press B + push stick backward during climb: B ignored, sticks ignored, still POLICY climb!
            self._feed_controller(node, keys=B, lx=0.5, ly=-0.9, rx=0.5, arm_q=HOME_ARM, arm_ready=True, depth=depth)
            node.tick()
            self.assertEqual(node.life.phase, "POLICY")
            self.assertFalse(node.life.paused)

            # Simulate depth timeout (> 0.3s) -> FAULT + HAL stop + PiPER hold
            node.depth_stamp = time.monotonic() - 1.0
            self._feed_controller(node, keys=0, arm_q=HOME_ARM, arm_ready=True, depth=None)
            node.tick()
            self.assertEqual(node.life.phase, "FAULT")
            self.assertTrue(node.fault_hal_stop_sent)
            self.assertTrue(node.fault_arm_hold_sent)
            self.assertEqual(len(node.arm_hold_client.calls), 1)
            node.stream.close()

    def test_nav_controller_ignores_b_and_supports_sport_restore(self):
        from skills.skill_controller import _create_controller_node_class

        node_cls = _create_controller_node_class()
        with tempfile.TemporaryDirectory() as tmpdir:
            node = node_cls(
                skill_name="nav",
                output=Path(tmpdir) / "nav.jsonl",
                restore_hold_s=0.05,
            )
            self.assertNotIn("/skills/select", node.subs)
            self.assertNotIn("/forward_depth_image", node.subs)
            self.assertIn("/skills/nav_goal", node.subs)

            # Put directly in POLICY to test B-key ignored and L2 -> FAULT -> Start restore
            node.hal_active = True
            node.life.phase = "POLICY"
            self._feed_controller(node, keys=0, arm_q=HOME_ARM, arm_ready=True)
            node.tick()
            self._feed_controller(node, keys=B, arm_q=HOME_ARM, arm_ready=True)
            node.tick()
            self.assertEqual(node.life.phase, "POLICY")
            self.assertFalse(node.life.paused)

            # L2 triggers FAULT
            self._feed_controller(node, keys=L2, arm_q=HOME_ARM, arm_ready=True)
            node.tick()
            self.assertEqual(node.life.phase, "FAULT")

            # Hold Start > 0.05s triggers restore_requested
            self._feed_controller(node, keys=START, arm_q=HOME_ARM, arm_ready=True)
            node.tick()
            time.sleep(0.07)
            self._feed_controller(node, keys=START, arm_q=HOME_ARM, arm_ready=True)
            node.tick()
            self.assertTrue(node.restore_requested)
            node.stream.close()

    def test_preflight_node_offline_keys_and_zero_publishers(self):
        from tools.preflight import PreflightConfig, _create_preflight_node_class, evaluate_preflight

        node_cls = _create_preflight_node_class()
        with tempfile.TemporaryDirectory() as tmpdir:
            node = node_cls(preview_dir=Path(tmpdir))
            # Strictly ZERO publishers (never publishes /follower/arm_controller/joint_trajectory!)
            self.assertEqual(len(node.pubs), 0)

            # Feed valid Go2 + un-enabled PiPER + no camera
            raw = types.SimpleNamespace(
                wireless_remote=_pack_remote(keys=0),
                imu_state=types.SimpleNamespace(quaternion=[1.0, 0.0, 0.0, 0.0]),
                motor_state=[
                    types.SimpleNamespace(q=[0.0, 0.9, -1.8][i % 3], dq=0.0) for i in range(12)
                ],
                foot_force=[30.0, 30.0, 30.0, 30.0],
            )
            node.on_lowstate(raw)
            node.on_arm_feedback(types.SimpleNamespace(name=list(ARM_NAMES), position=HOME_ARM.tolist(), velocity=[0.0] * 6))
            node.on_arm_status(types.SimpleNamespace(data=json.dumps({"ready": False, "phase": "monitor", "error": ""})))

            rep1 = evaluate_preflight(node.snapshot(), PreflightConfig())
            self.assertTrue(rep1.go2_ok)
            self.assertFalse(rep1.arm_ok)
            self.assertEqual(rep1.arm_action_hint, "enable")

            # Press Enter -> calls /follower/arm_controller/enable
            self.assertFalse(node.handle_key("\n"))
            self.assertEqual(len(node.arm_clients["enable"].calls), 1)
            # Press R -> calls /follower/arm_controller/recover
            self.assertFalse(node.handle_key("r"))
            self.assertEqual(len(node.arm_clients["recover"].calls), 1)
            # Press P -> calls /follower/arm_controller/hold
            self.assertFalse(node.handle_key("p"))
            self.assertEqual(len(node.arm_clients["hold"].calls), 1)

            # Feed depth frame and press S -> saves PGM preview
            depth = np.linspace(-0.4, 0.4, 58 * 87, dtype=np.float32).reshape(58, 87)
            node.on_depth(types.SimpleNamespace(data=depth.ravel().tolist(), layout=None))
            self.assertFalse(node.handle_key("s"))
            pgms = list(Path(tmpdir).glob("depth_preview_*.pgm"))
            self.assertEqual(len(pgms), 1)

            # Press Q -> requests exit
            self.assertTrue(node.handle_key("q"))


if __name__ == "__main__":
    unittest.main()
