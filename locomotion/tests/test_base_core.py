import math
import struct
import unittest
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from base_core import *


class Contracts(unittest.TestCase):
    def test_standard_piper_feedback_limits(self):
        root = Path(__file__).resolve().parents[2]
        limits = arm_limits_from_urdf(root/'models/piper_limits.urdf')
        np.testing.assert_allclose(np.rad2deg(limits),
            [[-150,150],[0,180],[-170,0],[-100,100],[-70,70],[-120,120]], atol=1e-4)
        def accepted(degrees):
            q = np.deg2rad(degrees)
            return ((q >= limits[:,0]-.02) & (q <= limits[:,1]+.02)).all()
        self.assertTrue(accepted([0]*6))
        self.assertTrue(accepted([140,90,-165,0,0,0]))
        self.assertFalse(accepted([0,90,-90,0,0,130]))
        self.assertFalse(accepted([0,-4,1.5,0,0,0]))

    def test_policy_pd_bounds(self):
        self.assertEqual(validate_policy_pd(20,1.5), (20.,1.5))
        self.assertEqual(validate_policy_pd(70,0), (70.,0.))
        for kp,kd in [(0,1),(-1,1),(71,1),(20,-.1),(20,7),(float('nan'),1),(20,float('inf'))]:
            with self.assertRaises(ValueError):validate_policy_pd(kp,kd)

    def test_named_feedback(self):
        q,dq=named_arm(ARM_NAMES[::-1],list(range(6)),[0.]*6)
        np.testing.assert_equal(q,list(range(6))[::-1])
        for names,pos,vel in [(ARM_NAMES,[0]*6,[]),(ARM_NAMES,[np.nan]*6,[0]*6),
                              (['joint1']*6,[0]*6,[0]*6)]:
            with self.assertRaises((ValueError,IndexError)): named_arm(names,pos,vel)

    def test_acknowledgements_pause_and_latched_fault(self):
        s=Lifecycle();s.action('rl');self.assertEqual(s.phase,'WAIT')
        # Native Sport stand/lie uses L2+A while WAIT is read-only; stop must not fault WAIT.
        s.action('stop');self.assertEqual(s.phase,'WAIT')
        s.action('prepare',False);self.assertEqual(s.phase,'WAIT')
        for event,phase in [('prepare','RELEASE'),('lowlevel_confirmed','STAND'),
                            ('stand_ready','READY'),('rl','POLICY')]:
            s.action(event);self.assertEqual(s.phase,phase)
        s.action('pause');self.assertTrue(s.paused)
        s.action('rl',False);self.assertTrue(s.paused)
        s.action('rl');self.assertFalse(s.paused)
        s.fault('lost');s.action('prepare');self.assertEqual(s.phase,'FAULT')
        s.action('stop');self.assertEqual(s.phase,'FAULT');self.assertEqual(s.reason,'lost')
        for active_phase in ('RELEASE','STAND','READY','POLICY'):
            t=Lifecycle();t.phase=active_phase;t.action('stop')
            self.assertEqual(t.phase,'FAULT');self.assertEqual(t.reason,'操作者停止')

    def test_remote_and_feedback_timeout(self):
        packet=bytearray(40);packet[:2]=b'\x55\x51'
        struct.pack_into('<H',packet,2,L2|R2|START)
        struct.pack_into('<5f',packet,4,.2,.3,0,0,.4)
        keys,axes=remote(packet);self.assertTrue(keys&L2 and keys&R2 and keys&START)
        np.testing.assert_allclose(axes,[.2,.4,.3])
        with self.assertRaises(ValueError):remote(bytes(40))
        check_feedback(10,[9.95])
        with self.assertRaises(ValueError):check_feedback(10,[9.8])

    def test_roll_pitch_from_wxyz(self):
        r,p=roll_pitch_from_wxyz([1.,0.,0.,0.])
        self.assertAlmostEqual(r,0.0,places=6);self.assertAlmostEqual(p,0.0,places=6)
        ang=math.radians(35.0)
        r,p=roll_pitch_from_wxyz([math.cos(ang/2),math.sin(ang/2),0.,0.])
        self.assertAlmostEqual(r,ang,places=6);self.assertAlmostEqual(p,0.0,places=6)
        r,p=roll_pitch_from_wxyz([math.cos(ang/2),0.,math.sin(ang/2),0.])
        self.assertAlmostEqual(r,0.0,places=6);self.assertAlmostEqual(p,ang,places=6)
        for bad in ([0.,0.,0.,0.],[float('nan'),0.,0.,1.],[1.,0.,0.]):
            with self.assertRaises(ValueError):roll_pitch_from_wxyz(bad)

    def test_sport_restore_guard_five_gates_and_hold_reset(self):
        guard=SportRestoreGuard(hold_seconds=1.5)
        level=[1.,0.,0.,0.]
        tilted=[math.cos(math.radians(35.0)/2),math.sin(math.radians(35.0)/2),0.,0.]
        still=np.zeros(12)
        moving=np.zeros(12);moving[3]=0.6
        zeros=np.zeros(3)

        # Gate 1: must be in FAULT
        ok,status,_=guard.update(1.0,'WAIT',START,zeros,level,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'not_fault')

        # Idle when START not held
        ok,status,_=guard.update(1.0,'FAULT',0,zeros,level,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'idle')

        # Start holding at t=10.0
        ok,status,elapsed=guard.update(10.0,'FAULT',START,zeros,level,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'holding');self.assertAlmostEqual(elapsed,0.0)
        ok,status,elapsed=guard.update(11.0,'FAULT',START,zeros,level,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'holding');self.assertAlmostEqual(elapsed,1.0)

        # Gate 2: L2/R2 or non-neutral sticks cancel hold
        ok,status,_=guard.update(11.2,'FAULT',START|L2,zeros,level,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'stop_pressed');self.assertIsNone(guard.hold_since)
        ok,status,_=guard.update(11.3,'FAULT',START,[0.2,0.,0.],level,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'sticks_not_neutral')

        # Gate 3: tilted body (>30 deg) rejects
        ok,status,_=guard.update(11.4,'FAULT',START,zeros,tilted,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'tilted')

        # Gate 4: moving legs (>=0.5 rad/s) reject
        ok,status,_=guard.update(11.5,'FAULT',START,zeros,level,moving,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'legs_moving')

        # Stale feedback rejects
        ok,status,_=guard.update(11.6,'FAULT',START,zeros,level,still,0.2,0.01)
        self.assertFalse(ok);self.assertEqual(status,'lowstate_stale')
        ok,status,_=guard.update(11.7,'FAULT',START,zeros,level,still,0.01,0.2)
        self.assertFalse(ok);self.assertEqual(status,'remote_stale')

        # Gate 5: continuous 1.5 s hold triggers; releasing midway resets
        ok,status,_=guard.update(20.0,'FAULT',START,zeros,level,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'holding')
        ok,status,_=guard.update(21.4,'FAULT',START,zeros,level,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'holding')
        ok,status,_=guard.update(21.45,'FAULT',0,zeros,level,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'idle');self.assertIsNone(guard.hold_since)
        ok,status,_=guard.update(30.0,'FAULT',START,zeros,level,still,0.01,0.01)
        self.assertFalse(ok);self.assertEqual(status,'holding')
        ok,status,elapsed=guard.update(31.5,'FAULT',START,zeros,level,still,0.01,0.01)
        self.assertTrue(ok);self.assertEqual(status,'triggered');self.assertGreaterEqual(elapsed,1.5)

    def test_original_torque_clip_without_model_gate(self):
        q=np.ones(12)*4;dq=np.ones(12);torque=np.ones(12)*10
        target=clamp_leg_target(np.zeros(12),q,dq,20,1.5,torque)
        np.testing.assert_allclose(target,np.clip(np.zeros(12),q+(-torque+1.5*dq)/20,q+(torque+1.5*dq)/20))
        self.assertTrue((abs(20*(target-q)-1.5*dq)<=torque+1e-10).all())

    def test_joint_and_pd_torque_limits(self):
        q=np.zeros(12);dq=np.ones(12);torque=np.ones(12)*10
        limits=np.tile([-1,1],(12,1))
        target=clamp_leg_target(np.ones(12)*3,q,dq,20,1.5,torque,limits)
        self.assertTrue((abs(20*(target-q)-1.5*dq)<=torque+1e-10).all())
        self.assertTrue((target<=1).all())
        with self.assertRaises(ValueError):
            clamp_leg_target(q,np.ones(12)*4,dq,20,1.5,torque,limits)

    def test_dls2_policy_leg_permutation_roundtrip(self):
        dls2 = np.arange(12, dtype=float)
        pol = legs_dls2_to_policy(dls2)
        np.testing.assert_array_equal(pol, [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11])
        np.testing.assert_array_equal(legs_policy_to_dls2(pol), dls2)
        self.assertEqual([LEG_NAMES[i] for i in DLS2_TO_POLICY], list(POLICY_LEG_NAMES))
        self.assertEqual([POLICY_LEG_NAMES[i] for i in POLICY_TO_DLS2], list(LEG_NAMES))

    def test_standard_policy_adapter_contract_ordering_and_timing(self):
        from policy_adapter import DEFAULT_POLICY_DIR, StandardBasePolicy

        seen = []
        def mock_runner(obs_1x300):
            self.assertEqual(obs_1x300.shape, (1, 300))
            self.assertEqual(obs_1x300.dtype, np.float32)
            seen.append(obs_1x300.copy())
            # Return distinct values per policy index: hip=0.1..0.4, thigh=0.5..0.8, calf=0.9..1.2
            return np.linspace(0.1, 1.2, 12, dtype=np.float32)

        policy = StandardBasePolicy(DEFAULT_POLICY_DIR, runner=mock_runner, prewarm=False)
        self.assertEqual(policy.schema, 'go2-standard-piper-legacy7999-timing-com-height-v5')
        np.testing.assert_allclose(policy.default_joint_pos_leg, np.tile([0.0, 0.9, -1.8], 4))
        np.testing.assert_allclose(policy.arm_observation_reference, np.zeros(6))

        # Step 0: standing command (zero velocity) -> gait clock must be -1
        legs = policy.default_joint_pos_leg + np.arange(12, dtype=float) * 0.01
        vels = np.arange(12, dtype=float) * 0.02
        arm = np.array([0.0, 1.0, -1.2, 0.0, 0.2, 0.0])
        out0 = policy.step(
            linear_b=[0.01, -0.02, 0.03],
            angular_b=[0.04, 0.05, 0.06],
            gravity_b=[0.0, 0.0, -1.0],
            target_cmd_5d=[0.0, 0.0, 0.0, 0.1, -0.02],
            legs_dls2=legs,
            leg_vel_dls2=vels,
            arm_pos=arm,
        )
        frame0 = policy.history[-1]
        np.testing.assert_allclose(frame0[0:3], [0.01, -0.02, 0.03], atol=1e-6)
        np.testing.assert_allclose(frame0[3:6], [0.04, 0.05, 0.06], atol=1e-6)
        np.testing.assert_allclose(frame0[6:9], [0.0, 0.0, -1.0], atol=1e-6)
        # Pitch and height slewed by COMMAND_RATE * 0.02 = [0.006, 0.0008]
        np.testing.assert_allclose(frame0[9:14], [0.0, 0.0, 0.0, 0.006, -0.0008], atol=1e-6)
        # Leg pos error and vel must be in policy order (hips, thighs, calves)
        np.testing.assert_allclose(frame0[14:26], legs_dls2_to_policy(legs - policy.default_joint_pos_leg), atol=1e-6)
        np.testing.assert_allclose(frame0[26:38], legs_dls2_to_policy(vels), atol=1e-6)
        np.testing.assert_allclose(frame0[38:50], np.zeros(12), atol=1e-6)
        np.testing.assert_allclose(frame0[50:54], [-1.0, -1.0, -1.0, -1.0], atol=1e-6)
        np.testing.assert_allclose(frame0[54:60], arm, atol=1e-6)
        # Filtered output at step 0: default + 0.5 * (0.8 * action + 0.2 * 0), converted back to DLS2 order
        raw = np.linspace(0.1, 1.2, 12, dtype=np.float32)
        expected_out0 = legs_policy_to_dls2(policy.default_leg_policy + 0.5 * 0.8 * raw)
        np.testing.assert_allclose(out0, expected_out0, atol=1e-6)

        # Step 1 & 2: moving command exceeds 0.01 norm on step 2 -> gait phase activates
        policy.step([0, 0, 0], [0, 0, 0], [0, 0, -1], [0.3, 0, 0, 0, 0], legs, vels, arm)
        policy.step([0, 0, 0], [0, 0, 0], [0, 0, -1], [0.3, 0, 0, 0, 0], legs, vels, arm)
        frame2 = policy.history[-1]
        expected_phase2 = (np.array([0.0, 0.5, 0.5, 0.0]) + 3 * 1.4 * 0.02) % 1.0
        np.testing.assert_allclose(frame2[50:54], expected_phase2, atol=1e-5)
        np.testing.assert_allclose(frame2[38:50], raw, atol=1e-6)

        # Immediate velocity stop (B pause) zeroes vx/vy/wz immediately while preserving smooth pose slew
        policy.step([0, 0, 0], [0, 0, 0], [0, 0, -1], [0.0, 0.0, 0.0, 0.0, 0.0],
                    legs, vels, arm, stop_velocity=True)
        np.testing.assert_allclose(policy.ramped_cmd[:3], [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(policy.history[-1][50:54], [-1.0, -1.0, -1.0, -1.0], atol=1e-6)

    def test_standard_policy_onnx_inference_smoke(self):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest('onnxruntime not installed')
        from policy_adapter import DEFAULT_POLICY_DIR, StandardBasePolicy

        policy = StandardBasePolicy(DEFAULT_POLICY_DIR, prewarm=True)
        for _ in range(5):
            target = policy.step(
                linear_b=[0.0, 0.0, 0.0],
                angular_b=[0.0, 0.0, 0.0],
                gravity_b=[0.0, 0.0, -1.0],
                target_cmd_5d=[0.0, 0.0, 0.0, 0.0, 0.0],
                legs_dls2=policy.default_joint_pos_leg,
                leg_vel_dls2=np.zeros(12),
                arm_pos=policy.default_arm_pose,
            )
            self.assertEqual(target.shape, (12,))
            self.assertTrue(np.isfinite(target).all())
            self.assertLess(np.max(np.abs(target - policy.default_joint_pos_leg)), 1.5)

    def test_standard_policy_torchscript_inference_smoke(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch not installed')
        from policy_adapter import DEFAULT_POLICY_DIR, StandardBasePolicy

        jit = torch.jit.load(str(DEFAULT_POLICY_DIR / 'policy.pt'), map_location='cpu').eval()
        def torch_runner(obs_1x300):
            with torch.inference_mode():
                return jit(torch.from_numpy(obs_1x300))[0].numpy()

        policy = StandardBasePolicy(DEFAULT_POLICY_DIR, runner=torch_runner, prewarm=True)
        for _ in range(5):
            target = policy.step(
                linear_b=[0.0, 0.0, 0.0],
                angular_b=[0.0, 0.0, 0.0],
                gravity_b=[0.0, 0.0, -1.0],
                target_cmd_5d=[0.0, 0.0, 0.0, 0.0, 0.0],
                legs_dls2=policy.default_joint_pos_leg,
                leg_vel_dls2=np.zeros(12),
                arm_pos=policy.default_arm_pose,
            )
            self.assertEqual(target.shape, (12,))
            self.assertTrue(np.isfinite(target).all())
            # Sanity: standing policy targets stay reasonable near home stance
            self.assertLess(np.max(np.abs(target - policy.default_joint_pos_leg)), 1.5)


if __name__=='__main__':unittest.main()
