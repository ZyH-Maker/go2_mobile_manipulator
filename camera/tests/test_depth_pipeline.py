"""Offline unit tests for zero-PyTorch forward depth camera pipeline."""
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera.depth_pipeline import (  # noqa: E402
    DEFAULT_MAX_DISTANCE_M,
    DEPTH_OUT_H,
    DEPTH_OUT_W,
    CameraIntrinsics,
    DepthCameraConfig,
    DepthFrameProcessor,
    RealSenseFilterConfig,
    bicubic_resize_aa,
    build_realsense_filters,
    decode_ros_depth_image,
    encode_ros_depth_32fc1,
    ray_scale_from_intrinsics,
)
from camera.depth_camera_node import make_debug_image_msg, make_depth_array_msg  # noqa: E402


class _FakeDim:
    def __init__(self):
        self.label = ""
        self.size = 0
        self.stride = 0


class _FakeLayout:
    def __init__(self):
        self.dim = []
        self.data_offset = 0


class _FakeFloat32MultiArray:
    def __init__(self):
        self.layout = _FakeLayout()
        self.data = []


class _FakeHeader:
    def __init__(self):
        self.stamp = None
        self.frame_id = ""


class _FakeImage:
    def __init__(self):
        self.header = _FakeHeader()
        self.height = 0
        self.width = 0
        self.encoding = ""
        self.is_bigendian = 0
        self.step = 0
        self.data = []


class DepthPipelineTests(unittest.TestCase):
    def test_uint16_realsense_mm_normalization_and_invalid_zero_fill(self):
        cfg = DepthCameraConfig(
            max_distance_m=3.5,
            crop_top=10,
            crop_bottom=20,
            crop_left=16,
            crop_right=16,
            is_zplane=False,
            invalid_zero_to_max=True,
        )
        proc = DepthFrameProcessor(cfg)
        # 1750 mm -> 1.75 m -> normalized = 1.75 / 3.5 - 0.5 = 0.0
        raw = np.full((270, 480), 1750, dtype=np.uint16)
        norm, meters = proc.process(raw)
        self.assertEqual(norm.shape, (DEPTH_OUT_H, DEPTH_OUT_W))
        self.assertEqual(meters.shape, (DEPTH_OUT_H, DEPTH_OUT_W))
        self.assertEqual(norm.dtype, np.float32)
        np.testing.assert_allclose(meters, 1.75, atol=1e-4)
        np.testing.assert_allclose(norm, 0.0, atol=1e-4)

        # Invalid zero pixels in uint16 RealSense frames must map to max_distance_m (not 0m obstacle)
        zeros = np.zeros((270, 480), dtype=np.uint16)
        norm_z, meters_z = proc.process(zeros)
        np.testing.assert_allclose(meters_z, 3.5, atol=1e-4)
        np.testing.assert_allclose(norm_z, 0.5, atol=1e-4)

    def test_zero_crop_does_not_drop_border_pixels(self):
        # Regression check against visual_extreme_parkour.py's [0:-1] off-by-one slice bug
        cfg = DepthCameraConfig(
            crop_top=0,
            crop_bottom=0,
            crop_left=0,
            crop_right=0,
            is_zplane=False,
            invalid_zero_to_max=False,
        )
        proc = DepthFrameProcessor(cfg)
        img = np.linspace(0.5, 3.0, DEPTH_OUT_H * DEPTH_OUT_W, dtype=np.float32).reshape(DEPTH_OUT_H, DEPTH_OUT_W)
        norm, meters = proc.process(img)
        np.testing.assert_allclose(meters, img, atol=1e-6)
        np.testing.assert_allclose(norm, img / DEFAULT_MAX_DISTANCE_M - 0.5, atol=1e-6)

    def test_zplane_to_ray_conversion_and_rotate_180(self):
        intr = CameraIntrinsics(fx=300.0, fy=300.0, cx=200.0, cy=100.0, width=480, height=270)
        scale = ray_scale_from_intrinsics(intr)
        self.assertAlmostEqual(float(scale[100, 200]), 1.0, places=6)
        self.assertGreater(float(scale[0, 0]), 1.0)
        self.assertGreater(float(scale[269, 479]), float(scale[100, 200]))

        cfg_rot = DepthCameraConfig(is_zplane=False, rotate_180=True, invalid_zero_to_max=False)
        proc_rot = DepthFrameProcessor(cfg_rot)
        grad = np.zeros((DEPTH_OUT_H, DEPTH_OUT_W), dtype=np.float32)
        grad[0, 0] = 3.5
        _, meters = proc_rot.process(grad)
        self.assertAlmostEqual(float(meters[-1, -1]), 3.5, places=5)
        self.assertAlmostEqual(float(meters[0, 0]), 0.0, places=5)

    def test_nan_inf_and_clipping_safety(self):
        cfg = DepthCameraConfig(min_distance_m=0.0, max_distance_m=3.5, is_zplane=False, invalid_zero_to_max=False)
        proc = DepthFrameProcessor(cfg)
        img = np.full((60, 106), 1.0, dtype=np.float32)
        img[0, 0] = np.nan
        img[0, 1] = np.inf
        img[0, 2] = -np.inf
        img[10, 10] = 99.0
        norm, meters = proc.process(img)
        self.assertTrue(np.isfinite(norm).all())
        self.assertTrue(np.isfinite(meters).all())
        self.assertGreaterEqual(float(np.min(norm)), -0.5 - 1e-6)
        self.assertLessEqual(float(np.max(norm)), 0.5 + 1e-6)

    def test_invalid_configs_and_crop_rejected(self):
        with self.assertRaises(ValueError):
            DepthCameraConfig(min_distance_m=3.5, max_distance_m=3.5).validate()
        with self.assertRaises(ValueError):
            DepthCameraConfig(crop_top=-1).validate()
        proc = DepthFrameProcessor(DepthCameraConfig(crop_top=30, crop_bottom=30, is_zplane=False))
        with self.assertRaises(ValueError):
            proc.process(np.ones((60, 106), dtype=np.float32))

    def test_ros_image_decode_encode_roundtrip_and_padding(self):
        # 16UC1 with extra row padding
        arr_u16 = np.arange(12, dtype="<u2").reshape(3, 4) * 100
        padded = b"".join(arr_u16[r].tobytes() + b"\xaa\xbb" for r in range(3))
        decoded, is_u16 = decode_ros_depth_image(padded, 3, 4, "16UC1", step=10, is_bigendian=False)
        self.assertTrue(is_u16)
        np.testing.assert_array_equal(decoded, arr_u16)

        # Big-endian 32FC1
        arr_f32 = np.array([[0.5, 1.25], [2.5, 3.5]], dtype=">f4")
        decoded_f, is_u16_f = decode_ros_depth_image(arr_f32.tobytes(), 2, 2, "32FC1", is_bigendian=True)
        self.assertFalse(is_u16_f)
        np.testing.assert_allclose(decoded_f, arr_f32.astype(np.float32), atol=1e-6)

        # Encode -> decode roundtrip
        raw_bytes, h, w, step = encode_ros_depth_32fc1(decoded_f)
        self.assertEqual((h, w, step), (2, 2, 8))
        roundtrip, is_u16_rt = decode_ros_depth_image(raw_bytes, h, w, "32FC1", step=step)
        self.assertFalse(is_u16_rt)
        np.testing.assert_allclose(roundtrip, decoded_f, atol=1e-6)

        # Unsupported encoding or truncated buffer rejected
        with self.assertRaises(ValueError):
            decode_ros_depth_image(b"\x00" * 16, 2, 2, "rgb8")
        with self.assertRaises(ValueError):
            decode_ros_depth_image(b"\x00" * 4, 2, 2, "32FC1")

    def test_ros_message_builders(self):
        norm = np.zeros((DEPTH_OUT_H, DEPTH_OUT_W), dtype=np.float32)
        arr_msg = make_depth_array_msg(norm, _FakeFloat32MultiArray, _FakeDim)
        self.assertEqual(len(arr_msg.data), DEPTH_OUT_H * DEPTH_OUT_W)
        self.assertEqual([(d.label, d.size, d.stride) for d in arr_msg.layout.dim], [
            ("height", DEPTH_OUT_H, DEPTH_OUT_H * DEPTH_OUT_W),
            ("width", DEPTH_OUT_W, DEPTH_OUT_W),
        ])

        meters = np.full((DEPTH_OUT_H, DEPTH_OUT_W), 1.5, dtype=np.float32)
        img_msg = make_debug_image_msg(meters, "stamp0", "d435i_depth_optical_frame", _FakeImage)
        self.assertEqual((img_msg.height, img_msg.width, img_msg.encoding, img_msg.step), (58, 87, "32FC1", 87 * 4))
        self.assertEqual(img_msg.header.frame_id, "d435i_depth_optical_frame")
        decoded, _ = decode_ros_depth_image(bytes(img_msg.data), img_msg.height, img_msg.width, img_msg.encoding)
        np.testing.assert_allclose(decoded, meters, atol=1e-6)

    def test_realsense_filter_chain_matches_reference(self):
        rs = Mock()
        hole = Mock(name="hole")
        spatial = Mock(name="spatial")
        temporal = Mock(name="temporal")
        rs.hole_filling_filter.return_value = hole
        rs.spatial_filter.return_value = spatial
        rs.temporal_filter.return_value = temporal
        rs.option.filter_magnitude = "mag"
        rs.option.filter_smooth_alpha = "alpha"
        rs.option.filter_smooth_delta = "delta"
        rs.option.holes_fill = "holes"

        filters = build_realsense_filters(rs, RealSenseFilterConfig())
        self.assertEqual(filters, [hole, spatial, temporal])
        spatial.set_option.assert_any_call("mag", 5.0)
        spatial.set_option.assert_any_call("alpha", 0.75)
        spatial.set_option.assert_any_call("delta", 1.0)
        spatial.set_option.assert_any_call("holes", 4.0)
        temporal.set_option.assert_any_call("alpha", 0.75)
        temporal.set_option.assert_any_call("delta", 1.0)

    def test_bicubic_resize_constant_and_symmetry(self):
        const = np.full((120, 212), 2.25, dtype=np.float32)
        out = bicubic_resize_aa(const, DEPTH_OUT_H, DEPTH_OUT_W)
        self.assertEqual(out.shape, (DEPTH_OUT_H, DEPTH_OUT_W))
        np.testing.assert_allclose(out, 2.25, atol=1e-5)

    def test_zero_pytorch_and_zero_can_imports(self):
        code = "\n".join([
            "import sys",
            "for m in ('torch', 'torchvision', 'cv2', 'can', 'piper_sdk', 'rclpy', 'pyrealsense2'):",
            "    sys.modules[m] = None",
            "sys.path.insert(0, %r)" % str(ROOT),
            "import numpy as np",
            "from camera.depth_pipeline import DepthFrameProcessor, DepthCameraConfig",
            "p = DepthFrameProcessor(DepthCameraConfig())",
            "n, m = p.process(np.full((270, 480), 1750, dtype=np.uint16))",
            "assert n.shape == (58, 87) and np.isfinite(n).all()",
        ])
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, "STDOUT:%s\nSTDERR:%s" % (proc.stdout, proc.stderr))


if __name__ == "__main__":
    unittest.main()
