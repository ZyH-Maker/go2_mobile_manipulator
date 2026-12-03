"""ROS 2 Foxy forward depth camera node for Go2 + Standard PiPER visual climbing.

Zero-PyTorch, Python 3.8 compatible. Informed by Extreme-Parkour-Onboard's visual_extreme_parkour.py
RealSense filter chain (hole_filling -> spatial -> temporal) and aligned with climb_skill's
exact (58, 87), max_distance=3.5 m, [-0.5, 0.5] normalization contract.

Supports two input modes:
  1. --source realsense : direct pyrealsense2 pipeline (standalone D435i on Jetson)
  2. --source ros_image : subscribes to sensor_msgs/Image + optional CameraInfo (e.g. realsense2_camera)

Publishes:
  - /forward_depth_image (std_msgs/Float32MultiArray): flattened 58x87 float32 in [-0.5, 0.5]
  - /camera/forward_depth (sensor_msgs/Image, 32FC1): 58x87 processed meters for debugging/RViz
"""
import argparse
import array
import math
import signal
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

CAMERA_DIR = Path(__file__).resolve().parent
ROOT = CAMERA_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera.depth_pipeline import (  # noqa: E402
    DEFAULT_MAX_DISTANCE_M,
    DEFAULT_MIN_DISTANCE_M,
    DEPTH_OUT_H,
    DEPTH_OUT_W,
    CameraIntrinsics,
    DepthCameraConfig,
    DepthFrameProcessor,
    RealSenseFilterConfig,
    build_realsense_filters,
    decode_ros_depth_image,
    encode_ros_depth_32fc1,
)


def make_depth_array_msg(depth_norm: np.ndarray, multiarray_cls, dim_cls):
    """Build a Float32MultiArray message with [height, width] layout metadata."""
    arr = np.asarray(depth_norm, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Expected 2D depth array, got shape %s" % (arr.shape,))
    h, w = arr.shape
    msg = multiarray_cls()
    dim_h = dim_cls()
    dim_h.label = "height"
    dim_h.size = h
    dim_h.stride = h * w
    dim_w = dim_cls()
    dim_w.label = "width"
    dim_w.size = w
    dim_w.stride = w
    msg.layout.dim = [dim_h, dim_w]
    msg.layout.data_offset = 0
    msg.data = arr.reshape(-1).tolist()
    return msg


def make_debug_image_msg(depth_meters: np.ndarray, stamp_msg, frame_id: str, image_cls):
    """Build a 32FC1 sensor_msgs/Image message without ros2_numpy or cv_bridge."""
    raw_bytes, h, w, step = encode_ros_depth_32fc1(depth_meters)
    msg = image_cls()
    msg.header.stamp = stamp_msg
    msg.header.frame_id = frame_id
    msg.height = h
    msg.width = w
    msg.encoding = "32FC1"
    msg.is_bigendian = 0
    msg.step = step
    msg.data = array.array("B", raw_bytes)
    return msg


def _create_node_class():
    import rclpy  # noqa: F401
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import Float32MultiArray, MultiArrayDimension

    class ForwardDepthCameraNode(Node):
        """ROS 2 node publishing preprocessed (58, 87) depth frames for climb_skill."""

        def __init__(
            self,
            source: str = "realsense",
            cfg: Optional[DepthCameraConfig] = None,
            filter_cfg: Optional[RealSenseFilterConfig] = None,
            rs_width: int = 480,
            rs_height: int = 270,
            rs_fps: int = 30,
            serial_no: str = "",
            wait_timeout_ms: int = 150,
            rate_hz: float = 10.0,
            image_topic: str = "/forward_camera/depth/image_rect_raw",
            camera_info_topic: str = "/forward_camera/depth/camera_info",
            forward_depth_topic: str = "/forward_depth_image",
            debug_image_topic: str = "/camera/forward_depth",
            frame_id: str = "d435i_depth_optical_frame",
            publish_debug_image: bool = True,
        ):
            super().__init__("forward_depth_camera")
            if source not in ("realsense", "ros_image"):
                raise ValueError("Unsupported source %r; expected 'realsense' or 'ros_image'" % (source,))
            self.source = source
            self.cfg = cfg if cfg is not None else DepthCameraConfig()
            self.cfg.validate()
            if not math.isfinite(rate_hz) or float(rate_hz) < 0.0:
                raise ValueError("rate_hz must be finite and >= 0, got %r" % (rate_hz,))
            if int(wait_timeout_ms) <= 0:
                raise ValueError("wait_timeout_ms must be positive, got %r" % (wait_timeout_ms,))
            if self.source == "realsense" and (int(rs_width) <= 0 or int(rs_height) <= 0 or int(rs_fps) <= 0):
                raise ValueError(
                    "Invalid RealSense stream profile: %rx%r@%rfps" % (rs_width, rs_height, rs_fps)
                )
            self.filter_cfg = filter_cfg if filter_cfg is not None else RealSenseFilterConfig()
            self.processor = DepthFrameProcessor(self.cfg)
            self.frame_id = frame_id
            self.publish_debug_image = bool(publish_debug_image)
            self.wait_timeout_ms = int(wait_timeout_ms)
            self.min_publish_period = 0.0 if rate_hz <= 0.0 else (1.0 / float(rate_hz))
            self._last_publish_at = -float("inf")
            self._intrinsics = None  # type: Optional[CameraIntrinsics]
            self._rs_pipeline = None
            self._rs_filters = []
            self.frames_read = 0
            self.frames_published = 0

            self.forward_depth_pub = self.create_publisher(Float32MultiArray, forward_depth_topic, 1)
            self.debug_image_pub = (
                self.create_publisher(Image, debug_image_topic, 1) if self.publish_debug_image else None
            )

            if self.source == "realsense":
                self._start_realsense_pipeline(rs_width, rs_height, rs_fps, serial_no)
                # Poll at >= 2x camera FPS (<= 10 ms, matching visual_extreme_parkour.py) so librealsense's
                # FIFO never accumulates stale frames and the temporal filter updates at full sensor rate,
                # while throttling ROS publication to rate_hz.
                poll_period = min(0.01, 0.5 / float(rs_fps))
                self.timer = self.create_timer(poll_period, self._poll_realsense)
                self.get_logger().info(
                    "前向 RealSense 深度节点已启动 (%dx%d@%dfps -> %dx%d, pub=%.1fHz, max=%.2fm, topic=%s)"
                    % (rs_width, rs_height, rs_fps, self.cfg.out_height, self.cfg.out_width,
                       float(rate_hz), self.cfg.max_distance_m, forward_depth_topic)
                )
            else:
                self.create_subscription(Image, image_topic, self._on_ros_image, qos_profile_sensor_data)
                if camera_info_topic:
                    self.create_subscription(
                        CameraInfo, camera_info_topic, self._on_camera_info, qos_profile_sensor_data
                    )
                self.get_logger().info(
                    "ROS 深度转发预处理节点已启动 (sub=%s -> pub=%s, %dx%d, max=%.2fm)"
                    % (image_topic, forward_depth_topic, self.cfg.out_height, self.cfg.out_width,
                       self.cfg.max_distance_m)
                )

        def _start_realsense_pipeline(self, width: int, height: int, fps: int, serial_no: str) -> None:
            import pyrealsense2 as rs

            pipeline = rs.pipeline()
            config = rs.config()
            if serial_no:
                config.enable_device(str(serial_no))
            config.enable_stream(rs.stream.depth, int(width), int(height), rs.format.z16, int(fps))
            profile = pipeline.start(config)
            depth_sensor = profile.get_device().first_depth_sensor()
            if hasattr(depth_sensor, "get_depth_scale"):
                sensor_scale = float(depth_sensor.get_depth_scale())
                if math.isfinite(sensor_scale) and sensor_scale > 0.0:
                    self.cfg.depth_scale = sensor_scale
            if (
                hasattr(depth_sensor, "supports")
                and hasattr(depth_sensor, "set_option")
                and hasattr(rs, "option")
                and hasattr(rs.option, "frames_queue_size")
                and depth_sensor.supports(rs.option.frames_queue_size)
            ):
                depth_sensor.set_option(rs.option.frames_queue_size, 1)
            stream_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()
            intr = stream_profile.get_intrinsics()
            self._intrinsics = CameraIntrinsics(
                fx=float(intr.fx),
                fy=float(intr.fy),
                cx=float(intr.ppx),
                cy=float(intr.ppy),
                width=int(intr.width),
                height=int(intr.height),
            )
            self._rs_filters = build_realsense_filters(rs, self.filter_cfg)
            self._rs_pipeline = pipeline

        def _on_camera_info(self, msg) -> None:
            try:
                self._intrinsics = CameraIntrinsics.from_ros_camera_info(msg)
            except ValueError as exc:
                self.get_logger().warning("忽略无效 CameraInfo：%s" % exc)

        def _publish_processed(self, raw_depth: np.ndarray, is_uint16: bool) -> None:
            depth_norm, depth_meters = self.processor.process(
                raw_depth, is_uint16=is_uint16, intrinsics=self._intrinsics
            )
            arr_msg = make_depth_array_msg(depth_norm, Float32MultiArray, MultiArrayDimension)
            self.forward_depth_pub.publish(arr_msg)
            if self.debug_image_pub is not None:
                stamp = self.get_clock().now().to_msg()
                self.debug_image_pub.publish(
                    make_debug_image_msg(depth_meters, stamp, self.frame_id, Image)
                )
            self.frames_published += 1
            if self.frames_published == 1:
                self.get_logger().info(
                    "已发布首帧前向深度 (%dx%d, min=%.2fm, max=%.2fm)"
                    % (depth_meters.shape[0], depth_meters.shape[1],
                       float(np.min(depth_meters)), float(np.max(depth_meters)))
                )

        def _on_ros_image(self, msg) -> None:
            now = time.monotonic()
            if self.min_publish_period > 0.0 and (now - self._last_publish_at) < self.min_publish_period:
                return
            try:
                img, is_u16 = decode_ros_depth_image(
                    msg.data, msg.height, msg.width, msg.encoding,
                    step=msg.step, is_bigendian=bool(msg.is_bigendian),
                )
                self._publish_processed(img, is_uint16=is_u16)
                self._last_publish_at = time.monotonic()
            except Exception as exc:
                self.get_logger().warning("ROS 深度帧预处理失败：%s" % exc)

        def _poll_realsense(self) -> None:
            if self._rs_pipeline is None:
                return
            try:
                frames = self._rs_pipeline.wait_for_frames(self.wait_timeout_ms)
                depth_frame = frames.get_depth_frame()
                if not depth_frame:
                    self.get_logger().warning("未获取到 RealSense 深度帧")
                    return
                for rs_filter in self._rs_filters:
                    depth_frame = rs_filter.process(depth_frame)
                self.frames_read += 1
                now = time.monotonic()
                if self.min_publish_period > 0.0 and (now - self._last_publish_at) < self.min_publish_period:
                    return
                raw = np.asanyarray(depth_frame.get_data())
                self._publish_processed(raw, is_uint16=(raw.dtype == np.uint16))
                self._last_publish_at = time.monotonic()
            except Exception as exc:
                self.get_logger().warning("RealSense 深度读取失败：%s" % exc)

        def close(self) -> None:
            if self._rs_pipeline is not None:
                try:
                    self._rs_pipeline.stop()
                except Exception:
                    pass
                self._rs_pipeline = None

    return ForwardDepthCameraNode


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["realsense", "ros_image"], default="realsense")
    parser.add_argument("--serial-no", default="", help="指定 RealSense 序列号（多相机时推荐）")
    parser.add_argument("--width", type=int, default=480, help="RealSense 深度流宽度")
    parser.add_argument("--height", type=int, default=270, help="RealSense 深度流高度")
    parser.add_argument("--fps", type=int, default=30, help="RealSense 深度流帧率")
    parser.add_argument("--rate-hz", type=float, default=10.0, help="发布频率（climb_skill 为 10 Hz）")
    parser.add_argument("--min-distance", type=float, default=DEFAULT_MIN_DISTANCE_M)
    parser.add_argument("--max-distance", type=float, default=DEFAULT_MAX_DISTANCE_M)
    parser.add_argument("--crop-top", type=int, default=0)
    parser.add_argument("--crop-bottom", type=int, default=0)
    parser.add_argument("--crop-left", type=int, default=0)
    parser.add_argument("--crop-right", type=int, default=0)
    parser.add_argument("--rotate-180", action="store_true", help="相机倒装时旋转 180°")
    parser.add_argument("--no-zplane-to-ray", action="store_true", help="关闭平面 Z 转欧氏射线距离校正")
    parser.add_argument("--image-topic", default="/forward_camera/depth/image_rect_raw")
    parser.add_argument("--camera-info-topic", default="/forward_camera/depth/camera_info")
    parser.add_argument("--forward-depth-topic", default="/forward_depth_image")
    parser.add_argument("--debug-image-topic", default="/camera/forward_depth")
    parser.add_argument("--no-debug-image", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = DepthCameraConfig(
        out_height=DEPTH_OUT_H,
        out_width=DEPTH_OUT_W,
        min_distance_m=args.min_distance,
        max_distance_m=args.max_distance,
        crop_top=args.crop_top,
        crop_bottom=args.crop_bottom,
        crop_left=args.crop_left,
        crop_right=args.crop_right,
        is_zplane=not args.no_zplane_to_ray,
        rotate_180=args.rotate_180,
    )
    cfg.validate()

    import rclpy

    node_cls = _create_node_class()
    rclpy.init()
    node = node_cls(
        source=args.source,
        cfg=cfg,
        rs_width=args.width,
        rs_height=args.height,
        rs_fps=args.fps,
        serial_no=args.serial_no,
        rate_hz=args.rate_hz,
        image_topic=args.image_topic,
        camera_info_topic=args.camera_info_topic,
        forward_depth_topic=args.forward_depth_topic,
        debug_image_topic=args.debug_image_topic,
        publish_debug_image=not args.no_debug_image,
    )
    exiting = [False]

    def stop(signum, frame):
        exiting[0] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while rclpy.ok() and not exiting[0]:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
