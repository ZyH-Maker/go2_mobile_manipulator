"""Pure-NumPy forward depth preprocessing for Go2 + Standard PiPER visual climbing.

Targets Ubuntu 20.04 / ROS 2 Foxy / Python 3.8 with zero PyTorch, OpenCV, or ros2_numpy
dependencies. Numerically aligned with climb_skill's IsaacLab depth contract:
- Output shape: (58, 87) float32
- Range: [0.0, 3.5] m -> normalized depth / 3.5 - 0.5 in [-0.5, 0.5]
- Antialiased bicubic downsampling (Keys cubic a = -0.5, matching torchvision Resize BICUBIC)
- Optional planar Z-depth -> Euclidean distance_to_camera ray conversion
- RealSense post-processing filter chain aligned with Extreme-Parkour-Onboard
"""
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEPTH_OUT_H = 58
DEPTH_OUT_W = 87
DEFAULT_MIN_DISTANCE_M = 0.0
DEFAULT_MAX_DISTANCE_M = 3.5

# Nominal D435i IsaacLab PinholeCamera intrinsics from climb_contract.json
NOMINAL_FOCAL_MM = 11.041
NOMINAL_H_APERTURE_MM = 20.955
NOMINAL_V_APERTURE_MM = 12.240


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics in pixels for planar-Z to Euclidean ray conversion."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def validate(self) -> None:
        vals = (self.fx, self.fy, self.cx, self.cy)
        if any(not math.isfinite(v) for v in vals) or self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("Invalid camera intrinsics: fx and fy must be finite positive numbers")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Invalid camera dimensions: width and height must be positive")

    def rotated_180(self) -> "CameraIntrinsics":
        self.validate()
        return CameraIntrinsics(
            fx=self.fx,
            fy=self.fy,
            cx=(self.width - 1.0) - self.cx,
            cy=(self.height - 1.0) - self.cy,
            width=self.width,
            height=self.height,
        )

    @classmethod
    def from_ros_camera_info(cls, msg: Any) -> "CameraIntrinsics":
        """Construct from a ROS 2 sensor_msgs/CameraInfo duck-typed message."""
        k = msg.k
        if len(k) < 9:
            raise ValueError("CameraInfo.k must have 9 elements")
        intr = cls(
            fx=float(k[0]),
            fy=float(k[4]),
            cx=float(k[2]),
            cy=float(k[5]),
            width=int(msg.width),
            height=int(msg.height),
        )
        intr.validate()
        return intr


@dataclass
class DepthCameraConfig:
    """Configuration for forward D435i depth preprocessing (aligned with climb_contract.json)."""

    out_height: int = DEPTH_OUT_H
    out_width: int = DEPTH_OUT_W
    min_distance_m: float = DEFAULT_MIN_DISTANCE_M
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M
    crop_top: int = 0
    crop_bottom: int = 0
    crop_left: int = 0
    crop_right: int = 0
    depth_scale: float = 0.001
    invalid_zero_to_max: bool = True
    is_zplane: bool = True
    rotate_180: bool = False

    def validate(self) -> None:
        if self.out_height <= 0 or self.out_width <= 0:
            raise ValueError("out_height and out_width must be positive integers")
        if not (math.isfinite(self.min_distance_m) and math.isfinite(self.max_distance_m)):
            raise ValueError("min_distance_m and max_distance_m must be finite")
        if self.min_distance_m < 0.0 or self.max_distance_m <= self.min_distance_m:
            raise ValueError("Require 0 <= min_distance_m < max_distance_m")
        if any(c < 0 for c in (self.crop_top, self.crop_bottom, self.crop_left, self.crop_right)):
            raise ValueError("Crop margins must be non-negative")
        if not math.isfinite(self.depth_scale) or self.depth_scale <= 0.0:
            raise ValueError("depth_scale must be a finite positive number")


@dataclass
class RealSenseFilterConfig:
    """RealSense post-processing filter parameters matching visual_extreme_parkour.py."""

    enable_hole_filling: bool = True
    enable_spatial: bool = True
    spatial_magnitude: float = 5.0
    spatial_smooth_alpha: float = 0.75
    spatial_smooth_delta: float = 1.0
    spatial_holes_fill: float = 4.0
    enable_temporal: bool = True
    temporal_smooth_alpha: float = 0.75
    temporal_smooth_delta: float = 1.0


def build_realsense_filters(rs_module: Any, cfg: Optional[RealSenseFilterConfig] = None) -> List[Any]:
    """Instantiate RealSense post-processing filters in exact hole -> spatial -> temporal order."""
    fcfg = cfg if cfg is not None else RealSenseFilterConfig()
    filters = []  # type: List[Any]
    if fcfg.enable_hole_filling:
        filters.append(rs_module.hole_filling_filter())
    if fcfg.enable_spatial:
        spatial = rs_module.spatial_filter()
        spatial.set_option(rs_module.option.filter_magnitude, fcfg.spatial_magnitude)
        spatial.set_option(rs_module.option.filter_smooth_alpha, fcfg.spatial_smooth_alpha)
        spatial.set_option(rs_module.option.filter_smooth_delta, fcfg.spatial_smooth_delta)
        spatial.set_option(rs_module.option.holes_fill, fcfg.spatial_holes_fill)
        filters.append(spatial)
    if fcfg.enable_temporal:
        temporal = rs_module.temporal_filter()
        temporal.set_option(rs_module.option.filter_smooth_alpha, fcfg.temporal_smooth_alpha)
        temporal.set_option(rs_module.option.filter_smooth_delta, fcfg.temporal_smooth_delta)
        filters.append(temporal)
    return filters


def ray_scale_from_intrinsics(intr: CameraIntrinsics) -> np.ndarray:
    """Per-pixel factor converting planar Z-depth to Euclidean distance_to_camera."""
    intr.validate()
    v_idx, u_idx = np.meshgrid(
        np.arange(intr.height, dtype=np.float32),
        np.arange(intr.width, dtype=np.float32),
        indexing="ij",
    )
    return np.sqrt(
        1.0 + ((u_idx - np.float32(intr.cx)) / np.float32(intr.fx)) ** 2
        + ((v_idx - np.float32(intr.cy)) / np.float32(intr.fy)) ** 2
    ).astype(np.float32)


def nominal_ray_scale(height: int, width: int) -> np.ndarray:
    """Fallback ray scale using nominal D435i IsaacLab pinhole aperture ratios."""
    fx = (width * NOMINAL_FOCAL_MM) / NOMINAL_H_APERTURE_MM
    fy = (height * NOMINAL_FOCAL_MM) / NOMINAL_V_APERTURE_MM
    return ray_scale_from_intrinsics(
        CameraIntrinsics(fx=fx, fy=fy, cx=width * 0.5, cy=height * 0.5, width=width, height=height)
    )


def _bicubic_aa_weight_matrix(in_size: int, out_size: int) -> np.ndarray:
    """1D antialiased bicubic weight matrix matching torchvision Resize(..., BICUBIC, antialias=True)."""
    if in_size <= 0 or out_size <= 0:
        raise ValueError("Invalid resize dimensions: %d -> %d" % (in_size, out_size))
    scale = in_size / float(out_size)
    support = 2.0 * scale if scale > 1.0 else 2.0
    invscale = 1.0 / scale if scale > 1.0 else 1.0

    centers = (np.arange(out_size, dtype=np.float64) + 0.5) * scale
    xmin = np.maximum(np.floor(centers - support + 0.5).astype(np.int64), 0)
    xmax = np.minimum(np.floor(centers + support + 0.5).astype(np.int64), in_size)

    cols = np.arange(in_size, dtype=np.float64)[None, :]
    valid = (cols >= xmin[:, None]) & (cols < xmax[:, None])
    x = np.abs((cols + 0.5 - centers[:, None]) * invscale)

    a = -0.5
    w = np.where(
        x < 1.0,
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0,
        np.where(
            x < 2.0,
            (((a * x - 5.0 * a) * x) + 8.0 * a) * x - 4.0 * a,
            0.0,
        ),
    )
    w = np.where(valid, w, 0.0)
    w_sum = np.sum(w, axis=1, keepdims=True)
    return np.divide(w, w_sum, out=np.zeros_like(w), where=w_sum != 0.0).astype(np.float32)


def bicubic_resize_aa(
    img: np.ndarray,
    out_h: int = DEPTH_OUT_H,
    out_w: int = DEPTH_OUT_W,
    _cache: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
) -> np.ndarray:
    """Pure-NumPy antialiased bicubic resize matching torchvision Resize((out_h, out_w), BICUBIC)."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Expected 2D depth image, got shape %s" % (arr.shape,))
    in_h, in_w = arr.shape
    if in_h == out_h and in_w == out_w:
        return arr.copy()

    wy = None
    wx = None
    if in_h != out_h:
        if _cache is not None and (in_h, out_h) in _cache:
            wy = _cache[(in_h, out_h)]
        else:
            wy = _bicubic_aa_weight_matrix(in_h, out_h)
            if _cache is not None:
                _cache[(in_h, out_h)] = wy
    if in_w != out_w:
        if _cache is not None and (in_w, out_w) in _cache:
            wx = _cache[(in_w, out_w)]
        else:
            wx = _bicubic_aa_weight_matrix(in_w, out_w)
            if _cache is not None:
                _cache[(in_w, out_w)] = wx

    out = arr
    if wy is not None:
        out = wy @ out
    if wx is not None:
        out = out @ wx.T
    return out.astype(np.float32)


class DepthFrameProcessor:
    """Converts raw RealSense z16 or float32 depth frames into normalized (58, 87) float32."""

    def __init__(self, cfg: Optional[DepthCameraConfig] = None):
        self.cfg = cfg if cfg is not None else DepthCameraConfig()
        self.cfg.validate()
        self._resize_cache = {}  # type: Dict[Tuple[int, int], np.ndarray]
        self._ray_scale_cache = {}  # type: Dict[Tuple[Any, ...], np.ndarray]

    def _get_ray_scale(self, height: int, width: int, intrinsics: Optional[CameraIntrinsics]) -> np.ndarray:
        if intrinsics is not None and intrinsics.height == height and intrinsics.width == width:
            eff = intrinsics.rotated_180() if self.cfg.rotate_180 else intrinsics
            key = ("intr", eff.height, eff.width, round(eff.fx, 4), round(eff.fy, 4), round(eff.cx, 4), round(eff.cy, 4))
            scale = self._ray_scale_cache.get(key)
            if scale is None:
                scale = ray_scale_from_intrinsics(eff)
                self._ray_scale_cache[key] = scale
            return scale
        key = ("nom", height, width)
        scale = self._ray_scale_cache.get(key)
        if scale is None:
            scale = nominal_ray_scale(height, width)
            self._ray_scale_cache[key] = scale
        return scale

    def process(
        self,
        raw_depth: np.ndarray,
        is_uint16: Optional[bool] = None,
        intrinsics: Optional[CameraIntrinsics] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Process raw depth image into (normalized_58x87_in_[-0.5,0.5], meters_58x87).

        Args:
            raw_depth: 2D (H, W) or 3D (H, W, 1) array. uint16 inputs are scaled by `depth_scale`
                (default 0.001 mm->m); float inputs are interpreted as meters.
            is_uint16: Explicit override for integer depth unit scaling. Defaults to `raw.dtype == uint16`.
            intrinsics: Optional real camera intrinsics for accurate planar-Z to Euclidean conversion.
        """
        arr = np.asarray(raw_depth)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("Expected non-empty 2D depth frame, got shape %s" % (arr.shape,))

        treat_as_uint16 = (arr.dtype == np.uint16) if is_uint16 is None else bool(is_uint16)
        if self.cfg.rotate_180:
            arr = np.rot90(arr, k=2)

        if treat_as_uint16:
            invalid_mask = arr == 0
            depth_m = arr.astype(np.float32) * np.float32(self.cfg.depth_scale)
            if self.cfg.invalid_zero_to_max:
                depth_m = np.where(invalid_mask, np.float32(self.cfg.max_distance_m), depth_m)
        else:
            depth_m = arr.astype(np.float32, copy=True)
            if self.cfg.invalid_zero_to_max:
                depth_m = np.where(depth_m <= 0.0, np.float32(self.cfg.max_distance_m), depth_m)

        if self.cfg.is_zplane:
            ray_scale = self._get_ray_scale(depth_m.shape[0], depth_m.shape[1], intrinsics)
            depth_m = depth_m * ray_scale

        depth_m = np.nan_to_num(
            depth_m,
            nan=self.cfg.max_distance_m,
            posinf=self.cfg.max_distance_m,
            neginf=self.cfg.min_distance_m,
        )
        depth_m = np.clip(depth_m, self.cfg.min_distance_m, self.cfg.max_distance_m)

        h, w = depth_m.shape
        y0 = self.cfg.crop_top
        y1 = h - self.cfg.crop_bottom
        x0 = self.cfg.crop_left
        x1 = w - self.cfg.crop_right
        if y0 >= y1 or x0 >= x1:
            raise ValueError(
                "Crop (%d,%d,%d,%d) removes entire frame of shape (%d,%d)"
                % (self.cfg.crop_top, self.cfg.crop_bottom, self.cfg.crop_left, self.cfg.crop_right, h, w)
            )
        cropped = depth_m[y0:y1, x0:x1]

        resized_m = bicubic_resize_aa(
            cropped,
            out_h=self.cfg.out_height,
            out_w=self.cfg.out_width,
            _cache=self._resize_cache,
        )
        resized_m = np.clip(resized_m, self.cfg.min_distance_m, self.cfg.max_distance_m).astype(np.float32)
        span = float(self.cfg.max_distance_m - self.cfg.min_distance_m)
        depth_norm = ((resized_m - np.float32(self.cfg.min_distance_m)) / np.float32(span) - np.float32(0.5)).astype(
            np.float32
        )
        return depth_norm, resized_m


def decode_ros_depth_image(
    data: bytes,
    height: int,
    width: int,
    encoding: str,
    step: int = 0,
    is_bigendian: bool = False,
) -> Tuple[np.ndarray, bool]:
    """Decode ROS sensor_msgs/Image raw bytes without ros2_numpy or cv_bridge.

    Returns:
        (image_2d, is_uint16)
    """
    if height <= 0 or width <= 0:
        raise ValueError("Invalid ROS Image dimensions: %dx%d" % (height, width))
    enc = encoding.strip().lower()
    endian = ">" if is_bigendian else "<"
    if enc in ("16uc1", "mono16"):
        dtype = np.dtype(endian + "u2")
        is_u16 = True
    elif enc == "32fc1":
        dtype = np.dtype(endian + "f4")
        is_u16 = False
    else:
        raise ValueError("Unsupported ROS depth image encoding: %r (expected 16UC1 or 32FC1)" % (encoding,))

    row_bytes = width * dtype.itemsize
    stride = row_bytes if step == 0 else int(step)
    if stride < row_bytes:
        raise ValueError("ROS Image step %d is smaller than width*itemsize %d" % (stride, row_bytes))
    buf = bytes(data)
    expected_bytes = stride * height
    if len(buf) < expected_bytes:
        raise ValueError("ROS Image buffer too short: got %d bytes, expected >= %d" % (len(buf), expected_bytes))

    if stride == row_bytes:
        img = np.frombuffer(buf, dtype=dtype, count=height * width).reshape(height, width)
    else:
        raw_rows = np.frombuffer(buf, dtype=np.uint8, count=expected_bytes).reshape(height, stride)
        img = np.ascontiguousarray(raw_rows[:, :row_bytes]).view(dtype).reshape(height, width)

    if is_u16:
        return img.astype(np.uint16, copy=True), True
    return img.astype(np.float32, copy=True), False


def encode_ros_depth_32fc1(depth_meters: np.ndarray) -> Tuple[bytes, int, int, int]:
    """Pack a 2D float32 meter depth image into little-endian ROS 32FC1 bytes."""
    arr = np.ascontiguousarray(depth_meters, dtype="<f4")
    if arr.ndim != 2:
        raise ValueError("Expected 2D depth array for ROS encoding, got shape %s" % (arr.shape,))
    h, w = arr.shape
    return arr.tobytes(), h, w, w * 4
