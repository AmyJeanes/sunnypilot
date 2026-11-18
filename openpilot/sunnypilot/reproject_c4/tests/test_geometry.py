"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.common.transformations.camera import view_frame_from_device_frame
from openpilot.common.transformations.orientation import rot_from_euler
from openpilot.sunnypilot.reproject_c4.geometry import (AR_OX_NARROW, AR_OX_WIDE_POP, OS_NARROW, OS_WIDE, POP_ROTATION, calib_from_rotvec,
                                                        fisheye_pixels_from_rays, fisheye_rays_from_pixels, nv12_index,
                                                        pinhole_pixels_from_rays, pinhole_rays_from_pixels, rot_from_rotvec,
                                                        rotvec_from_rot, rotvec_from_wide_from_device_euler, sample_grid, sample_points)
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

FISHEYES = {"OS_WIDE": (OS_WIDE, (1344, 760)), "AR_OX_WIDE_POP": (AR_OX_WIDE_POP, (1928, 1208))}
PINHOLES = {"OS_NARROW": (OS_NARROW, (1344, 760)), "AR_OX_NARROW": (AR_OX_NARROW, (1928, 1208))}
LENS_TYPES = ((fisheye_rays_from_pixels, fisheye_pixels_from_rays, FISHEYES), (pinhole_rays_from_pixels, pinhole_pixels_from_rays, PINHOLES))

AR_OX_STRIDE, AR_OX_Y_HEIGHT, _, _ = get_nv12_info(1928, 1208)


def frame_pixels(w, h, n=101):
  xs, ys = np.meshgrid(np.linspace(0, w, n), np.linspace(0, h, n))
  return np.stack([xs, ys], -1)


def off_axis(th):
  return np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], -1)


class TestGeometry(OpenpilotTestCase):
  def test_lens_round_trip(self):
    # every lens out to its frame corners: each pixel's ray is a unit vector that lands back on the same pixel, so Newton has converged
    for rays_from_pixels, pixels_from_rays, lenses in LENS_TYPES:
      for name, (lens, wh) in lenses.items():
        with self.subTest(name):
          px = frame_pixels(*wh)
          rays = rays_from_pixels(px, lens)
          np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1, atol=1e-12, rtol=0)
          np.testing.assert_allclose(pixels_from_rays(rays, lens), px, atol=1e-9, rtol=0)
          np.testing.assert_allclose(rays_from_pixels(np.array([lens["cx"], lens["cy"]]), lens), [0, 0, 1], atol=1e-15, rtol=0)

  def test_lens_shapes(self):
    # with no distortion the lenses are the textbook ones: r = f * theta for a fisheye, r = f * tan(theta) for a pinhole
    th = np.radians(np.linspace(0, 80, 9))
    plain = {"f": 500.0, "cx": 10.0, "cy": 20.0}
    np.testing.assert_allclose(fisheye_pixels_from_rays(off_axis(th), plain | {"k": (0, 0, 0), "tc": 3.0})[:, 0], 10 + 500 * th)
    np.testing.assert_allclose(pinhole_pixels_from_rays(off_axis(th), plain | {"k1": 0.0})[:, 0], 10 + 500 * np.tan(th))

    # with distortion they follow the formulas at the top of geometry.py
    k = (-0.02, 0.01, -0.003)
    fisheye_r = 500 * th * (1 + k[0] * th**2 + k[1] * th**4 + k[2] * th**6)
    np.testing.assert_allclose(fisheye_pixels_from_rays(off_axis(th), plain | {"k": k, "tc": 3.0}), np.stack([10 + fisheye_r, 20 + 0 * th], -1))
    th = th[th <= np.radians(60)]  # inside where this barrel distortion folds back (73 deg)
    x = np.tan(th)
    np.testing.assert_allclose(pinhole_pixels_from_rays(off_axis(th), plain | {"k1": -0.03}), np.stack([10 + 500 * x * (1 - 0.03 * x**2), 20 + 0 * th], -1))

    # past tc the fisheye carries on in a straight line from where its polynomial ends, at the polynomial's slope there
    for name, (lens, _) in FISHEYES.items():
      with self.subTest(name):
        h = 1e-6
        r = fisheye_pixels_from_rays(off_axis(lens["tc"] + np.array([-h, 0, h, 0.1])), lens)[:, 0] - lens["cx"]
        slope = (r[1] - r[0]) / h
        self.assertAlmostEqual((r[2] - r[1]) / h / slope, 1, places=4)
        self.assertAlmostEqual((r[3] - r[1]) / 0.1 / slope, 1, places=4)

    # a ray lands in the same direction from the image center as it points away from the axis, whichever way that is
    rng = np.random.default_rng(0)
    azimuth = rng.uniform(-np.pi, np.pi, 1000)
    for pixels_from_rays, max_angle, lenses in ((fisheye_pixels_from_rays, 100, FISHEYES), (pinhole_pixels_from_rays, 30, PINHOLES)):
      theta = np.radians(rng.uniform(1, max_angle, 1000))
      rays = np.stack([np.sin(theta) * np.cos(azimuth), np.sin(theta) * np.sin(azimuth), np.cos(theta)], -1)
      for name, (lens, _) in lenses.items():
        with self.subTest(name):
          offset = pixels_from_rays(rays, lens) - [lens["cx"], lens["cy"]]
          direction = offset / np.linalg.norm(offset, axis=-1, keepdims=True)
          np.testing.assert_allclose(direction, np.stack([np.cos(azimuth), np.sin(azimuth)], -1), atol=1e-12, rtol=0)

  def test_fisheye_keeps_spreading_out(self):
    # further off axis always lands further out, past the wides' frame corners (~109 deg comma 4, ~117 deg 3X), so no two
    # directions share a pixel
    th = np.radians(np.linspace(0, 120, 2401))
    for name, (lens, _) in FISHEYES.items():
      with self.subTest(name):
        r = fisheye_pixels_from_rays(off_axis(th), lens)[:, 0] - lens["cx"]
        self.assertTrue((np.diff(r) > 0).all())

  def test_rot_from_rotvec(self):
    # a rotation vector turns by its length in radians about its own direction, right-handed: a quarter turn about z takes x to y
    np.testing.assert_allclose(rot_from_rotvec([0, 0, np.pi / 2]) @ [1, 0, 0], [0, 1, 0], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(rot_from_rotvec(np.zeros(3)), np.eye(3))

    # a turn about one axis is the same rotation openpilot's rot_from_euler gives (roll, pitch, yaw are turns about x, y, z)
    for axis in range(3):
      rotvec = np.zeros(3)
      rotvec[axis] = 0.3
      np.testing.assert_allclose(rot_from_rotvec(rotvec), rot_from_euler(rotvec), atol=1e-14, rtol=0)

    # any rotation vector gives a proper rotation that keeps its axis and turns a direction across it by its length, right-handed
    rng = np.random.default_rng(0)
    for v in rng.uniform(-1, 1, (50, 3)):
      R, angle = rot_from_rotvec(v), np.linalg.norm(v)
      np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-14, rtol=0)
      self.assertAlmostEqual(np.linalg.det(R), 1, places=12)
      np.testing.assert_allclose(R @ v, v, atol=1e-14, rtol=0)
      u = np.cross(v, rng.normal(size=3))
      u /= np.linalg.norm(u)
      self.assertAlmostEqual(u @ R @ u, np.cos(angle), places=12)
      self.assertAlmostEqual(np.cross(u, R @ u) @ v / angle, np.sin(angle), places=12)

  def test_sample_points_rotation(self):
    # the rotation turns rays from the narrow camera's axes into the wide's: with the 3X wide turned 0.02 rad left of the narrow
    # (about its downward y axis), what is straight ahead appears ~0.02 * f right of the wide's center, and the narrow is unmoved
    center = [OS_NARROW["cx"], OS_NARROW["cy"]]
    wide_xy, narrow_xy = sample_points("narrow", center, 1.0, calib_from_rotvec([0, 0.02, 0]))
    self.assertAlmostEqual((wide_xy[0] - AR_OX_WIDE_POP["cx"]) / (0.02 * AR_OX_WIDE_POP["f"]), 1, places=3)
    self.assertAlmostEqual(wide_xy[1], AR_OX_WIDE_POP["cy"], places=9)
    np.testing.assert_allclose(narrow_xy, [AR_OX_NARROW["cx"], AR_OX_NARROW["cy"]], atol=1e-9, rtol=0)

  def test_outputs_share_axes(self):
    # both comma 4 outputs are rendered in the same axes, so a direction both of them see (within 30 deg, well inside the 3X
    # narrow's fold) samples the same 3X pixels from either; if they didn't, the model's two views of the road would disagree
    rng = np.random.default_rng(0)
    theta, azimuth = np.radians(rng.uniform(0, 30, 200)), rng.uniform(-np.pi, np.pi, 200)
    rays = np.stack([np.sin(theta) * np.cos(azimuth), np.sin(theta) * np.sin(azimuth), np.cos(theta)], -1)
    calib = calib_from_rotvec([0.01, -0.02, 0.003])
    from_narrow = sample_points("narrow", pinhole_pixels_from_rays(rays, OS_NARROW), 1.0, calib)
    from_wide = sample_points("wide", fisheye_pixels_from_rays(rays, OS_WIDE), 1.0, calib)
    for a, b in zip(from_narrow, from_wide, strict=True):
      np.testing.assert_allclose(a, b, atol=1e-6, rtol=0)

  def test_sample_grid_chroma(self):
    # a chroma pixel covers 2x2 luma pixels: the half-size planes sample at the centers of those blocks, in half-resolution 3X px
    calib = calib_from_rotvec([0.01, -0.02, 0.003])
    xs, ys = np.meshgrid(np.arange(1, 1344, 2), np.arange(1, 760, 2))
    for cam in ("wide", "narrow"):
      with self.subTest(cam):
        for half, full in zip(sample_grid(cam, 672, 380, 0.5, calib), sample_points(cam, np.stack([xs, ys], -1), 1.0, calib), strict=True):
          seen = full[..., 0] != -1  # (-1, -1) marks a pixel the lens can't see, the same at any scale
          np.testing.assert_array_equal(half[..., 0] != -1, seen)
          np.testing.assert_allclose(half[seen], full[seen] / 2, atol=1e-12, rtol=0)

  def test_wide_edge(self):
    # the comma 4 wide is filled out to 92 deg off axis, like a real one: at 91 deg a pixel is filled, at 93 deg it is empty, though
    # both are inside the 3X wide's frame. Neither has a narrow lookup: both rays are behind the 3X narrow
    theta, azimuth = np.radians([91, 93]), np.radians(25)
    rays = np.stack([np.sin(theta) * np.cos(azimuth), np.sin(theta) * np.sin(azimuth), np.cos(theta)], -1)
    wide_xy, narrow_xy = sample_points("wide", fisheye_pixels_from_rays(rays, OS_WIDE), 1.0, calib_from_rotvec([0, 0, 0]))
    _, in_frame = nv12_index(fisheye_pixels_from_rays(rays, AR_OX_WIDE_POP), 1928, 1208, AR_OX_STRIDE, AR_OX_STRIDE * AR_OX_Y_HEIGHT, False)
    self.assertTrue(in_frame.all())
    self.assertTrue((wide_xy[0] != -1).all())
    np.testing.assert_array_equal(wide_xy[1], -1)
    np.testing.assert_array_equal(narrow_xy, -1)

  def test_nv12_index(self):
    # a 6x4 frame with rows padded to 8 bytes: the Y plane, then a 3x2 plane of interleaved U, V pairs. A pixel's byte is
    # row * stride + column, and a chroma pixel's U byte is uv_offset + row * stride + 2 * column
    stride, uv_offset = 8, 8 * 4
    idx, valid = nv12_index(np.array([[0.5, 0.5], [5.9, 3.1], [2.2, 1.7]]), 6, 4, stride, uv_offset, False)
    np.testing.assert_array_equal(idx, [0, 3 * 8 + 5, 1 * 8 + 2])
    self.assertTrue(valid.all())
    idx, valid = nv12_index(np.array([[0.5, 0.5], [2.9, 1.1]]), 6, 4, stride, uv_offset, True)
    np.testing.assert_array_equal(idx, [uv_offset, uv_offset + 1 * 8 + 2 * 2])
    self.assertTrue(valid.all())

    # off the frame, the (-1, -1) of a ray the lens can't see, and the huge values (inf / NaN at exactly 90 deg) of rays near
    # 90 deg off a pinhole's axis are invalid, with offsets still inside the plane
    outside = np.array([[-0.1, 1], [6.1, 1], [1, 4.1], [-1, -1], [3e18, 1], [1e30, 1], [np.nan, 1], [np.inf, 1], [1, -np.inf]])
    idx, valid = nv12_index(outside, 6, 4, stride, uv_offset, False)
    self.assertFalse(valid.any())
    self.assertTrue(((idx >= 0) & (idx < uv_offset)).all())
    # and off the chroma plane, with offsets inside that plane
    idx, valid = nv12_index(np.array([[3.1, 0.5], [0.5, 2.1]]), 6, 4, stride, uv_offset, True)
    self.assertFalse(valid.any())
    self.assertTrue(((idx >= uv_offset) & (idx < uv_offset + 2 * stride)).all())

  def test_rotvec_from_rot(self):
    # rotvec_from_rot undoes rot_from_rotvec, down to no rotation at all
    rng = np.random.default_rng(0)
    for v in [np.zeros(3), np.array([1e-7, -2e-7, 3e-7]), np.array(POP_ROTATION), *rng.uniform(-1, 1, (50, 3))]:
      np.testing.assert_allclose(rotvec_from_rot(rot_from_rotvec(v)), v, atol=1e-12, rtol=0)

  def test_rotvec_from_wide_from_device_euler(self):
    # a ray in the narrow camera's axes turns into the wide camera's axes as the onroad view's wide_from_device turns the device frame
    V = view_frame_from_device_frame
    rng = np.random.default_rng(0)
    for euler in rng.uniform(-0.1, 0.1, (20, 3)):
      p = rng.normal(size=3)
      R = rot_from_rotvec(rotvec_from_wide_from_device_euler(euler))
      np.testing.assert_allclose(R @ (V @ p), V @ rot_from_euler(euler) @ p, atol=1e-12, rtol=0)

    # one angle at a time keeps its axis: device roll, pitch and yaw are rotations about the camera's z, x and y
    for i, axis in enumerate((2, 0, 1)):
      euler, rotvec = np.zeros(3), np.zeros(3)
      euler[i], rotvec[axis] = 0.05, 0.05
      np.testing.assert_allclose(rotvec_from_wide_from_device_euler(euler), rotvec, atol=1e-15, rtol=0)
