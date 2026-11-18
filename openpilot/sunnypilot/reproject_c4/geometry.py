"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Lens models for the comma 3X and comma 4 cameras, turning a rotation vector into a rotation matrix, and where each comma 4
output pixel samples the 3X frames.
"""

import numpy as np

from openpilot.common.transformations.camera import view_frame_from_device_frame
from openpilot.common.transformations.orientation import rot_from_euler


# A lens maps a ray (a direction from the camera) to a pixel. A ray at angle theta off the lens's axis lands r px from
# the image center (cx, cy), where f is the focal length in px and the k's are the lens's distortion:
#   pinhole (narrows): r = f * x * (1 + k1 * x^2), x = tan(theta)
#   fisheye (wides):   r = f * theta * (1 + k1 * theta^2 + k2 * theta^4 + k3 * theta^6), carried on in a straight line past
#                      tc, the widest angle (rad) the lens was measured to
# Rays are in the camera's own axes: x->right, y->down, z->forward. As in camera.py, AR_OX is the 3X's cameras (AR0231 /
# OX03C10 sensors) and OS the comma 4's (OS04C10).
AR_OX_NARROW = {"f": 2600.85, "cx": 964.0, "cy": 604.0, "k1": -0.36400}  # board-calibrated

# the lenses a real comma 4 has (camera.py's narrow is from an early test unit). The wide is the 3X's wide lens: one 3X's
# board calibration scaled to the comma 4's pixel size. The narrow is measured on comma 4s.
OS_WIDE = {"f": 447.502, "cx": 672.0, "cy": 380.0, "k": (-0.014942, -0.0023814, -0.00064424), "tc": 1.548}
OS_NARROW = {"f": 1156.5, "cx": 672.0, "cy": 380.0, "k1": -0.030}

# the fleet median (POP, population) 3X wide, not a board calibration like OS_WIDE's: each unit's rotation is measured
# against this lens, and moving a lens's center slightly looks like turning the camera slightly, so the two only line up
# when used together
AR_OX_WIDE_POP = {"f": 597.732, "cx": 963.936, "cy": 603.959, "k": (-0.011968, 0.024043, -0.0091132), "tc": 1.51354}

POP_ROTATION = (0.0154781, -0.0225994, -0.00068013)  # rotvec: the 3X wide points ~1.3° right of and ~0.9° below the narrow

def rotvec_from_wide_from_device_euler(euler):
  """The model's wide_from_device_euler (device frame: roll, pitch, yaw) as a camera-axes rotvec (x≈pitch, y≈yaw, z≈roll)."""
  V = view_frame_from_device_frame
  return tuple(float(v) for v in rotvec_from_rot(V @ rot_from_euler(euler) @ V.T))

def rotvec_from_rot(M):
  a = np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1))
  if a < 1e-9:
    return np.zeros(3)
  return a / (2 * np.sin(a)) * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])

# the 3X wide is used out to 92 deg off its axis, as a real comma 4 wide fades out at ~91-95 deg (the 3X lens is only measured
# to ~87 deg, so its last few degrees are the straight line past tc); rays further out are left empty. A ray's z is the cosine
# of its angle off axis.
WIDE_MIN_Z = np.cos(np.radians(92.0))

FEATHER_PX = 50  # composite seam width in comma 4 narrow px (50 over 24, by eye on drive clips)

UV_FILL = 128

def calib_from_rotvec(rotvec):
  """The 3X lenses sample_points looks up, with this unit's narrow->wide rotation vector."""
  return {"wide": AR_OX_WIDE_POP, "narrow": AR_OX_NARROW, "rotvec": tuple(float(v) for v in rotvec)}

def _fisheye_radius(theta, lens):
  """r / f for rays theta rad off the fisheye's axis."""
  k1, k2, k3 = lens["k"]
  tc = lens["tc"]

  def polynomial(t):
    return t * (1 + k1 * t**2 + k2 * t**4 + k3 * t**6)

  past_measured = polynomial(tc) + _fisheye_slope(tc, lens) * (theta - tc)
  return np.where(theta <= tc, polynomial(theta), past_measured)

def _fisheye_slope(theta, lens):
  """How fast _fisheye_radius grows with theta (its derivative); constant past tc, where it is a straight line."""
  k1, k2, k3 = lens["k"]
  theta = np.minimum(theta, lens["tc"])
  return 1 + 3 * k1 * theta**2 + 5 * k2 * theta**4 + 7 * k3 * theta**6

def fisheye_rays_from_pixels(px, lens):
  """Unit rays (..., 3) for pixel coordinates px (..., 2) in a fisheye image (valid inside its frame and a margin around it)."""
  px = np.asarray(px, dtype=np.float64)
  dx, dy = px[..., 0] - lens["cx"], px[..., 1] - lens["cy"]
  r = np.hypot(dx, dy)
  target = r / lens["f"]
  # the radius formula can't be solved for theta directly: Newton's method from theta = target is converged by the third step
  theta = target
  for _ in range(4):
    theta = theta - (_fisheye_radius(theta, lens) - target) / _fisheye_slope(theta, lens)
  sin_theta = np.sin(theta)
  r_safe = np.where(r > 0, r, 1)  # the center pixel's ray is straight ahead (sin_theta = 0) whatever the direction
  return np.stack([sin_theta * dx / r_safe, sin_theta * dy / r_safe, np.cos(theta)], -1)

def pinhole_rays_from_pixels(px, lens):
  """Unit rays (..., 3) for pixel coordinates px (..., 2) in a pinhole image (valid inside its frame and a margin around it)."""
  px = np.asarray(px, dtype=np.float64)
  k1 = lens["k1"]
  x_distorted, y_distorted = (px[..., 0] - lens["cx"]) / lens["f"], (px[..., 1] - lens["cy"]) / lens["f"]
  r_distorted = np.hypot(x_distorted, y_distorted)
  # undo the distortion, solving r * (1 + k1 * r^2) = r_distorted for r: Newton's method is converged by the third step
  r = r_distorted
  for _ in range(4):
    r = r - (r * (1 + k1 * r * r) - r_distorted) / (1 + 3 * k1 * r * r)
  scale = r / np.where(r_distorted > 0, r_distorted, 1)  # the center pixel has r = 0 and x = y = 0, so its ray is straight ahead
  rays = np.stack([x_distorted * scale, y_distorted * scale, np.ones(px.shape[:-1])], -1)
  return rays / np.linalg.norm(rays, axis=-1, keepdims=True)

def fisheye_pixels_from_rays(rays, lens):
  """Pixel coordinates (..., 2) where rays (..., 3) land in a fisheye image; always a pixel: the caller checks it is in frame."""
  rays = np.asarray(rays, dtype=np.float64)
  off_axis = np.hypot(rays[..., 0], rays[..., 1])
  theta = np.arctan2(off_axis, rays[..., 2])
  r = lens["f"] * _fisheye_radius(theta, lens)
  off_axis_safe = np.where(off_axis > 0, off_axis, 1)
  return np.stack([lens["cx"] + r * rays[..., 0] / off_axis_safe, lens["cy"] + r * rays[..., 1] / off_axis_safe], -1)

def pinhole_pixels_from_rays(rays, lens):
  """Pixel coordinates (..., 2) where rays (..., 3) land in a pinhole image. Only meaningful for rays the lens can see: behind
  the camera, or past where barrel distortion turns back (~44 deg off axis on the 3X narrow), they land on other rays' pixels."""
  rays = np.asarray(rays, dtype=np.float64)
  x, y = rays[..., 0] / rays[..., 2], rays[..., 1] / rays[..., 2]
  distortion = 1 + lens["k1"] * (x * x + y * y)
  return np.stack([lens["cx"] + lens["f"] * x * distortion, lens["cy"] + lens["f"] * y * distortion], -1)

def rot_from_rotvec(rotvec):
  """The 3x3 rotation matrix for one rotation vector (3,): a turn of |rotvec| rad about its direction (Rodrigues' formula)."""
  rotvec = np.asarray(rotvec, dtype=np.float64)
  angle = np.linalg.norm(rotvec)
  if angle == 0:
    return np.eye(3)
  x, y, z = rotvec / angle
  cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])  # cross @ v is the cross product of the axis with v
  return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)

def sample_points(out_cam, px, scale, calib):
  """Where comma 4 `out_cam` ("wide" or "narrow") pixels px (..., 2) sample the 3X frames: (wide_xy, narrow_xy), each (..., 2).

  px are full-resolution comma 4 px; the results are 3X px times `scale` (0.5 for the half-resolution chroma planes). A pixel
  the 3X lens can't see comes back as (-1, -1); one it sees outside its frame is left as is, for nv12_index to mark invalid.
  narrow_xy is only meaningful for the narrow output: the wide output's outer rays land back on the 3X narrow's frame."""
  if out_cam == "wide":
    rays = fisheye_rays_from_pixels(px, OS_WIDE)
  elif out_cam == "narrow":
    rays = pinhole_rays_from_pixels(px, OS_NARROW)
  else:
    raise ValueError(f"out_cam must be 'wide' or 'narrow', not {out_cam!r}")
  # both comma 4 outputs are rendered in the 3X narrow camera's axes; the unit's rotation turns their rays into the 3X wide's
  rays_in_wide = rays @ rot_from_rotvec(calib["rotvec"]).T
  wide_xy = fisheye_pixels_from_rays(rays_in_wide, calib["wide"]) * scale
  wide_xy[rays_in_wide[..., 2] < WIDE_MIN_Z] = -1
  # only meaningful for the narrow output: the wide output's outer rays go past where the 3X narrow's barrel distortion turns
  # back (~44 deg) and some land back in its frame (~54-61 deg), on other rays' pixels
  narrow_xy = pinhole_pixels_from_rays(rays, calib["narrow"]) * scale
  narrow_xy[rays[..., 2] <= 0] = -1  # behind the narrow camera
  return wide_xy, narrow_xy

def sample_grid(out_cam, w, h, scale, calib):
  """sample_points for every pixel of a w x h comma 4 `out_cam` plane (scale 0.5 for the half-size chroma planes)."""
  xs, ys = np.meshgrid((np.arange(w) + 0.5) / scale, (np.arange(h) + 0.5) / scale)
  return sample_points(out_cam, np.stack([xs, ys], -1), scale, calib)

def nv12_index(xy, src_w, src_h, stride, uv_offset, chroma):
  """Byte offsets into a src_w x src_h NV12 frame of the pixels nearest float coords xy (..., 2), and whether each is in frame.

  Luma coords index the Y plane. Chroma coords (chroma=True) are in the half-resolution UV plane, which starts uv_offset bytes in,
  and give each U byte (its V is the next byte). Points outside the frame get valid False and an offset clamped into it,
  so callers can read every point and mask the invalid ones afterwards."""
  xy = np.clip(np.nan_to_num(xy, nan=-1.0), -1e6, 1e6)  # rays near 90 deg off a pinhole's axis land enormously far out
  x = np.round(xy[..., 0] - 0.5).astype(np.int64)  # pixel i's center is at i + 0.5
  y = np.round(xy[..., 1] - 0.5).astype(np.int64)
  w, h = (src_w // 2, src_h // 2) if chroma else (src_w, src_h)
  valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
  x = np.clip(x, 0, w - 1)
  y = np.clip(y, 0, h - 1)
  idx = (uv_offset + y * stride + 2 * x) if chroma else (y * stride + x)
  return idx, valid

C4_CAM = (1344, 760)  # the comma 4 narrow/wide frame the stage produces, the size the big model's pkl is keyed by
