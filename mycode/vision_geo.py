"""Pixel <-> base-frame geometry with the calibrated wrist camera (eye_in_hand.npz)."""

from pathlib import Path

import cv2
import numpy as np

from piper_ik import PiperKinematics

CALIB_PATH = Path(__file__).resolve().with_name("eye_in_hand.npz")


def project_points(eye, points, q):
    """Project base-frame points and reject points behind the camera."""
    T = eye.T_base_cam(q)
    pc = (np.asarray(points, dtype=float) - T[:3, 3]) @ T[:3, :3]
    pixels = pc @ eye.K.T
    valid = np.isfinite(pc).all(axis=-1) & (pc[..., 2] > 0.01)
    uv = pixels[..., :2] / np.where(valid, pixels[..., 2], 1.0)[..., None]
    return uv, valid


def visible_plate_target(eye, comp, q, table_z):
    """Choose a reachable point with at least 30 mm of visible plate support."""
    # The mask may end at the image border. Test the support around every candidate
    # in base-frame metres instead of using the centroid of a clipped contour.
    xs, ys = np.meshgrid(np.linspace(0.15, 0.55, 135), np.linspace(-0.28, 0.28, 187))
    candidates = np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, table_z)))
    height, width = comp.shape

    def in_plate(points):
        uv, valid = project_points(eye, points, q)
        valid &= np.isfinite(uv).all(axis=-1)
        valid &= ((uv[..., 0] >= 1) & (uv[..., 0] < width - 1) &
                  (uv[..., 1] >= 1) & (uv[..., 1] < height - 1))
        pixels = np.rint(np.where(valid[..., None], uv, 0)).astype(int)
        return valid & (comp[pixels[..., 1], pixels[..., 0]] != 0)

    candidates = candidates[in_plate(candidates)]
    if not len(candidates):
        return None
    # Sample several rings, allowing small internal screw holes. Every outer
    # sample must be on the visible plate and inside the image.
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    circle = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
    center = candidates.mean(axis=0)
    for radius in (0.040, 0.035, 0.030):
        ring = in_plate(candidates[:, None, :] + radius * circle)
        inner = in_plate(candidates[:, None, :] + 0.5 * radius * circle)
        valid = ring.all(axis=1) & (inner.mean(axis=1) >= 0.90)
        if valid.any():
            safe = candidates[valid]
            point = safe[np.argmin(np.linalg.norm(safe - center, axis=1))]
            uv, _ = project_points(eye, point, q)
            return float(uv[0]), float(uv[1]), float(point[0]), float(point[1]), radius
    return None


def held_cube_rgb(eye, comp, q, tip):
    """Measure orange pixels in the projected volume of a cube in the fingers."""
    # The fingertip is approximately 11 mm above the table at grasp height;
    # the cube is 33–35 mm tall. Include calibration and grasp offset tolerance.
    offsets = np.array([(x, y, z) for x in (-0.020, 0.020)
                        for y in (-0.020, 0.020) for z in (-0.020, 0.030)])
    uv, valid = project_points(eye, tip + offsets, q)
    if not valid.all() or not np.isfinite(uv).all():
        return None
    ys, xs = np.nonzero(comp)
    if len(xs) < 300:
        return None
    lo, hi = uv.min(axis=0) - 8, uv.max(axis=0) + 8
    inside = (xs >= lo[0]) & (xs <= hi[0]) & (ys >= lo[1]) & (ys <= hi[1])
    # At close range the cube can extend below the image. Use the visible
    # portion, which must overlap the gripper volume rather than the table.
    if inside.mean() < 0.90:
        return None
    return np.array([xs.mean(), ys.mean(), float(len(xs))])


def verify_rgb_co_motion(eye, first, second, q_first, q_second, table_z, ref_z):
    """Distinguish an object attached to the wrist from one stationary on the table."""
    if len(first) < 2 or len(second) < 2:
        return False, {"reason": "insufficient gripper-region RGB samples"}
    a, b = np.median(first, axis=0), np.median(second, axis=0)
    drift = float(np.linalg.norm(a[:2] - b[:2]))
    area_ratio = float(b[2] / a[2])
    diagnostics = {"observed_drift_px": drift, "area_ratio": area_ratio}
    if drift > 6 or not 0.75 <= area_ratio <= 1.33:
        return False, diagnostics
    for samples, median in ((first, a), (second, b)):
        samples = np.asarray(samples)
        consistent = ((np.linalg.norm(samples[:, :2] - median[:2], axis=1) <= 6) &
                      (samples[:, 2] >= 0.75 * median[2]) & (samples[:, 2] <= 1.33 * median[2]))
        if consistent.sum() < 2:
            return False, diagnostics

    # Intersect the initial orange centroid ray with plausible tabletop object
    # heights, then predict its position after the measured wrist movement.
    # A held cube stays fixed in wrist-camera coordinates. A cube on the table
    # should shift in the image. Require separation even across height uncertainty.
    T = eye.T_base_cam(q_first)
    ray = T[:3, :3] @ np.linalg.solve(eye.K, np.r_[a[:2], 1.0])
    if not np.isfinite(ray).all() or abs(ray[2]) < 1e-6:
        return False, diagnostics
    heights = np.linspace(min(table_z - 0.02, ref_z - 0.02),
                          max(table_z + 0.05, ref_z + 0.02), 9)
    distances = (heights - T[2, 3]) / ray[2]
    if not np.isfinite(distances).all() or (distances <= 0).any():
        return False, diagnostics
    static_points = T[:3, 3] + distances[:, None] * ray
    predicted, valid = project_points(eye, static_points, q_second)
    if not valid.all() or not np.isfinite(predicted).all():
        return False, diagnostics
    min_shift = float(np.linalg.norm(predicted - a[:2], axis=1).min())
    min_error = float(np.linalg.norm(predicted - b[:2], axis=1).min())
    diagnostics.update(static_min_shift_px=min_shift, static_min_error_px=min_error)
    return min_shift >= 15 and min_error >= 12 and drift <= min_shift / 3, diagnostics


class EyeInHand:
    def __init__(self, path=CALIB_PATH):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing hand-eye calibration from calib_handeye.py: {path}")
        with np.load(path, allow_pickle=False) as d:
            missing = {"K", "rvec", "tvec", "board_tvec"} - set(d.files)
            if missing:
                raise ValueError(f"Invalid calibration {path}, missing {sorted(missing)}")
            self.K = np.asarray(d["K"], dtype=float).reshape(3, 3)
            self.R6c = cv2.Rodrigues(np.asarray(d["rvec"], dtype=float).reshape(3, 1))[0]
            self.t6c = np.asarray(d["tvec"], dtype=float).reshape(3)
            self.board_xyz = np.asarray(d["board_tvec"], dtype=float).reshape(3)
        if (not all(np.isfinite(v).all() for v in (self.K, self.R6c, self.t6c, self.board_xyz))
                or min(self.K[0, 0], self.K[1, 1]) <= 0):
            raise ValueError(f"Invalid calibration values: {path}")
        self.kin = PiperKinematics()

    def T_base_cam(self, q):
        Tb6 = self.kin.fk(q)
        T6c = np.eye(4)
        T6c[:3, :3] = self.R6c
        T6c[:3, 3] = self.t6c
        return Tb6 @ T6c

    def pixel_to_plane(self, u, v, q, z=None):
        """Back-project pixel (u,v) onto the horizontal plane z (defaults to the calibration board height)."""
        if z is None:
            z = float(self.board_xyz[2])
        T = self.T_base_cam(q)
        d = T[:3, :3] @ np.linalg.solve(self.K, np.array([u, v, 1.0]))
        s = (z - T[2, 3]) / d[2]
        return T[:3, 3] + s * d

    def pixels_to_plane(self, us, vs, q, z=None):
        """Vectorised pixel_to_plane for arrays of pixels."""
        if z is None:
            z = float(self.board_xyz[2])
        T = self.T_base_cam(q)
        rays = np.stack([np.asarray(us, dtype=float), np.asarray(vs, dtype=float), np.ones(np.shape(us))], axis=-1)
        d = rays @ np.linalg.inv(self.K).T @ T[:3, :3].T
        s = (z - T[2, 3]) / d[:, 2]
        return T[:3, 3] + s[:, None] * d

    def project(self, P, q):
        T = self.T_base_cam(q)
        pc = T[:3, :3].T @ (np.asarray(P, dtype=float) - T[:3, 3])
        p = self.K @ pc
        return float(p[0] / p[2]), float(p[1] / p[2])

    def top_face_center(self, comp, depth, q, band=0.006, erode=2):
        """3D centre (base frame) of an object's top face from its colour mask and aligned depth.

        The mask points are deprojected with depth, moved to the base frame and the highest
        horizontal band (top surface) is averaged; side faces are excluded by the band.
        """
        m = cv2.erode(comp.astype(np.uint8), np.ones((2 * erode + 1, 2 * erode + 1), np.uint8))
        if m.sum() < 30:
            m = comp.astype(np.uint8)
        ys, xs = np.nonzero(m)
        z = depth[ys, xs].astype(np.float64)
        ok = (z > 0.03) & (z < 2.0)
        xs, ys, z = xs[ok], ys[ok], z[ok]
        if len(xs) < 20:
            return None
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        Pc = np.stack([(xs - cx) / fx * z, (ys - cy) / fy * z, z], axis=1)
        T = self.T_base_cam(q)
        Pb = Pc @ T[:3, :3].T + T[:3, 3]
        zt = float(np.percentile(Pb[:, 2], 95))
        sel = np.abs(Pb[:, 2] - zt) <= band
        if sel.sum() < 15:
            return None
        return Pb[sel].mean(axis=0), int(sel.sum()), zt, float(np.percentile(Pb[:, 2], 5))
