"""Pixel <-> base-frame geometry with the calibrated wrist camera (eye_in_hand.npz)."""

import sys

import cv2
import numpy as np

sys.path.insert(0, "/home/s10orin/piper_pickup_deploy/mycode")
from piper_ik import PiperKinematics

CALIB_PATH = "/home/s10orin/piper_pickup_deploy/mycode/eye_in_hand.npz"


class EyeInHand:
    def __init__(self, path=CALIB_PATH):
        d = np.load(path)
        self.K = np.asarray(d["K"], dtype=float)
        self.R6c = cv2.Rodrigues(np.asarray(d["rvec"], dtype=float).reshape(3, 1))[0]
        self.t6c = np.asarray(d["tvec"], dtype=float).reshape(3)
        self.board_xyz = np.asarray(d["board_tvec"], dtype=float).reshape(3)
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
