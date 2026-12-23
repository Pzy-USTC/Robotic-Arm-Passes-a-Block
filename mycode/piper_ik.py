"""Piper arm FK/IK from the official piper_description.urdf (joints joint1..joint6, frame = link6)."""

import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

URDF_PATH = str(Path(__file__).resolve().parents[1] / "urdf" / "piper_description.urdf")
CHAIN = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


def _rpy_to_mat(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _xyz_rpy(elem, default="0 0 0"):
    if elem is None:
        return [0.0, 0.0, 0.0]
    return [float(v) for v in elem.get("xyz", default).split()] if elem.tag == "origin" else [float(v) for v in elem.get("rpy", default).split()]


def load_chain(urdf_path=URDF_PATH):
    root = ET.parse(urdf_path).getroot()
    joints = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        a = j.find("axis")
        l = j.find("limit")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0").split() if o is not None else [0, 0, 0])]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0").split() if o is not None else [0, 0, 0])]
        axis = [float(v) for v in (a.get("xyz", "0 0 1").split() if a is not None else [0, 0, 1])]
        lo = float(l.get("lower")) if l is not None and l.get("lower") is not None else -math.pi
        hi = float(l.get("upper")) if l is not None and l.get("upper") is not None else math.pi
        joints[j.get("name")] = {"xyz": xyz, "rpy": rpy, "axis": axis, "lo": lo, "hi": hi}
    return [joints[n] for n in CHAIN]


class PiperKinematics:
    def __init__(self, urdf_path=URDF_PATH):
        self.chain = load_chain(urdf_path)
        self.lo = np.array([j["lo"] for j in self.chain])
        self.hi = np.array([j["hi"] for j in self.chain])

    def fk(self, q):
        T = np.eye(4)
        for j, a in zip(self.chain, q):
            o = np.eye(4)
            o[:3, :3] = _rpy_to_mat(*j["rpy"])
            o[:3, 3] = j["xyz"]
            ax = np.asarray(j["axis"], dtype=float)
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)
            J = np.eye(4)
            J[:3, :3] = R
            T = T @ o @ J
        return T

    def ik(self, pos, q0=None, ori=None, iters=200, damping=0.05, w_ori=0.0, tol=1e-4):
        q = np.clip(np.asarray(q0 if q0 is not None else [0.0, 1.4, -0.8, 0.0, 0.3, -1.8], dtype=float), self.lo, self.hi)
        pos = np.asarray(pos, dtype=float)
        tgt_R = None if ori is None else np.asarray(ori, dtype=float)
        eps = 1e-6
        for _ in range(iters):
            T = self.fk(q)
            e_p = pos - T[:3, 3]
            J = np.zeros((6, 6))
            for i in range(6):
                dq = q.copy()
                dq[i] += eps
                Ti = self.fk(dq)
                J[:3, i] = (Ti[:3, 3] - T[:3, 3]) / eps
                J[3:, i] = _rot_log(T[:3, :3].T @ Ti[:3, :3]) / eps
            err = e_p
            if tgt_R is not None:
                err = np.concatenate([e_p, w_ori * _rot_log(T[:3, :3].T @ tgt_R)])
            if np.linalg.norm(e_p) < tol and (tgt_R is None or np.linalg.norm(_rot_log(T[:3, :3].T @ tgt_R)) < 1e-3):
                break
            Jw = J if tgt_R is not None else J[:3]
            if tgt_R is not None:
                Jw = np.vstack([J[:3], w_ori * J[3:]])
            step = Jw.T @ np.linalg.solve(Jw @ Jw.T + damping ** 2 * np.eye(Jw.shape[0]), err)
            q = np.clip(q + step, self.lo, self.hi)
        T = self.fk(q)
        return q, float(np.linalg.norm(pos - T[:3, 3])), T


def _rot_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = math.acos(c)
    if th < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th / (2 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def validate_against_sdk():
    from piper_sdk.kinematics import C_PiperForwardKinematics
    kin = PiperKinematics()
    rng = np.random.default_rng(0)
    for flag in (0x00, 0x01):
        sdk = C_PiperForwardKinematics(flag)
        errs = []
        for _ in range(20):
            q = rng.uniform(kin.lo, kin.hi)
            ref = np.array(sdk.CalFK(q.tolist())[5][:3]) / 1000.0
            got = kin.fk(q)[:3, 3]
            errs.append(np.linalg.norm(ref - got))
        print("sdk_dh_offset=0x%02x  mean_err=%.5f m  max_err=%.5f m" % (flag, np.mean(errs), np.max(errs)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--home", action="store_true")
    args = ap.parse_args()
    if args.validate:
        validate_against_sdk()
    if args.home:
        kin = PiperKinematics()
        q = [-0.027, 1.426, -0.763, 0.087, 0.082, -1.871]
        T = kin.fk(q)
        print("home xyz(mm)", np.round(T[:3, 3] * 1000, 1))
        q2, err, T2 = kin.ik(T[:3, 3], q0=[0.0, 1.0, -1.0, 0.0, 0.5, -1.8])
        print("ik_err_mm", round(err * 1000, 3), "q", np.round(q2, 3))
