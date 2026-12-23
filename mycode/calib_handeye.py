"""Eye-in-hand calibration with an AprilTag 36h11 marker (default id 0, 0.10 m edge).

Moves the arm through a set of small pose offsets around HOME, detects the tag in the
wrist camera at each pose, solves T_link6_cam with cv2.calibrateHandEye and refines it
by minimising the reprojection error of the (static) tag corners over all poses.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
import torch

sys.path.insert(0, "/home/s10orin/piper_pickup_deploy/mycode")
sys.path.insert(0, "/home/s10orin/lerobot/src/lerobot/scripts")
import piper_run_policy as P
from piper_ik import PiperKinematics, _rpy_to_mat

SERIAL = "<D435I_SERIAL>"
OUT = str(Path(__file__).resolve().with_name("eye_in_hand.npz"))

POSES = [
    (0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
    (0.10, 0.00, 0.00, 0.00, 0.00, 0.00),
    (-0.10, 0.00, 0.00, 0.00, 0.00, 0.00),
    (0.10, 0.08, 0.05, 0.00, 0.10, 0.00),
    (-0.10, 0.08, 0.05, 0.00, -0.10, 0.00),
    (0.10, -0.08, 0.05, 0.00, 0.10, 0.00),
    (-0.10, -0.08, 0.05, 0.00, -0.10, 0.00),
    (0.00, 0.10, 0.10, 0.00, 0.00, 0.15),
    (0.00, -0.10, -0.08, 0.00, 0.00, -0.15),
    (0.08, 0.05, 0.10, 0.10, 0.08, 0.20),
    (-0.08, 0.05, 0.10, -0.10, -0.08, -0.20),
    (0.12, 0.03, 0.00, 0.00, -0.12, 0.00),
    (-0.12, 0.03, 0.00, 0.00, 0.12, 0.00),
    (0.00, 0.13, 0.00, 0.15, 0.00, 0.00),
    (0.00, -0.13, 0.00, -0.15, 0.00, 0.00),
]


def open_cam():
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(SERIAL)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipe.start(cfg)
    intr = pipe.get_active_profile().get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
    return pipe, K


def grab(pipe):
    for _ in range(5):
        frames = pipe.wait_for_frames(2000)
        c = frames.get_color_frame()
        if c:
            return np.asanyarray(c.get_data()).copy()
    raise RuntimeError("no color frame")


def detect_tag(img, detector, want_id):
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None, []
    found = [int(i) for i in ids.ravel()]
    for i, idx in enumerate(found):
        if want_id is None or idx == want_id:
            return corners[i].reshape(4, 2).astype(np.float64), found
    return None, found


def rotvec_to_mat(r):
    return cv2.Rodrigues(np.asarray(r, dtype=np.float64).reshape(3, 1))[0]


def mat_to_rotvec(R):
    return cv2.Rodrigues(np.asarray(R, dtype=np.float64))[0].reshape(3)


def se3(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def make_detector():
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())


def tag_obj_points(size):
    # aruco corners are TL,TR,BR,BL (clockwise, y-down pixels); SOLVEPNP_IPPE_SQUARE expects
    # the same order in a y-up marker frame: (-h,h),(h,h),(h,-h),(-h,-h)
    h = size / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


def project_points(pts_cam, K):
    p = pts_cam @ K.T
    return p[:, :2] / p[:, 2:3]


def solve_calibration(qs, corners, K, tag_size, kin):
    obj = tag_obj_points(tag_size)
    N = len(qs)
    Rg2b, tg2b, Rt2c, tt2c = [], [], [], []
    Tb6 = []
    pnp_err = []
    for i in range(N):
        ok, rvec, tvec = cv2.solvePnP(obj, corners[i], K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        R_t2c = rotvec_to_mat(rvec)
        t_t2c = tvec.reshape(3)
        Rt2c.append(R_t2c)
        tt2c.append(t_t2c)
        proj = project_points(obj @ R_t2c.T + t_t2c, K)
        pnp_err.append(float(np.sqrt(((proj - corners[i]) ** 2).sum(axis=1).mean())))
        T = kin.fk(qs[i])
        Tb6.append(T)
        Rg2b.append(T[:3, :3])
        tg2b.append(T[:3, 3])
    print("solvePnP rms px: mean %.2f max %.2f" % (np.mean(pnp_err), np.max(pnp_err)))

    methods = [("TSAI", cv2.CALIB_HAND_EYE_TSAI), ("PARK", cv2.CALIB_HAND_EYE_PARK), ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD),
               ("ANDREFF", cv2.CALIB_HAND_EYE_ANDREFF), ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS)]
    best = None
    for name, m in methods:
        try:
            Rc2g, tc2g = cv2.calibrateHandEye(Rg2b, tg2b, Rt2c, tt2c, method=m)
        except cv2.error as exc:
            print("%-10s FAILED %s" % (name, str(exc).splitlines()[-1][:80]))
            continue
        T6c = se3(Rc2g, tc2g.reshape(3))
        # the tag is static in the base frame: its pose seen through each arm pose must agree
        tb_t = [Tb6[i] @ T6c @ se3(Rt2c[i], tt2c[i]) for i in range(N)]
        ts = np.array([T[:3, 3] for T in tb_t])
        spread = float(np.linalg.norm(ts - ts.mean(axis=0), axis=1).mean())
        print("%-10s board-pos spread %.4f m  board_xyz %s" % (name, spread, np.round(ts.mean(axis=0), 4)))
        if best is None or spread < best[0]:
            best = (spread, name, T6c, tb_t)
    spread, name, T6c, tb_t = best
    print("CHOSEN", name)
    T_bt = tb_t[0]
    return T6c, T_bt, obj, Tb6


def refine(qs, corners, K, T6c, T_bt, obj, Tb6):
    K_t = torch.tensor(K, dtype=torch.float64)
    obj_t = torch.tensor(obj, dtype=torch.float64)
    corners_t = torch.tensor(np.asarray(corners), dtype=torch.float64)
    rvec = torch.nn.Parameter(torch.tensor(mat_to_rotvec(T6c[:3, :3]), dtype=torch.float64))
    tvec = torch.nn.Parameter(torch.tensor(T6c[:3, 3], dtype=torch.float64))
    rb = torch.nn.Parameter(torch.tensor(mat_to_rotvec(T_bt[:3, :3]), dtype=torch.float64))
    tb = torch.nn.Parameter(torch.tensor(T_bt[:3, 3], dtype=torch.float64))
    Tb6_t = [torch.tensor(T, dtype=torch.float64) for T in Tb6]

    def rod(r):
        x, y, z = r[0], r[1], r[2]
        Kx = torch.stack([torch.stack([torch.zeros_like(x), -z, y]),
                          torch.stack([z, torch.zeros_like(x), -x]),
                          torch.stack([-y, x, torch.zeros_like(x)])])
        th = torch.sqrt(x * x + y * y + z * z + 1e-16)
        return torch.eye(3, dtype=r.dtype) + (torch.sin(th) / th) * Kx + ((1 - torch.cos(th)) / (th * th)) * (Kx @ Kx)

    def loss_fn():
        T6c_t = torch.eye(4, dtype=torch.float64)
        T6c_t[:3, :3] = rod(rvec)
        T6c_t[:3, 3] = tvec
        Tbt_t = torch.eye(4, dtype=torch.float64)
        Tbt_t[:3, :3] = rod(rb)
        Tbt_t[:3, 3] = tb
        tot = torch.zeros((), dtype=torch.float64)
        for i in range(len(qs)):
            Tbc = Tb6_t[i] @ T6c_t
            Rcb = Tbc[:3, :3].T
            tcb = -Rcb @ Tbc[:3, 3]
            Rct = Rcb @ Tbt_t[:3, :3]
            tct = Rcb @ Tbt_t[:3, 3] + tcb
            Pc = obj_t @ Rct.T + tct
            uv = torch.stack([K_t[0, 0] * Pc[:, 0] / Pc[:, 2] + K_t[0, 2], K_t[1, 1] * Pc[:, 1] / Pc[:, 2] + K_t[1, 2]], dim=1)
            tot = tot + ((uv - corners_t[i]) ** 2).sum()
        return tot / (len(qs) * 4 * 2)

    with torch.no_grad():
        before = float(torch.sqrt(loss_fn()))
    opt = torch.optim.Adam([rvec, tvec, rb, tb], lr=0.005)
    for _ in range(800):
        opt.zero_grad()
        l = loss_fn()
        l.backward()
        opt.step()
    with torch.no_grad():
        after = float(torch.sqrt(loss_fn()))
        print("REFINE rms px %.2f -> %.2f" % (before, after))
        t6c = se3(rod(rvec).numpy(), tvec.detach().numpy())
        tbt = se3(rod(rb).numpy(), tb.detach().numpy())
    return t6c, tbt


def finish(qs, corners, K, args, kin):
    qs = np.asarray(qs)
    T6c0, Tbt0, obj, Tb6 = solve_calibration(qs, corners, K, args.tag_size, kin)
    T6c, Tbt = refine(qs, corners, K, T6c0, Tbt0, obj, Tb6)
    rvec = mat_to_rotvec(T6c[:3, :3])
    tvec = T6c[:3, 3]
    print("T_link6_cam rvec", np.round(rvec, 4), "tvec(m)", np.round(tvec, 4))
    print("board in base frame xyz(m)", np.round(Tbt[:3, 3], 4), "rvec", np.round(mat_to_rotvec(Tbt[:3, :3]), 3))
    np.savez(args.out, rvec=rvec, tvec=tvec, K=K, board_rvec=mat_to_rotvec(Tbt[:3, :3]), board_tvec=Tbt[:3, 3],
             tag_size=args.tag_size, n_views=len(qs))
    print("SAVED", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default="can0")
    ap.add_argument("--tag-id", type=int, default=0)
    ap.add_argument("--tag-size", type=float, default=0.10)
    ap.add_argument("--dry-run", action="store_true", help="only grab one frame at the current pose and report tag detection")
    ap.add_argument("--raw", default="", help="re-solve from a saved calib_raw.npz without moving the arm")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    if args.raw:
        d = np.load(args.raw)
        finish(d["qs"], list(d["corners"]), d["K"], args, PiperKinematics())
        return

    detector = make_detector()
    pipe, K = open_cam()
    print("K", np.round(K, 2).tolist())

    if args.dry_run:
        img = grab(pipe)
        c, ids = detect_tag(img, detector, args.tag_id)
        cv2.imwrite("/tmp/calib_dry.jpg", img)
        print("TAG_FOUND", c is not None, "ids_seen", ids, "saved /tmp/calib_dry.jpg")
        pipe.stop()
        return

    kin = PiperKinematics()
    bus = P.make_bus(args.can)
    time.sleep(1.5)
    if not P.enabled(bus):
        print("ENABLING in 3s -- keep clear, hand on e-stop", flush=True)
        time.sleep(3)
        if not bus.connect(enable=True):
            print("ENABLE_FAILED")
            return
    print("ARM_ENABLED", P.enabled(bus), flush=True)
    P.go_home(bus)

    qs, corners = [], []
    try:
        for idx, off in enumerate(POSES):
            target = [float(a + b) for a, b in zip(P.HOME_RAD, off)]
            target = [min(max(v, lo), hi) for v, lo, hi in zip(target, kin.lo, kin.hi)]
            P.slow_move(bus, target, P.HOME_GRIPPER_M, 0.25, 25)
            time.sleep(0.4)
            q_live, _ = P.read_rad(bus)
            got = None
            for _ in range(8):
                img = grab(pipe)
                c, ids = detect_tag(img, detector, args.tag_id)
                if c is not None:
                    got = c
                    cv2.imwrite("/tmp/calib_%02d.jpg" % idx, img)
                    break
                time.sleep(0.15)
            if got is None:
                print("pose %2d NO_TAG (ids seen %s)" % (idx, ids), flush=True)
                continue
            qs.append(q_live)
            corners.append(got)
            print("pose %2d ok (total %d)" % (idx, len(qs)), flush=True)
    finally:
        print("RETURNING_TO_HOME", flush=True)
        P.go_home(bus)
        pipe.stop()

    if len(qs) < 6:
        print("TOO_FEW_DETECTIONS", len(qs))
        return
    qs = np.array(qs)
    np.savez("/tmp/calib_raw.npz", qs=qs, corners=np.array(corners), K=K)
    print("RAW_SAVED /tmp/calib_raw.npz", flush=True)
    finish(qs, corners, K, args, kin)


if __name__ == "__main__":
    main()
