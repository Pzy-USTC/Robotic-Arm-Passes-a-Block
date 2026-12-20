"""Pick the orange cube, find an open palm with MediaPipe, hold the cube above it and release."""

import sys
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import pyrealsense2 as pyrs

HAND_MODEL = "/home/s10orin/models/hand_landmarker.task"

sys.path.insert(0, "/home/s10orin/piper_pickup_deploy/mycode")
sys.path.insert(0, "/home/s10orin/lerobot/src/lerobot/scripts")
import piper_run_policy as P
from piper_rua_agent import ABOVE_H, CLOSE_M, GRASP_H, OPEN_M, TABLE_Z, grab_rgbd, ground, open_rgbd
from vision_geo import EyeInHand

R_GRASP = cv2.Rodrigues(np.array([-2.2444, 1.7091, -0.5543]))[0]
TOOL_OFF = 0.1358 * R_GRASP[:, 2]
OBS_Q = [float(a + b) for a, b in zip(P.HOME_RAD, (0.0, -0.25, 0.0, 0.0, 0.35, 0.0))]


def main():
    eye = EyeInHand()
    kin = eye.kin
    hands = mp_vision.HandLandmarker.create_from_options(mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=mp_vision.RunningMode.IMAGE, num_hands=1))
    bus = P.make_bus("can0")
    time.sleep(1.5)
    if not P.enabled(bus, settle_s=3.0):
        print("ENABLING in 3s", flush=True)
        time.sleep(3)
        bus.connect(enable=True)
    pipe, align, dscale = open_rgbd()
    t0 = time.time()
    while time.time() - t0 < 2.0:
        grab_rgbd(pipe, align, dscale)
    q = P.read_rad(bus)[0]
    grip = 0.038

    def move(x, y, z, spd=0.3, rate=30):
        nonlocal q
        qt, err, _ = kin.ik(np.array([x, y, z]), q0=q, ori=R_GRASP, w_ori=0.35)
        if err > 0.006:
            raise RuntimeError("ik err %.1fmm" % (err * 1000))
        P.slow_move(bus, qt.tolist(), grip, spd, rate)
        time.sleep(0.15)
        q = P.read_rad(bus)[0]

    def setg(v):
        nonlocal grip
        grip = v
        P.send(bus, q, v, 30)
        time.sleep(0.9)
        return P.read_rad(bus)[1]

    def move_tip(tx, ty, tz, **kw):
        move(tx - TOOL_OFF[0], ty - TOOL_OFF[1], tz, **kw)

    def palm_base(qq):
        img, depth = grab_rgbd(pipe, align, dscale)
        res = hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        if not res.hand_landmarks:
            return None, img
        lm = res.hand_landmarks[0][9]
        u, v = lm.x * 640.0, lm.y * 480.0
        zs = []
        for p in res.hand_landmarks[0]:
            pz = float(depth[min(479, max(0, int(p.y * 480))), min(639, max(0, int(p.x * 640)))])
            if 0.05 < pz < 1.5:
                zs.append(pz)
        if not zs:
            return None, img
        z = float(np.min(zs))
        if not (0.05 < z < 1.5):
            return None, img
        K = eye.K
        pc = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
        T = eye.T_base_cam(qq)
        return T[:3, :3] @ pc + T[:3, 3], img

    try:
        c = None
        for off in [(0.0, -0.25, 0.0, 0.0, 0.35, 0.0), (0.0, 0.20, 0.20, 0.0, -0.45, 0.0),
                    (-0.35, -0.15, 0.0, 0.0, 0.25, 0.0), (0.35, -0.15, 0.0, 0.0, 0.25, 0.0),
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.35, 0.0, 0.0, 0.0, 0.0, 0.0),
                    (-0.35, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0, -0.45, 0.0, 0.0, 0.50, 0.0)]:
            ql = [float(a + b) for a, b in zip(P.HOME_RAD, off)]
            P.slow_move(bus, ql, grip, 0.25, 25)
            time.sleep(0.4)
            q = P.read_rad(bus)[0]
            for _ in range(3):
                img, depth = grab_rgbd(pipe, align, dscale)
                g = ground("orange cube", img)
                if g is not None:
                    res3 = eye.top_face_center(g[3], depth, q)
                    if res3 is not None:
                        c = res3[0]
                        break
                time.sleep(0.15)
            if c is not None:
                print("cube found at look", off, np.round(c, 4), flush=True)
                break
        if c is None:
            print("NO_CUBE")
            return
        print("cube", np.round(c, 4), flush=True)
        move_tip(c[0], c[1], TABLE_Z + ABOVE_H)
        setg(OPEN_M)
        move_tip(c[0], c[1], TABLE_Z + GRASP_H)
        lg = setg(CLOSE_M)
        print("close live_grip=%.4f" % lg, flush=True)
        if lg < 0.012:
            print("MISS")
            return
        move_tip(c[0], c[1], TABLE_Z + 0.30)
        print("HOLDING cube, waiting for hand...", flush=True)
        prev = None
        t0 = time.time()
        looks = [(0.0, -0.32, 0.0, 0.0, 0.45, 0.0), (0.35, -0.25, 0.0, 0.0, 0.35, 0.0),
                 (-0.35, -0.25, 0.0, 0.0, 0.35, 0.0), (0.0, 0.0, 0.0, 0.0, 0.60, 0.0), (0.0, -0.45, 0.0, 0.0, 0.50, 0.0)]
        level = 0
        while time.time() - t0 < 300:
            pb, _ = palm_base(q)
            if pb is None:
                prev = None
                print("  no hand", flush=True)
                time.sleep(0.8)
                if not looks:
                    level += 1
                    if level > 4:
                        print("  look-around exhausted", flush=True)
                        break
                    print("  raise level", level, flush=True)
                    looks = [(0.0, -0.25 - 0.08 * level, 0.0, 0.0, 0.35 + 0.08 * level, 0.0),
                             (0.35, -0.25 - 0.08 * level, 0.0, 0.0, 0.35 + 0.08 * level, 0.0),
                             (-0.35, -0.25 - 0.08 * level, 0.0, 0.0, 0.35 + 0.08 * level, 0.0),
                             (0.0, -0.20 - 0.08 * level, 0.0, 0.0, 0.55 + 0.08 * level, 0.0)]
                off = looks.pop(0)
                ql = [float(a + b) for a, b in zip(P.HOME_RAD, off)]
                P.slow_move(bus, ql, grip, 0.25, 25)
                time.sleep(0.3)
                q = P.read_rad(bus)[0]
                print("  look-around ->", off, flush=True)
                continue
            print("  palm at (%.3f, %.3f, %.3f)" % tuple(pb), flush=True)
            if prev is not None and np.linalg.norm(pb[:2] - prev[:2]) < 0.03:
                tx, ty = float(pb[0]), float(pb[1])
                if 0.20 < tx < 0.55 and -0.30 < ty < 0.30 and 0.02 < pb[2] < 0.40:
                    tz = min(pb[2] + 0.07, TABLE_Z + 0.42)   # cube/fingertip height above base frame
                    print("HANDOVER -> (%.3f, %.3f, tip_z=%.3f)" % (tx, ty, tz), flush=True)
                    # move_tip expects link6 z, so add the fingertip offset back
                    move_tip(tx, ty, tz - TOOL_OFF[2], spd=0.15, rate=15)
                    time.sleep(1.2)
                    setg(OPEN_M)
                    move_tip(tx, ty, tz - TOOL_OFF[2] + 0.08, spd=0.2, rate=20)
                    print("HANDOVER_DONE", flush=True)
                    return
            prev = pb
            time.sleep(0.5)
        print("HAND_TIMEOUT")
    except Exception as exc:
        print("ABORT:", type(exc).__name__, exc)
    finally:
        try:
            P.slow_move(bus, P.HOME_RAD, grip, 0.15, 20)
        except Exception:
            pass
        pipe.stop()
        print("DONE", flush=True)


if __name__ == "__main__":
    main()
