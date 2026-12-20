"""Probe grasp: try small XY offsets around the grounded cube anchor until the gripper
stalls on the cube (live opening > 15 mm), then place it on the silver target."""

import sys
import time

import cv2
import numpy as np
import pyrealsense2 as pyrs

sys.path.insert(0, "/home/s10orin/piper_pickup_deploy/mycode")
sys.path.insert(0, "/home/s10orin/lerobot/src/lerobot/scripts")
import piper_run_policy as P
from piper_ik import PiperKinematics
from piper_rua_agent import ABOVE_H, CLOSE_M, CUBE_CENTROID_BIAS, GRASP_H, OPEN_M, TABLE_Z, grab, ground
from vision_geo import EyeInHand

SERIAL = "<D435I_SERIAL>"
R_GRASP = cv2.Rodrigues(np.array([-2.2444, 1.7091, -0.5543]))[0]
TOOL_OFF = 0.1358 * R_GRASP[:, 2]
OBS_Q = [float(a + b) for a, b in zip(P.HOME_RAD, (0.0, -0.25, 0.0, 0.0, 0.35, 0.0))]
OBS_CANDS = [
    OBS_Q,
    [float(a + b) for a, b in zip(P.HOME_RAD, (0.0, 0.20, 0.20, 0.0, -0.45, 0.0))],
    [float(a + b) for a, b in zip(P.HOME_RAD, (-0.35, -0.15, 0.0, 0.0, 0.25, 0.0))],
    [float(a + b) for a, b in zip(P.HOME_RAD, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))],
]
OFFSETS = [(0.0, 0.0), (0.0, -0.015), (0.01, -0.01), (0.01, 0.0), (-0.01, -0.01), (0.0, 0.015),
           (0.015, -0.015), (0.015, 0.0), (-0.015, -0.01), (0.0, -0.025), (0.02, -0.01)]


class Robot:
    def __init__(self, bus, kin, eye, pipe):
        self.bus, self.kin, self.eye, self.pipe = bus, kin, eye, pipe
        self.q, self.g = P.read_rad(bus)

    def move_ee(self, x, y, z):
        q_t, err, _ = self.kin.ik(np.array([x, y, z]), q0=self.q, ori=R_GRASP, w_ori=0.35)
        if err > 0.005:
            raise RuntimeError("ik err %.4f at %s" % (err, (x, y, z)))
        P.slow_move(self.bus, q_t.tolist(), self.g, 0.3, 30)
        time.sleep(0.15)
        self.q, live_g = P.read_rad(self.bus)
        terr = max(abs(a - b) for a, b in zip(self.q, q_t))
        if terr > 0.10:
            raise RuntimeError("tracking err %.3f" % terr)
        return live_g

    def move_anchor(self, anchor, h):
        return self.move_ee(anchor[0] - TOOL_OFF[0], anchor[1] - TOOL_OFF[1], TABLE_Z + h)

    def grip(self, val):
        self.g = val
        cur, _ = P.read_rad(self.bus)
        P.send(self.bus, cur, val, 30)
        time.sleep(0.8)
        _, live = P.read_rad(self.bus)
        return live

    def goto(self, q_t, grip=None, spd=20):
        P.slow_move(self.bus, q_t, self.g if grip is None else grip, 0.2, spd)
        time.sleep(0.3)
        self.q, _ = P.read_rad(self.bus)

    def ground_obj(self, query):
        img = None
        res = None
        for _ in range(6):
            img = grab(self.pipe)
            res = ground(query, img)
            if res is not None:
                break
            time.sleep(0.15)
        if res is None:
            return None, None
        u, v, area, comp = res
        ys, xs = np.nonzero(comp)
        clipped = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= 638 or ys.max() >= 478
        step = max(1, len(xs) // 400)
        pts = self.eye.pixels_to_plane(xs[::step].astype(float), ys[::step].astype(float), self.q)
        keep = (pts[:, 0] <= 0.55) & (pts[:, 0] >= 0.15) & (np.abs(pts[:, 1]) <= 0.28)
        if not keep.any():
            return None, None
        ax, ay = float(pts[keep, 0].mean()), float(pts[keep, 1].mean())
        if "orange" in query or "cube" in query:
            ax -= CUBE_CENTROID_BIAS[0]
            ay -= CUBE_CENTROID_BIAS[1]
        return (ax, ay), (u, v, area, clipped)


def main():
    kin, eye = PiperKinematics(), EyeInHand()
    bus = P.make_bus("can0")
    time.sleep(1.5)
    if not P.enabled(bus, settle_s=3.0):
        print("ENABLING in 3s", flush=True)
        time.sleep(3)
        bus.connect(enable=True)
    pipe = pyrs.pipeline()
    cfg = pyrs.config()
    cfg.enable_device(SERIAL)
    cfg.enable_stream(pyrs.stream.color, 640, 480, pyrs.format.bgr8, 30)
    pipe.start(cfg)
    t0 = time.time()
    while time.time() - t0 < 2.0:
        grab(pipe)

    r = Robot(bus, kin, eye, pipe)

    def find_cube():
        fallback = None
        for obs in OBS_CANDS:
            r.grip(0.038)
            r.goto(obs)
            c, info = r.ground_obj("orange cube")
            print("   obs -> cube", None if c is None else np.round(c, 4), info, flush=True)
            if c is not None:
                if info is not None and not info[3]:
                    return obs, c
                if fallback is None:
                    fallback = (obs, c)
        return fallback if fallback is not None else (None, None)

    try:
        P.go_home(bus)
        if abs(r.g - 0.038) > 0.01:
            r.grip(0.038)
        obs0, cube = find_cube()
        if cube is None:
            print("CUBE_NOT_FOUND")
            return
        silver, sinfo = r.ground_obj("silver object")
        print("SILVER ground", np.round(silver, 4), "info", sinfo, flush=True)
        if silver is None:
            print("SILVER_GROUND_FAILED")
            return

        success = None
        for k, (dx, dy) in enumerate(OFFSETS):
            if k > 0:
                obs, cube = find_cube()
                if cube is None:
                    print("trial %d cube lost" % k)
                    break
            tgt = (cube[0] + dx, cube[1] + dy)
            print("trial %d OFF=(%+.3f,%+.3f) tgt=(%.4f,%.4f)" % (k, dx, dy, tgt[0], tgt[1]), flush=True)
            r.grip(OPEN_M)
            r.move_anchor(tgt, ABOVE_H)
            r.move_anchor(tgt, GRASP_H)
            live = r.grip(CLOSE_M)
            print("   close live_grip=%.4f" % live, flush=True)
            if live > 0.015:
                success = (dx, dy, live)
                break
            r.grip(OPEN_M)
            r.move_anchor(tgt, ABOVE_H)
        if success is None:
            print("NO_GRASP_SUCCESS")
            return
        print("GRASP_SUCCESS", success, flush=True)
        r.move_anchor((cube[0] + success[0], cube[1] + success[1]), 0.30)
        print("   lift live_grip=%.4f" % P.read_rad(bus)[1], flush=True)
        r.move_anchor(silver, 0.30)
        r.move_anchor(silver, 0.17)
        print("   release live_grip_before=%.4f" % P.read_rad(bus)[1], flush=True)
        r.grip(OPEN_M)
        r.move_anchor(silver, 0.30)
        print("PLACED", flush=True)
    finally:
        try:
            P.slow_move(bus, P.HOME_RAD, r.g, 0.15, 20)
        except Exception as exc:
            print("HOME_FAILED", exc)
        pipe.stop()
        print("DONE", flush=True)


if __name__ == "__main__":
    main()
