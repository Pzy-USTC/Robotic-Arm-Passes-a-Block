"""Vision search for the orange cube: walk the arm through observer poses and colour-detect."""

import sys
import time

import cv2
import numpy as np
import pyrealsense2 as pyrs

sys.path.insert(0, "/home/s10orin/piper_pickup_deploy/mycode")
sys.path.insert(0, "/home/s10orin/lerobot/src/lerobot/scripts")
import piper_run_policy as P
from piper_rua_agent import grab, ground
from vision_geo import EyeInHand

SERIAL = "<D435I_SERIAL>"

# offsets from HOME: (dj1, dj2, dj3, dj4, dj5, dj6)
POSES = [
    (0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
    (0.00, 0.20, 0.00, 0.00, -0.25, 0.00),
    (0.00, 0.20, 0.20, 0.00, -0.45, 0.00),
    (0.35, 0.00, 0.00, 0.00, 0.00, 0.00),
    (0.35, 0.20, 0.20, 0.00, -0.45, 0.00),
    (-0.35, 0.00, 0.00, 0.00, 0.00, 0.00),
    (-0.35, 0.20, 0.20, 0.00, -0.45, 0.00),
    (0.70, 0.00, 0.00, 0.00, 0.00, 0.00),
    (-0.70, 0.00, 0.00, 0.00, 0.00, 0.00),
    (0.00, -0.25, 0.00, 0.00, 0.35, 0.00),
    (0.35, -0.15, 0.00, 0.00, 0.25, 0.00),
    (-0.35, -0.15, 0.00, 0.00, 0.25, 0.00),
]


def main():
    eye = EyeInHand()
    bus = P.make_bus("can0")
    time.sleep(1.5)
    if not P.enabled(bus, settle_s=3.0):
        print("ARM_NOT_ENABLED -> enabling in 3s", flush=True)
        time.sleep(3)
        if not bus.connect(enable=True):
            print("ENABLE_FAILED")
            return
    print("ARM_ENABLED", flush=True)

    pipe = pyrs.pipeline()
    cfg = pyrs.config()
    cfg.enable_device(SERIAL)
    cfg.enable_stream(pyrs.stream.color, 640, 480, pyrs.format.bgr8, 30)
    pipe.start(cfg)
    t0 = time.time()
    while time.time() - t0 < 2.0:
        grab(pipe)

    found = None
    try:
        for idx, off in enumerate(POSES):
            target = [float(a + b) for a, b in zip(P.HOME_RAD, off)]
            P.slow_move(bus, target, 0.038, 0.25, 25)
            time.sleep(0.5)
            q, _ = P.read_rad(bus)
            img = None
            hit = None
            for _ in range(6):
                img = grab(pipe)
                g = ground("orange cube", img)
                if g is not None and g[2] >= 300:
                    hit = g
                    break
                time.sleep(0.15)
            if hit is None:
                print("pose %2d off=%s NO_CUBE" % (idx, off), flush=True)
                continue
            u, v, area, comp = hit
            ys, xs = np.nonzero(comp)
            P3 = eye.pixels_to_plane(xs[::max(1, len(xs) // 300)].astype(float), ys[::max(1, len(ys) // 300)].astype(float), q)
            clipped = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= 638 or ys.max() >= 478
            print("pose %2d off=%s FOUND pixel=(%.1f,%.1f) area=%d clipped=%s XY=(%.4f,%.4f)" % (idx, off, u, v, area, clipped, P3[:, 0].mean(), P3[:, 1].mean()), flush=True)
            cv2.imwrite("/tmp/search_%02d.jpg" % idx, img)
            if found is None or (not clipped and found[0]):
                found = (clipped, idx, P3[:, 0].mean(), P3[:, 1].mean())
        print("SEARCH_RESULT", found, flush=True)
    finally:
        P.slow_move(bus, P.HOME_RAD, 0.038, 0.15, 20)
        pipe.stop()
        print("AT_HOME", flush=True)


if __name__ == "__main__":
    main()
