"""Fit warped-pixel -> Piper base XY from demos: (cube pixel at grasp) vs (link6 FK XY at same frame)."""

import glob
import sys

import cv2
import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, "/home/s10orin/piper_pickup_deploy/mycode")
from piper_ik import PiperKinematics

ROOT = "/home/s10orin/datasets/orange_cube_to_silver"
JOINT_FACTOR = 57324.840764
KIN = PiperKinematics()


def orange_blob(arr):
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (5, 120, 120), (20, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 800:
        return None
    return int(st[i, cv2.CC_STAT_AREA]), float(cen[i][0]), float(cen[i][1])


def fit_homography(pix, xy):
    A = []
    for (u, v), (x, y) in zip(pix, xy):
        A.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
        A.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
    A = np.asarray(A)
    _, _, vt = np.linalg.svd(A)
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def apply_h(h, pix):
    p = np.hstack([pix, np.ones((len(pix), 1))]) @ h.T
    return p[:, :2] / p[:, 2:3]


def main():
    ds = LeRobotDataset("s10orin/orange_cube_to_silver", root=ROOT)
    files = sorted(glob.glob(ROOT + "/data/chunk-*/*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print("parquet rows", len(df), "cols", list(df.columns)[:8])
    grip = np.stack(df["action"].values)[:, 6]
    ep_idx = df["episode_index"].values

    pairs = []
    for ep in range(ds.num_episodes):
        rows = np.where(ep_idx == ep)[0]
        gs = np.stack(df["observation.state"].values)[rows, 6] / 1e6
        close = None
        for k in range(5, len(rows) - 15):
            if np.mean(gs[max(0, k - 15):k - 4]) > 0.045 and np.all((gs[k:k + 12] >= 0.030) & (gs[k:k + 12] <= 0.040)):
                close = k
                break
        if close is None:
            print("ep%2d no sustained closed plateau" % ep)
            continue
        cand = None
        for off in range(0, 45):
            for k in (close - off, close + off):
                if 0 <= k < len(rows):
                    idx = int(rows[k])
                    img = ds[idx]["observation.images.d435i"]
                    arr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    b = orange_blob(arr)
                    if b is not None:
                        cand = (idx, k, b)
                        break
            if cand:
                break
        if cand is None:
            print("ep%2d contact_f%4d no cube detected nearby" % (ep, close))
            continue
        idx, k, (area, u, v) = cand
        st = np.asarray(ds[idx]["observation.state"])
        q = np.asarray(st[:6], dtype=float) / JOINT_FACTOR
        T = KIN.fk(q)
        X, Y = float(T[0, 3]), float(T[1, 3])
        pairs.append((ep, k, u, v, area, X, Y))
        print("ep%2d f%4d pix=(%6.1f,%6.1f) area=%5d ee_xy=(%+.4f,%+.4f)" % (ep, k, u, v, area, X, Y))

    A = np.array(pairs)
    pix = A[:, 2:4]
    xy = A[:, 5:7]
    h = fit_homography(pix, xy)
    pred = apply_h(h, pix)
    err = np.linalg.norm(pred - xy, axis=1)
    print("pairs", len(pairs), "homography err: mean %.4f m  max %.4f m  p90 %.4f m" % (err.mean(), err.max(), np.percentile(err, 90)))
    np.save("/home/s10orin/piper_pickup_deploy/mycode/pix2base_h.npy", h)
    np.save("/home/s10orin/piper_pickup_deploy/mycode/pix2base_pairs.npy", A)
    print("H=\n", np.round(h, 3))


if __name__ == "__main__":
    main()
