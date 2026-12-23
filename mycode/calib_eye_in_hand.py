"""Eye-in-hand calibration for the wrist D435i: solve T_link6_cam + table z from demo grasp pairs.

For each demo we have (joint q, warped pixel (u,v) of the cube centre, cube XY in base frame
taken from FK of the grasp pose). Model: warped = H_fixed * project(K, T_base_6(q)^-1 * P_base).
"""

import glob
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, "/home/s10orin/piper_pickup_deploy/mycode")
from piper_ik import PiperKinematics, _rpy_to_mat

ROOT = "/home/s10orin/datasets/orange_cube_to_silver"
JOINT_FACTOR = 57324.840764
FX, FY, CX, CY = 604.58, 604.24, 329.0, 248.37
H_WARP = torch.tensor(np.load("/home/s10orin/piper_pickup_deploy/mycode/H_fixed.npy"), dtype=torch.float64)

KIN = PiperKinematics()


def rot_axis(axis, ang):
    a = torch.as_tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def fk_torch(q):
    T = torch.eye(4, dtype=torch.float64)
    for j, a in zip(KIN.chain, q):
        o = torch.eye(4, dtype=torch.float64)
        o[:3, :3] = torch.tensor(_rpy_to_mat(*j["rpy"]), dtype=torch.float64)
        o[:3, 3] = torch.tensor(j["xyz"], dtype=torch.float64)
        J = torch.eye(4, dtype=torch.float64)
        J[:3, :3] = rot_axis(j["axis"], a)
        T = T @ o @ J
    return T


def rodrigues(r):
    x, y, z = r[0], r[1], r[2]
    K = torch.stack([torch.stack([torch.zeros_like(x), -z, y]),
                     torch.stack([z, torch.zeros_like(x), -x]),
                     torch.stack([-y, x, torch.zeros_like(x)])])
    th = torch.sqrt(x * x + y * y + z * z + 1e-16)
    s = torch.sin(th) / th
    c = (1 - torch.cos(th)) / (th * th)
    return torch.eye(3, dtype=r.dtype) + s * K + c * (K @ K)


def load_data():
    ds = LeRobotDataset("s10orin/orange_cube_to_silver", root=ROOT)
    files = sorted(glob.glob(ROOT + "/data/chunk-*/*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    state = np.stack(df["observation.state"].values)
    ep_idx = df["episode_index"].values
    A = np.load("/home/s10orin/piper_pickup_deploy/mycode/pix2base_pairs.npy")
    qs, pixs, xys, areas = [], [], [], []
    for ep, f, u, v, area, X, Y in A:
        rows = np.where(ep_idx == int(ep))[0]
        q = state[rows[int(f)], :6] / JOINT_FACTOR
        qs.append(q)
        pixs.append([u, v])
        xys.append([X, Y])
        areas.append(area)
    # extra constraint from first frames: the cube never moves during an episode, so its
    # grasp-time XY is also its XY in the (different arm pose) first frame
    from calib_pixel2xy import orange_blob
    starts = [int(v) for v in ds.meta.episodes["dataset_from_index"]]
    for ep, f, u, v, area, X, Y in A:
        idx0 = starts[int(ep)]
        img = ds[idx0]["observation.images.d435i"]
        arr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        b = orange_blob(arr)
        if b is None:
            continue
        a0, u0, v0 = b
        qs.append(state[idx0, :6] / JOINT_FACTOR)
        pixs.append([u0, v0])
        xys.append([X, Y])
        areas.append(a0)
    return (torch.tensor(np.array(qs), dtype=torch.float64), torch.tensor(np.array(pixs), dtype=torch.float64),
            torch.tensor(np.array(xys), dtype=torch.float64), np.array(areas))


def forward(qs, xy, rvec, tvec, zc):
    R = rodrigues(rvec)
    T6c = torch.eye(4, dtype=torch.float64)
    T6c[:3, :3] = R
    T6c[:3, 3] = tvec
    P = torch.stack([xy[:, 0], xy[:, 1], zc * torch.ones_like(xy[:, 0]), torch.ones_like(xy[:, 0])], dim=1)
    out = []
    for i in range(len(qs)):
        Tb6 = fk_torch(qs[i])
        Tbc = Tb6 @ T6c
        Pc = (P[i][:3] - Tbc[:3, 3]) @ Tbc[:3, :3]
        pr = torch.stack([FX * Pc[0] / Pc[2] + CX, FY * Pc[1] / Pc[2] + CY, torch.ones((), dtype=torch.float64)])
        pw = H_WARP @ pr
        out.append(pw[:2] / pw[2])
    return torch.stack(out)


def main():
    qs, pix, xy, areas = load_data()
    fit = torch.tensor(areas >= 3000)
    print("pairs", len(qs), "fit", int(fit.sum()))
    best = None
    torch.manual_seed(0)
    for trial in range(12):
        rvec = torch.nn.Parameter(torch.tensor(np.random.default_rng(trial).uniform(-2.5, 2.5, 3), dtype=torch.float64))
        tvec = torch.nn.Parameter(torch.tensor(np.random.default_rng(trial + 100).uniform(-0.25, 0.25, 3), dtype=torch.float64))
        zc = torch.nn.Parameter(torch.tensor(0.05, dtype=torch.float64))
        opt = torch.optim.Adam([rvec, tvec, zc], lr=0.05)
        for _ in range(600):
            opt.zero_grad()
            err = torch.linalg.norm(forward(qs, xy, rvec, tvec, zc) - pix, dim=1)
            loss = (err[fit] ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            err = torch.linalg.norm(forward(qs, xy, rvec, tvec, zc) - pix, dim=1)
            rmse = float(torch.sqrt((err[fit] ** 2).mean()))
            print("trial %2d rmse_fit=%5.1f px  err_all max=%6.1f  zc=%.3f" % (trial, rmse, float(err.max()), float(zc)))
            if best is None or rmse < best[0]:
                best = (rmse, rvec.detach().clone(), tvec.detach().clone(), float(zc), err.detach().clone())
    rmse, rvec, tvec, zc, err = best
    print("BEST rmse=%.1f px zc=%.3f" % (rmse, zc))
    print("rvec", np.round(rvec.numpy(), 4), "tvec", np.round(tvec.numpy(), 4))
    print("per-pair px err", np.round(err.numpy(), 1), "areas", areas.astype(int))
    # Demo estimates lack the calibrated K and board pose needed by EyeInHand.
    np.savez(Path(__file__).with_name("eye_in_hand_demo.npz"), rvec=rvec.numpy(), tvec=tvec.numpy(), z_cube=zc,
             fx=FX, fy=FY, cx=CX, cy=CY)


if __name__ == "__main__":
    main()
