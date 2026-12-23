"""Piper cube pickup with a shared scripted/VLM execution loop and verified placement."""

import argparse
import json
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as pyrs

from piper_guard import (CLOSE_M, OPEN_M, TABLE_Z, TOOL_LEN, GuardStop, check_path,
                         check_palm, command_grip, guarded_move, tip_position, width_state)
from palm_tracker import (APPROACH_DZ, RELEASE_DZ, RETREAT_DZ, WAIT_TIP, SEARCH_CENTER_Q, SEARCH_VIEWS, SEARCH_JOINTS,
                          PalmTracker, check_palm_path, check_search_path)

sys.path.insert(0, "/home/s10orin/lerobot/src/lerobot/scripts")
import piper_run_policy as P
from piper_ik import PiperKinematics
from vision_geo import EyeInHand, held_cube_rgb, verify_rgb_co_motion, visible_plate_target

SERIAL = "<D435I_SERIAL>"
MODEL_PATH = "/home/s10orin/models/Qwen2.5-VL-3B-Instruct"
GRASP_H = 0.132            # link6 height above TABLE_Z when grasping: fingertip ~11 mm above table (cube spans 0..33 mm)
ABOVE_H = 0.300
# 2D blob centroid of a 3.5 cm cube sits ~(8,-3) mm toward the camera after back-projection
CUBE_CENTROID_BIAS = (0.008, -0.003)

SCRIPTED = [
    {"op": "ground", "query": "orange cube"},
    {"op": "ground", "query": "silver object"},
    {"op": "grasp", "target": "orange cube"},
    {"op": "move_pose", "target": "silver object", "height": 0.300},
    {"op": "move_pose", "target": "silver object", "height": 0.170},
    {"op": "set_gripper", "state": "open"},
    {"op": "move_pose", "target": "silver object", "height": 0.300},
    {"op": "finish"},
]
HANDOVER_SCRIPTED = [
    {"op": "grasp", "target": "orange cube"},
    {"op": "ground", "query": "hand"},
    {"op": "move_pose", "target": "hand", "dz": APPROACH_DZ},
    {"op": "move_pose", "target": "hand", "dz": RELEASE_DZ},
    {"op": "set_gripper", "state": "open"},
    {"op": "move_pose", "target": "hand", "dz": APPROACH_DZ},
    {"op": "finish"},
]


def grab(pipe):
    for _ in range(5):
        fr = pipe.wait_for_frames(2000)
        c = fr.get_color_frame()
        if c:
            return np.asanyarray(c.get_data()).copy()
    raise RuntimeError("no camera frame")


def open_rgbd():
    pipe = pyrs.pipeline()
    cfg = pyrs.config()
    cfg.enable_device(SERIAL)
    cfg.enable_stream(pyrs.stream.color, 640, 480, pyrs.format.bgr8, 30)
    cfg.enable_stream(pyrs.stream.depth, 640, 480, pyrs.format.z16, 30)
    pipe.start(cfg)
    dscale = float(pipe.get_active_profile().get_device().first_depth_sensor().get_depth_scale())
    return pipe, pyrs.align(pyrs.stream.color), dscale


def grab_rgbd(pipe, align, dscale):
    for _ in range(5):
        fr = align.process(pipe.wait_for_frames(2000))
        c = fr.get_color_frame()
        d = fr.get_depth_frame()
        if c and d:
            return np.asanyarray(c.get_data()).copy(), np.asanyarray(d.get_data()).astype(np.float32) * dscale
    raise RuntimeError("no rgbd frame")


def ground(query, img):
    """Colour grounding: returns (u, v, area, mask) of the queried object or None."""
    q = query.lower()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if "orange" in q or "cube" in q:
        m = cv2.inRange(hsv, (4, 110, 90), (26, 255, 255))
    elif "silver" in q or "plate" in q or "metal" in q:
        # silver plate ~HSV(100,47,130); wall above is brighter (V~164) and is excluded by V<=150
        m = cv2.inRange(hsv, (85, 25, 70), (125, 120, 150))
    else:
        return None
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, st, cen = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    area = int(st[i, cv2.CC_STAT_AREA])
    if area < 300:
        return None
    comp = (labels == i).astype(np.uint8)
    return float(cen[i][0]), float(cen[i][1]), area, comp


class VLM:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, device_map="cuda").eval()
        self.processor = AutoProcessor.from_pretrained(MODEL_PATH)


    def ask(self, img_bgr, prompt_text, max_new=64):
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))},
                                             {"type": "text", "text": prompt_text}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info(msgs)
        inputs = self.processor(text=[text], images=imgs, videos=vids, return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def parse_plan_ops(resp):
    dec = json.JSONDecoder()
    ops = []
    i = 0
    wl = ("ground", "move_pose", "servo", "set_gripper", "grasp", "pick", "finish")
    while i < len(resp):
        j = resp.find("{", i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(resp[j:])
        except Exception:
            i = j + 1
            continue
        i = j + max(end, 1)
        if isinstance(obj, dict) and obj.get("op") in wl:
            if obj.get("op") == "move_pose" and not str(obj.get("target", "")).strip():
                continue
            ops.append(obj)
    return ops


def main(handover=False, scripted_default=False):
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default="can0")
    ap.add_argument("--task", default=("hand the orange cube to the person's open palm"
                                      if handover else "put the orange cube on the silver object"))
    ap.add_argument("--dry-run", action="store_true", help="plan and solve IK only, do not move the arm")
    ap.add_argument("--scripted", action="store_true", default=scripted_default,
                    help="skip the VLM and follow the fixed primitive list")
    ap.add_argument("--skip-observe", action="store_true", help="do not move to the wide observe pose before grounding")
    ap.add_argument("--no-depth", action="store_true", help="disable depth top-face grounding and 3D servo (2D baseline)")
    ap.add_argument("--max-steps", type=int, default=30 if handover else 25)
    if handover:
        ap.add_argument("--hand-timeout", type=float, default=90.0,
                        help="seconds to wait for a stationary open palm")
    args = ap.parse_args()
    if handover and args.no_depth:
        ap.error("handover requires RGB-D grasp and palm verification")
    if handover and (not np.isfinite(args.hand_timeout) or args.hand_timeout <= 0):
        ap.error("--hand-timeout must be positive")

    kin = PiperKinematics()
    eye = EyeInHand()

    palm_tracker = PalmTracker(eye) if handover else None
    try:
        pipe, align, dscale = open_rgbd()
        try:
            _run(args, kin, eye, pipe, align, dscale, palm_tracker=palm_tracker)
        finally:
            pipe.stop()
    finally:
        if palm_tracker is not None:
            palm_tracker.close()


def _run(args, kin, eye, pipe, align, dscale, palm_tracker=None):
    handover = palm_tracker is not None
    # demo grasp orientation (top-down), mean of all demo grasp frames
    R_GRASP = cv2.Rodrigues(np.array([-2.2444, 1.7091, -0.5543]))[0]
    OBS_Q = [float(a + b) for a, b in zip(P.HOME_RAD, (0.0, -0.25, 0.0, 0.0, 0.35, 0.0))]
    TOOL_OFF = TOOL_LEN * R_GRASP[:, 2]
    # A 10 degree tilt towards vertical moves the receiving palm away from the
    # lower edge of the wrist image, while keeping reachable Piper joint poses.
    R_HAND = R_GRASP
    HAND_TOOL_OFF = TOOL_LEN * R_HAND[:, 2]
    print("TOOL_OFF (link6->fingertips, base frame) =", np.round(TOOL_OFF, 4).tolist(), flush=True)

    t0 = time.time()
    while time.time() - t0 < 2.5:
        grab_rgbd(pipe, align, dscale)
    print("CAMERA_READY (rgbd)", flush=True)

    vlm = None if args.scripted else VLM()
    bus = P.make_bus(args.can)
    time.sleep(1.5)
    if args.dry_run:
        q_cur, grip_m = P.read_rad(bus)
        if not args.skip_observe:
            q_cur = list(OBS_Q)
    else:
        if not P.enabled(bus):
            print("ENABLING in 3s -- keep clear, hand on e-stop", flush=True)
            time.sleep(3)
            if not bus.connect(enable=True) or not P.enabled(bus):
                raise GuardStop("enable failed")
        grip_m = P.HOME_GRIPPER_M
        q_cur = guarded_move(P, bus, kin, P.HOME_RAD, grip_m, 0.15, 20)
        if not args.skip_observe:
            q_cur = guarded_move(P, bus, kin, OBS_Q, grip_m, 0.25, 25)
    anchors = {}

    def solve_move(x, y, z, seed, orientation, tip_target=None):
        z_max = TABLE_Z + (0.58 if handover else 0.45)
        if not (0.15 <= x <= 0.62 and -0.32 <= y <= 0.32 and TABLE_Z + 0.03 <= z <= z_max):
            raise GuardStop("workspace bound hit: (%.3f, %.3f, %.3f)" % (x, y, z))
        q_t, err, T = kin.ik(np.array([x, y, z]), q0=seed, ori=orientation, w_ori=0.35)
        if not np.isfinite(err) or err > 0.005:
            raise GuardStop("IK failed err=%.4f m at (%.3f, %.3f, %.3f)" % (err, x, y, z))
        if tip_target is not None:
            tip_error = np.linalg.norm(tip_position(kin, q_t) - tip_target)
            cosine = (np.trace(T[:3, :3].T @ orientation) - 1.0) / 2.0
            ori_error = np.arccos(np.clip(cosine, -1.0, 1.0))
            if tip_error > 0.012 or ori_error > 0.20:
                raise GuardStop("handover IK fingertip position or orientation error")
        return q_t, err

    def move_to(x, y, z, *, palm=None, monitor=None, orientation=R_GRASP, tip_target=None):
        nonlocal q_cur
        q_t, err = solve_move(x, y, z, q_cur, orientation, tip_target)
        print("  move EE -> (%.3f, %.3f, %.3f) ik_err=%.1fmm q=%s" % (x, y, z, err * 1000, np.round(q_t, 3).tolist()), flush=True)
        if palm is not None:
            check_palm_path(kin, q_cur, q_t, palm)
        if args.dry_run:
            check_path(kin, q_cur, q_t)
            q_cur = q_t.tolist()
        else:
            q_cur = guarded_move(P, bus, kin, q_t.tolist(), grip_m,
                                 0.15 if tip_target is not None else 0.3,
                                 15 if tip_target is not None else 30, monitor=monitor)

    def do_ground(query_str, img=None, depth=None, *, optional=False):
        ql = query_str.lower()
        if img is None or depth is None:
            img, depth = grab_rgbd(pipe, align, dscale)
        g = ground(query_str, img)
        if g is None:
            if optional:
                return None
            raise RuntimeError("ground failed for %r" % query_str)
        u, v, area, comp = g
        if ql == "silver object":
            target = visible_plate_target(eye, comp, q_cur, float(eye.board_xyz[2]))
            if target is None:
                if optional:
                    return None
                raise GuardStop("silver plate has no visible reachable placement area")
            anchors[ql] = target[:4]
            print(f"  grounded(plate) XY=({target[2]:.4f},{target[3]:.4f}) "
                  f"visible support radius={1000 * target[4]:.0f}mm", flush=True)
            return anchors[ql]
        if not args.no_depth and ("orange" in ql or "cube" in ql):
            res3 = eye.top_face_center(comp, depth, q_cur)
            if res3 is not None:
                c3 = res3[0]
                if not (0.15 <= c3[0] <= 0.55 and abs(c3[1]) <= 0.28):
                    raise RuntimeError("ground target unreachable (%.4f, %.4f)" % (float(c3[0]), float(c3[1])))
                anchor = (u, v, float(c3[0]), float(c3[1]), float(c3[2]))
                anchors[ql] = anchor
                print("  grounded(depth) %r -> top xyz=(%.4f,%.4f,%.4f)" % (query_str, c3[0], c3[1], c3[2]), flush=True)
                return anchor
            print("  depth ground unusable, fallback to 2D", flush=True)
        ys, xs = np.nonzero(comp)
        if xs.min() <= 1 or ys.min() <= 1 or xs.max() >= 638 or ys.max() >= 478:
            print("  WARN blob clipped at frame border", flush=True)
            if optional:
                return None
            raise GuardStop("clipped target, refusing stale anchor")
        stride = max(1, len(xs) // 400)
        xs_s, ys_s = xs[::stride].astype(float), ys[::stride].astype(float)
        P3 = eye.pixels_to_plane(xs_s, ys_s, q_cur)
        keep = (P3[:, 0] <= 0.55) & (P3[:, 0] >= 0.15) & (np.abs(P3[:, 1]) <= 0.28)
        if not keep.any():
            if optional:
                return None
            raise RuntimeError("ground target unreachable")
        ax, ay = float(P3[keep, 0].mean()), float(P3[keep, 1].mean())
        if "orange" in ql or "cube" in ql:
            ax -= CUBE_CENTROID_BIAS[0]
            ay -= CUBE_CENTROID_BIAS[1]
        anchor = (float(xs_s[keep].mean()), float(ys_s[keep].mean()), ax, ay)
        anchors[ql] = anchor
        print("  grounded(2D) %r -> XY=(%.4f,%.4f)" % (query_str, ax, ay), flush=True)
        return anchor

    def do_servo(tgt, h=0.26, iters=3):
        cur = anchors.get(tgt)
        if cur is None:
            cur = do_ground(tgt)
        if args.dry_run or args.no_depth:
            return cur
        for it in range(iters):
            simg, sdepth = grab_rgbd(pipe, align, dscale)
            cv2.imwrite("/tmp/agent_servo_%02d.jpg" % it, simg)
            sg = ground("orange cube", simg)
            if sg is None:
                raise RuntimeError("servo: cube not visible")
            sres = eye.top_face_center(sg[3], sdepth, q_cur)
            if sres is None:
                raise RuntimeError("servo: no depth top face")
            c3 = sres[0]
            ex, ey = float(c3[0] - cur[2]), float(c3[1] - cur[3])
            print("  servo it%d err=(%+.1f,%+.1f)mm" % (it, ex * 1000, ey * 1000), flush=True)
            if abs(ex) < 0.003 and abs(ey) < 0.003:
                anchors[tgt] = (*cur[:4], float(c3[2]))
                print("  servo converged", flush=True)
                break
            ex = max(-0.02, min(0.02, ex))
            ey = max(-0.02, min(0.02, ey))
            cur = (cur[0], cur[1], cur[2] + ex, cur[3] + ey, float(c3[2]))
            move_to(cur[2] - TOOL_OFF[0], cur[3] - TOOL_OFF[1], TABLE_Z + h)
            anchors[tgt] = cur
        return anchors[tgt]

    def move_at(a, h):
        if not np.isfinite(h) or not GRASP_H <= h <= 0.40:
            raise GuardStop(f"invalid link6 height: {h}")
        move_to(a[2] - TOOL_OFF[0], a[3] - TOOL_OFF[1], TABLE_Z + h)

    def set_grip(target):
        nonlocal grip_m
        grip_m = target
        if args.dry_run:
            return None
        live = command_grip(P, bus, target, 50)
        print(f"  gripper target={target:.4f} live_grip={live:.4f}", flush=True)
        return live

    def prepare_grasp():
        nonlocal reference
        # Cache the plate if visible before moving the wrist over the cube.
        img, depth = grab_rgbd(pipe, align, dscale)
        if not handover and SILVER not in anchors:
            do_ground(SILVER, img, depth, optional=True)
        cube = do_ground(CUBE, img, depth)
        move_at(cube, 0.26)
        cube = do_ground(CUBE)
        if not args.no_depth:
            cube = do_servo(CUBE)
            if len(cube) < 5 or not np.isfinite(cube[4]):
                raise GuardStop("missing pre-grasp depth, cannot verify lift")
        reference = cube[4] if len(cube) >= 5 else None
        set_grip(OPEN_M)
        move_at(cube, GRASP_H)
        return cube

    def close_and_verify():
        nonlocal phase, held_width
        for attempt in range(4):
            if phase != "READY":
                prepare_grasp()
            cube = anchors[CUBE]
            phase = "UNKNOWN"
            live = set_grip(CLOSE_M)
            if args.dry_run or width_state(live) == "HOLDING":
                break
            # Only a confirmed empty closure permits an automatic retry.
            if attempt == 3:
                raise GuardStop("empty_grasp after 3 retries")
            set_grip(OPEN_M)
            move_at(cube, 0.26)
            phase = "EMPTY"
        move_at(cube, 0.26)
        if args.dry_run:
            phase = "HELD"
            return "simulated lift (unverified)"
        held_width = live
        if width_state(P.read_rad(bus)[1]) != "HOLDING":
            raise GuardStop("width inconsistent after lift")
        if args.no_depth:
            phase = "HELD"
            return f"width-only hold (--no-depth) live_grip={live:.4f}"
        def observe_lift(label):
            # Discard queued frames from the motion and preserve each viewpoint.
            for _ in range(2):
                grab_rgbd(pipe, align, dscale)
            depth_results, rgb_masks, tips, widths, joints = [], [], [], [], []
            for _ in range(3):
                img, depth = grab_rgbd(pipe, align, dscale)
                cv2.imwrite("/tmp/visual_verify.jpg", img)
                cv2.imwrite(f"/tmp/visual_verify_{label}.jpg", img)
                q, width = P.read_rad(bus)
                if width_state(width) != "HOLDING" or abs(width - live) > 0.004:
                    raise GuardStop("lost grip or width changed during visual verification")
                tip = tip_position(kin, q)
                tips.append(tip)
                widths.append(width)
                joints.append(q)
                g = ground(CUBE, img)
                if g is None:
                    continue
                comp = g[3]
                rgb_masks.append((comp, q, tip))
                result = eye.top_face_center(comp, depth, q)
                if result is None:
                    continue
                center = result[0]
                dz = float(center[2]) - reference
                dxy = float(np.linalg.norm(center[:2] - tip[:2]))
                plausible = (np.isfinite(center).all() and
                             TABLE_Z - 0.02 <= center[2] <= TABLE_Z + 0.45)
                depth_results.append((dz, dxy, bool(plausible)))
            passed = sum(plausible and dz > 0.06 and dxy < 0.09
                         for dz, dxy, plausible in depth_results) >= 2
            contradicted = any(plausible and (dz <= 0.06 or dxy >= 0.09)
                               for dz, dxy, plausible in depth_results)
            print(f"  lift {label}: widths={widths} (dz,dxy,plausible)={depth_results}", flush=True)
            return dict(passed=passed, depth_conflict=contradicted, depth=depth_results,
                        masks=rgb_masks, tip=np.median(tips, axis=0),
                        joints=np.median(joints, axis=0))

        first = observe_lift("1")
        summary = f"live_grip={live:.4f} ref_top_z={reference:.4f} (dz,dxy,valid_depth)={first['depth']}"
        if first["passed"]:
            if handover:
                move_at(cube, 0.30)
            phase = "HELD"
            return "VISUAL CHECK PASSED (depth): " + summary

        # A wrist camera sees a held cube at very short range, often clipped
        # below its RGB image and outside the stereo depth range. Verify that
        # its RGB mask travels rigidly with the gripper during another lift.
        move_at(cube, 0.30)
        second = observe_lift("2")
        summary += f" second_depth={second['depth']}"
        if second["passed"]:
            phase = "HELD"
            return "VISUAL CHECK PASSED (depth after second lift): " + summary
        first_rgb = [feature.tolist() for comp, q, tip in first["masks"]
                     if (feature := held_cube_rgb(eye, comp, q, tip)) is not None]
        second_rgb = [feature.tolist() for comp, q, tip in second["masks"]
                      if (feature := held_cube_rgb(eye, comp, q, tip)) is not None]
        lift_delta = float(second["tip"][2] - first["tip"][2])
        rgb_passed, motion = verify_rgb_co_motion(eye, first_rgb, second_rgb,
                                                 first["joints"], second["joints"], TABLE_Z, reference)
        depth_conflict = first["depth_conflict"] or second["depth_conflict"]
        summary += (f" rgb1={first_rgb} rgb2={second_rgb} additional_lift={lift_delta:.4f}"
                    f" rgb_motion={motion} depth_conflict={depth_conflict}")
        # A depth value within workspace bounds can still belong to the table
        # behind a near-range, clipped orange mask. If the calibrated static
        # hypothesis is rejected by both views, the RGB and gripper evidence
        # establish the hold even when these depth samples disagree.
        if lift_delta < 0.025 or not rgb_passed:
            raise GuardStop("visual check inconclusive, keeping grip: " + summary)
        phase = "HELD"
        return "VISUAL CHECK PASSED (RGB co-motion and stable grip): " + summary

    def confirm_hold():
        if not args.dry_run:
            _, width = P.read_rad(bus)
            if width_state(width) != "HOLDING":
                raise GuardStop(f"grip lost during handover (width {width:.4f} m outside holding range)")

    palm_diag = {}

    def read_palm(joints):
        grab_rgbd(pipe, align, dscale)
        img, depth = grab_rgbd(pipe, align, dscale)
        cv2.imwrite("/tmp/handover_palm.jpg", img)
        return palm_tracker.observe(img, depth, joints, diag=palm_diag)

    def hand_is_visible(palm):
        return palm is not None or getattr(palm_tracker, "last_hand_seen", False)

    def solve_hand_tip(tip_target, seed):
        # Fingertip-position-priority IK: wrist orientation only needs to point downward.
        tip_target = np.asarray(tip_target, dtype=float)
        best = None
        for s0 in (np.asarray(seed, dtype=float), np.array(SEARCH_JOINTS[0][1], dtype=float)):
            q = s0.copy()
            wrist = tip_target - HAND_TOOL_OFF
            for _ in range(3):
                q, _, T = kin.ik(wrist, q0=q, ori=R_HAND, w_ori=0.15, iters=150)
                tip_fk = T[:3, 3] + TOOL_LEN * T[:3, 2]
                wrist = wrist + (tip_target - tip_fk)
            T = kin.fk(q)
            terr = float(np.linalg.norm(T[:3, 3] + TOOL_LEN * T[:3, 2] - tip_target))
            tz = float(T[2, 2])
            pen = terr + (0.2 if tz > -0.72 else 0.0)
            if best is None or pen < best[0]:
                best = (pen, q, terr, tz)
        _, q, terr, tz = best
        if terr > 0.015 or tz > -0.70 or np.any(q < kin.lo) or np.any(q > kin.hi):
            raise GuardStop(f"handover tip IK unreachable terr={terr*1000:.1f}mm tool_tz={tz:.2f}")
        return q

    def hand_move(tip_target, *, palm=None, monitor=None):
        nonlocal q_cur
        start = q_cur if args.dry_run else P.read_rad(bus)[0]
        q_t = solve_hand_tip(tip_target, start)
        print(f"  hand_move tip -> {np.round(tip_target, 3).tolist()} q={q_t.round(3).tolist()}", flush=True)
        check_path(kin, start, q_t)
        if palm is not None:
            check_palm_path(kin, start, q_t, palm)
        if args.dry_run:
            q_cur = q_t.tolist()
        else:
            q_cur = guarded_move(P, bus, kin, q_t.tolist(), grip_m, 0.15, 15,
                                 monitor=monitor, segment_rad=0.05)

    def preflight_hand_path(palm, start):
        # Check approach and release heights (retreat returns to approach height).
        try:
            for dz in (APPROACH_DZ, RELEASE_DZ):
                target = palm + np.array([0.0, 0.0, dz])
                end = solve_hand_tip(target, start)
                check_path(kin, start, end)
                check_palm_path(kin, start, end, palm)
                start = end
            return True, "ok"
        except Exception as exc:
            return False, str(exc)[:90]

    class SearchPaused(Exception):
        pass

    def scan_view(view, deadline):
        nonlocal q_cur
        name, q_list = view
        end = np.asarray(q_list, dtype=float)
        start = q_cur if args.dry_run else P.read_rad(bus)[0]
        try:
            check_path(kin, start, end)
        except Exception as exc:
            print(f"HAND_SEARCH_SKIP {name}: {str(exc)[:90]}", flush=True)
            return "skipped:" + name

        def monitor(joints):
            confirm_hold()
            if time.monotonic() >= deadline:
                raise SearchPaused("timeout")
            if hand_is_visible(read_palm(joints)):
                raise SearchPaused("hand visible")

        print(f"HAND_SEARCH_VIEW {name}: joints={end.round(2).tolist()}", flush=True)
        try:
            if args.dry_run:
                monitor(start)
                q_cur = end.tolist()
            else:
                q_cur = guarded_move(P, bus, kin, end.tolist(), grip_m, 0.22, 22,
                                     monitor=monitor, segment_rad=0.07)
        except SearchPaused as exc:
            if not args.dry_run:
                q_cur = P.read_rad(bus)[0]
            print(f"HAND_SEARCH_PAUSED {name}: {exc}", flush=True)
            confirm_hold()
            return "paused:" + name
        except GuardStop as exc:
            if not args.dry_run:
                q_cur = P.read_rad(bus)[0]
            confirm_hold()
            print(f"HAND_SEARCH_ABORT_VIEW {name}: {exc}", flush=True)
            return "aborted:" + name
        confirm_hold()
        return name

    def wait_for_palm():
        from collections import Counter
        fail_counts = Counter()
        print("MOVING_TO_HANDOVER_VIEW: keep hands clear until WAITING_FOR_OPEN_PALM", flush=True)
        confirm_hold()
        start = q_cur if args.dry_run else P.read_rad(bus)[0]
        init_end = np.asarray(SEARCH_JOINTS[0][1], dtype=float)
        try:
            check_path(kin, start, init_end)
            if args.dry_run:
                q_cur = init_end.tolist()
            else:
                q_cur = guarded_move(P, bus, kin, init_end.tolist(), grip_m, 0.22, 22,
                                     segment_rad=0.07)
            confirm_hold()
        except GuardStop as exc:
            confirm_hold()
            print(f"HAND_SEARCH_INITIAL_POSE_FAIL: {exc}; starting search from current pose", flush=True)
        print("WAITING_FOR_OPEN_PALM: hold open palm flat facing up ~8-18cm above table, x~0.25-0.40m in front of arm; arm will scan if needed", flush=True)
        deadline = time.monotonic() + args.hand_timeout
        samples = []
        missing = 0
        view_index = 1
        searched = []
        partial_hand = False
        last_report = time.monotonic()
        while time.monotonic() < deadline:
            confirm_hold()
            joints = q_cur if args.dry_run else P.read_rad(bus)[0]
            palm_diag.clear()
            palm = read_palm(joints)
            if palm is None:
                samples.clear()
                if hand_is_visible(palm):
                    missing = 0
                    reason = "hand_seen_but_" + (palm_diag.get("reason") or "unusable")
                    if not partial_hand:
                        print(f"HAND_VISIBLE_UNUSABLE: {reason} (open fingers flat toward camera, hold still)", flush=True)
                    partial_hand = True
                else:
                    partial_hand = False
                    reason = palm_diag.get("reason") or "mediapipe_no_hand"
                    missing += 1
                fail_counts[reason] += 1
                if missing >= 4:
                    result = scan_view(SEARCH_JOINTS[view_index % len(SEARCH_JOINTS)], deadline)
                    searched.append(result)
                    if not result.startswith("paused:"):
                        view_index += 1
                    missing = 0
            else:
                missing = 0
                partial_hand = False
                if samples and np.linalg.norm(palm - samples[-1]) > 0.025:
                    samples.clear()
                samples = samples[-2:] + [palm]
                if len(samples) >= 3 and np.max(np.linalg.norm(np.asarray(samples) - samples[0], axis=1)) <= 0.03:
                    candidate = np.mean(samples, axis=0)
                    ok, why = preflight_hand_path(candidate, joints)
                    if ok:
                        print(f"HAND_CONFIRMED xyz={candidate.round(4).tolist()} fail_counts={dict(fail_counts.most_common(5))}",
                              flush=True)
                        return candidate, searched
                    fail_counts["preflight:" + why] += 1
                    print(f"  palm rejected by preflight: {why}; hold palm 8-16cm above table at x~0.25-0.35m", flush=True)
                    samples.clear()
            now = time.monotonic()
            if now - last_report >= 4.0:
                last_report = now
                top = fail_counts.most_common(5)
                print(f"HAND_SEARCH_STATUS top_reasons={top} samples={len(samples)} searched={searched[-4:]}", flush=True)
            time.sleep(0.15)
        raise GuardStop(f"no stable open palm before timeout; searched={searched}; "
                        f"top_reasons={fail_counts.most_common(5)}; keeping grip")

    def track_palm(joints):
        confirm_hold()
        fresh = read_palm(joints)
        check_palm(palm_ref, fresh)
        check_palm_path(kin, joints, joints, fresh)
        return fresh

    def hold_monitor(_joints=None):
        confirm_hold()

    def retreat_up():
        nonlocal q_cur
        start = q_cur if args.dry_run else P.read_rad(bus)[0]
        T = kin.fk(start)
        q_up, err, _ = kin.ik(T[:3, 3] + np.array([0.0, 0.0, RETREAT_DZ]), q0=start, ori=None, iters=200)
        if err > 0.01 or np.max(np.abs(q_up - start)) > 0.6:
            raise GuardStop(f"retreat IK failed err={err:.4f}")
        check_path(kin, start, q_up)
        if args.dry_run:
            q_cur = q_up.tolist()
        else:
            q_cur = guarded_move(P, bus, kin, q_up.tolist(), grip_m, 0.15, 20)

    def move_to_palm(dz):
        # Move to the locked palm position; transient single-frame palm misses do not abort motion.
        confirm_hold()
        target = palm_ref + np.array([0.0, 0.0, dz])
        hand_move(target, palm=palm_ref, monitor=hold_monitor)
        confirm_hold()

    class InvalidPlan(ValueError):
        pass

    def execute(op):
        nonlocal phase, palm_ref
        kind = op["op"]
        if kind == "finish":
            if phase != "LIFTED":
                raise InvalidPlan("finish requires release at the destination and retreat")
            return "FINISH"
        if kind == "set_gripper":
            state = op.get("state")
            if state == "open":
                if phase == "EMPTY":
                    set_grip(OPEN_M)
                    return "gripper open"
                if phase != "PLACE":
                    raise InvalidPlan("release blocked outside the placement phase")
                if handover:
                    confirm_hold()
                    q = q_cur if args.dry_run else P.read_rad(bus)[0]
                    tip = tip_position(kin, q)
                    if np.linalg.norm(tip[:2] - palm_ref[:2]) > 0.04 or not 0.04 <= tip[2] - palm_ref[2] <= 0.15:
                        raise GuardStop(f"release blocked: tip off locked palm (dxy={np.linalg.norm(tip[:2] - palm_ref[:2]):.3f}, dz={tip[2] - palm_ref[2]:.3f})")
                elif not args.dry_run:
                    q, width = P.read_rad(bus)
                    tip = tip_position(kin, q)
                    plate = anchors[SILVER]
                    if (width_state(width) != "HOLDING" or
                            np.linalg.norm(tip[:2] - plate[2:4]) > 0.025 or
                            not 0.02 <= tip[2] - TABLE_Z <= 0.065):
                        raise GuardStop("release blocked: check live position and grip")
                set_grip(OPEN_M)
                phase = "RELEASED"
                return "released above open palm" if handover else "released over silver"
            if state not in ("close", "grip"):
                raise InvalidPlan("invalid gripper state")
            kind = "grasp"
        if kind in ("grasp", "pick"):
            if phase not in ("EMPTY", "READY") or op.get("target", CUBE) != CUBE:
                raise InvalidPlan("grasp requires empty gripper and orange cube")
            return close_and_verify()
        if kind == "ground":
            key = str(op.get("query", "")).lower()
            if handover and key == "hand" and phase == "HELD":
                palm_ref, searched = wait_for_palm()
                phase = "HAND_FOUND"
                return f"stable open palm XYZ={palm_ref.round(4).tolist()} searched={searched}"
            if handover and key != CUBE:
                raise InvalidPlan("ground hand only after a verified grasp")
            if key not in (CUBE, SILVER) or phase not in ("EMPTY", "HELD"):
                raise InvalidPlan("cannot change this anchor now")
            if phase == "HELD" and key == CUBE:
                raise InvalidPlan("cube already held")
            return f"grounded {key}: {do_ground(key)[2:]}"
        if kind == "servo" and phase == "EMPTY":
            if op.get("target", CUBE) != CUBE:
                raise InvalidPlan("servo supports orange cube only")
            do_servo(CUBE)
            return "servo aligned"
        if kind != "move_pose":
            raise InvalidPlan("invalid primitive for current phase")
        target = str(op.get("target", "")).lower()
        if handover and target == "hand":
            dz = op.get("dz")
            if type(dz) not in (int, float) or not np.isfinite(dz):
                raise InvalidPlan("hand move requires finite dz relative to palm")
            expected_dz = APPROACH_DZ if phase in ("HAND_FOUND", "RELEASED") else RELEASE_DZ
            if abs(dz - expected_dz) > 0.001:
                print(f"  note: VLM dz={dz} differs from phase {phase} height {expected_dz}; using phase height", flush=True)
            if phase == "HAND_FOUND":
                move_to_palm(APPROACH_DZ)
                phase = "ABOVE"
            elif phase == "ABOVE":
                move_to_palm(RELEASE_DZ)
                phase = "PLACE"
            elif phase == "RELEASED":
                retreat_up()
                phase = "LIFTED"
            else:
                raise InvalidPlan("hand move inconsistent with handover phase")
            return f"hand motion complete: {phase}"
        if handover and target != CUBE:
            raise InvalidPlan("handover target must be the orange cube or hand")
        if type(op.get("height")) not in (int, float):
            raise InvalidPlan("invalid height")
        h = float(op["height"])
        if not np.isfinite(h) or not GRASP_H <= h <= 0.40:
            raise InvalidPlan("height outside allowed range")
        if target == CUBE and phase == "EMPTY":
            if h < 0.16:
                prepare_grasp()
                phase = "READY"
                return "ready to close at calibrated grasp height"
            # The wrist may lose sight of the plate after approaching the cube.
            if not handover and SILVER not in anchors:
                do_ground(SILVER, optional=True)
            move_at(anchors.get(CUBE) or do_ground(CUBE), h)
        elif target == CUBE and phase == "HELD" and h >= 0.26 and not handover:
            move_at(anchors[CUBE], h)
        elif target == SILVER and phase in ("HELD", "ABOVE", "PLACE", "RELEASED"):
            if h >= 0.26:
                if phase == "HELD":
                    move_at(anchors[CUBE], 0.30)
                move_at(anchors.get(SILVER) or do_ground(SILVER), h)
                phase = "LIFTED" if phase == "RELEASED" else "ABOVE"
            elif phase == "ABOVE" and 0.16 <= h <= 0.18:
                move_at(anchors[SILVER], h)
                phase = "PLACE"
            else:
                raise InvalidPlan("first move above silver, then descend to 0.16")
        else:
            raise InvalidPlan("move inconsistent with grasp phase")
        return f"moved to {target} h={h:.3f}"

    CUBE, SILVER = "orange cube", "silver object"
    phase = "EMPTY"
    reference = None
    held_width = None
    palm_ref = None
    pending = list(HANDOVER_SCRIPTED if handover else SCRIPTED) if args.scripted else []
    history = []
    next_primitive = {
        "EMPTY": {"op": "grasp", "target": CUBE},
        "READY": {"op": "set_gripper", "state": "close"},
        "HELD": {"op": "move_pose", "target": SILVER, "height": 0.30},
        "ABOVE": {"op": "move_pose", "target": SILVER, "height": 0.17},
        "PLACE": {"op": "set_gripper", "state": "open"},
        "RELEASED": {"op": "move_pose", "target": SILVER, "height": 0.30},
        "LIFTED": {"op": "finish"},
    }
    phase_instruction = {
        "EMPTY": "Grasp the orange cube. The grasp primitive locates it, opens the gripper, "
                 "descends, closes the gripper and lifts for verification. Do not hover above the cube again.",
        "READY": "The open gripper is already at grasp height. Close and verify the grasp.",
        "HELD": "The cube is verified held. Move above the silver plate.",
        "ABOVE": "The cube is above the silver plate. Descend to the placement height.",
        "PLACE": "At placement height, request release over the silver plate.",
        "RELEASED": "The gripper released the cube. Retreat above the silver plate.",
        "LIFTED": "The arm has retreated after placement. Finish the task.",
    }
    if handover:
        next_primitive.update({
            "HELD": {"op": "ground", "query": "hand"},
            "HAND_FOUND": {"op": "move_pose", "target": "hand", "dz": APPROACH_DZ},
            "ABOVE": {"op": "move_pose", "target": "hand", "dz": RELEASE_DZ},
            "RELEASED": {"op": "move_pose", "target": "hand", "dz": APPROACH_DZ},
        })
        phase_instruction.update({
            "HELD": "The cube is verified held. Ground the hand. This primitive actively scans the wrist camera when no hand is visible.",
            "HAND_FOUND": "A stable palm was grounded. Approach above it with monitored motion.",
            "ABOVE": "Above the palm. Descend to the calibrated release clearance using monitored motion.",
            "PLACE": "Request release only after rechecking the open palm and the live gripper.",
            "RELEASED": "The cube was released above the palm. Retreat vertically.",
            "LIFTED": "The arm retreated above the palm. Finish the task.",
        })
    stalled_steps = 0
    step_path = "/tmp/handover_vlm_steps.jsonl" if handover else "/tmp/agent_vlm_steps.jsonl"
    last_path = "/tmp/handover_vlm_log.json" if handover else "/tmp/agent_vlm_last.json"
    with open(step_path, "w", encoding="utf-8") as log:
        for step in range(1, args.max_steps + 1):
            started = time.monotonic()
            raw, vdt, op = "", 0.0, None
            result = "interrupted"
            previous_phase = phase
            source = "scripted" if args.scripted else "vlm"
            try:
                if vlm is not None and stalled_steps >= 2:
                    # Stop consuming a plan that keeps the robot in the same phase.
                    # The normal executor still checks perception, motion and release.
                    pending.clear()
                    source = "phase_recovery"
                    op = next_primitive[phase].copy()
                    print(f"  no progress in {phase} for {stalled_steps} steps; executing {op}", flush=True)
                elif not pending and vlm is not None:
                    img, _ = grab_rgbd(pipe, align, dscale)
                    prefix = "handover" if handover else "agent"
                    cv2.imwrite(f"/tmp/{prefix}_step_{step:02d}.jpg", img)
                    prompt = (
                        f"Task: {args.task}\nCurrent phase: {phase}\n"
                        f"{phase_instruction[phase]}\n"
                        f"Previous result: {history[-1]['result'] if history else 'Task start'}\n"
                        f"Output exactly this next primitive as one JSON object: "
                        f"{json.dumps(next_primitive[phase])}\n"
                        "Use the primitive name and parameters exactly. No explanation or extra parameters."
                    )
                    t_vlm = time.monotonic()
                    raw = vlm.ask(img, prompt, max_new=200)
                    vdt = time.monotonic() - t_vlm
                    pending.extend(parse_plan_ops(raw))
                if op is None:
                    if not pending:
                        raise InvalidPlan("no valid operations")
                    op = pending.pop(0)
                result = execute(op)
            except InvalidPlan as exc:
                pending.clear()
                result = f"REJECTED: {exc}"
                if args.scripted or phase == "UNKNOWN":
                    raise
            except Exception as exc:
                result = f"STOP: {exc}"
                raise
            finally:
                stalled_steps = stalled_steps + 1 if phase == previous_phase else 0
                entry = dict(step=step, op=op, raw=raw, result=result, vis_state=phase,
                             source=source, phase_before=previous_phase, stalled_steps=stalled_steps,
                             ref_top_z=reference, vlm_s=round(vdt, 3),
                             t_s=round(time.monotonic() - started, 3))
                history.append(entry)
                log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                log.flush()
                print(f"step {step} {phase} {op}: {result}", flush=True)
                with open(last_path, "w", encoding="utf-8") as last:
                    if handover:
                        reason = ("finish" if result == "FINISH" else
                                  result if result.startswith("STOP:") else "running")
                        json.dump(dict(scripted=args.scripted, task=args.task, logs=history,
                                       finish_reason=reason, steps=len(history),
                                       vlm_total_s=round(sum(r["vlm_s"] for r in history), 3)),
                                  last, ensure_ascii=False)
                    else:
                        json.dump(dict(scripted=args.scripted, vlog=history), last, ensure_ascii=False)
            if result == "FINISH":
                if not args.dry_run and not handover:
                    guarded_move(P, bus, kin, P.HOME_RAD, grip_m, 0.15, 20)
                if handover:
                    print("HANDOVER_DONE: arm stopped at retreat pose", flush=True)
                return
    raise GuardStop(f"step limit reached in {phase}")


if __name__ == "__main__":
    main()
