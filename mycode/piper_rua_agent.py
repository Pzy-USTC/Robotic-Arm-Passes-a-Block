"""RUA-lite agent on the Piper: minimal primitive interface, local Qwen2.5-VL-3B planner,
colour-based grounding, calibrated eye-in-hand geometry and IK execution.

Primitives (RUA style, the VLM never emits pixels or joint angles):
  ground(query)              semantic query -> colour mask -> 3D top-face centre via depth -> base XY
  move_pose(height)          move EE so its fingertip centre is above the current anchor at given height
  servo(target, height)      look-move-look: re-measure the cube with depth and nudge EE onto it
  move_delta(dx,dy,dz)       relative EE move
  set_gripper(open|close)    close aborts with empty_grasp if live opening < 12 mm
  finish()
"""

import argparse
import json
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as pyrs

sys.path.insert(0, "/home/s10orin/piper_pickup_deploy/mycode")
sys.path.insert(0, "/home/s10orin/lerobot/src/lerobot/scripts")
import piper_run_policy as P
from piper_ik import PiperKinematics
from vision_geo import EyeInHand

SERIAL = "<D435I_SERIAL>"
MODEL_PATH = "/home/s10orin/models/Qwen2.5-VL-3B-Instruct"
TABLE_Z = -0.0131          # calibration board height in base frame (= table surface)
GRASP_H = 0.132            # link6 height above TABLE_Z when grasping: fingertip ~11 mm above table (cube spans 0..33 mm)
ABOVE_H = 0.300
# 2D blob centroid of a 3.5 cm cube sits ~(8,-3) mm toward the camera after back-projection
CUBE_CENTROID_BIAS = (0.008, -0.003)
OPEN_M = 0.075
CLOSE_M = 0.000

SCRIPTED = [
    {"op": "ground", "query": "orange cube"},
    {"op": "ground", "query": "silver object"},
    {"op": "move_pose", "target": "orange cube", "height": ABOVE_H},
    {"op": "servo", "target": "orange cube", "height": 0.260, "iters": 3},
    {"op": "set_gripper", "state": "open"},
    {"op": "move_pose", "target": "orange cube", "height": GRASP_H},
    {"op": "set_gripper", "state": "close"},
    {"op": "move_pose", "target": "orange cube", "height": 0.300},
    {"op": "move_pose", "target": "silver object", "height": 0.300},
    {"op": "move_pose", "target": "silver object", "height": 0.170},
    {"op": "set_gripper", "state": "open"},
    {"op": "move_pose", "target": "silver object", "height": 0.300},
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
    """Colour grounding: returns (u, v, area) of the queried object or None."""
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

    def next_op(self, img_bgr, task, done, anchor_xy, grip):
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        prompt = (
            "You control a 6-DOF arm over a table; this image is its wrist camera view (640x480).\n"
            f"Task: {task}\nDone so far: {done}\nAnchor world XY: {anchor_xy}\nGripper: {grip}\n"
            "Reply with exactly ONE JSON object and nothing else, from these forms:\n"
            '{"op":"ground","query":"orange cube"}\n{"op":"ground","query":"silver object"}\n'
            '{"op":"move_pose","height":0.30}\n{"op":"move_delta","dx":0.0,"dy":0.0,"dz":0.0}\n'
            '{"op":"set_gripper","state":"close"}\n{"op":"finish"}\n'
            "Rules: ground before move_pose; approach cube at height 0.30, grasp at height 0.14; "
            "close gripper after reaching the cube; open gripper over the silver object, then finish."
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))},
                                             {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info(msgs)
        inputs = self.processor(text=[text], images=imgs, videos=vids, return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=48, do_sample=False)
        resp = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return parse_op(resp), resp


def parse_op(resp):
    s = resp[resp.find("{"): resp.rfind("}") + 1] if "{" in resp and "}" in resp else ""
    try:
        op = json.loads(s)
    except Exception:
        return None
    if not isinstance(op, dict) or "op" not in op:
        return None
    if op["op"] not in ("ground", "move_pose", "servo", "move_delta", "set_gripper", "finish"):
        return None
    return op


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default="can0")
    ap.add_argument("--task", default="put the orange cube on the silver object")
    ap.add_argument("--dry-run", action="store_true", help="plan and solve IK only, do not move the arm")
    ap.add_argument("--scripted", action="store_true", help="skip the VLM and follow the fixed primitive list")
    ap.add_argument("--skip-observe", action="store_true", help="do not move to the wide observe pose before grounding")
    ap.add_argument("--no-depth", action="store_true", help="disable depth top-face grounding and 3D servo (2D baseline)")
    ap.add_argument("--max-steps", type=int, default=14)
    args = ap.parse_args()

    kin = PiperKinematics()
    eye = EyeInHand()

    # demo grasp orientation (top-down), mean of all demo grasp frames
    R_GRASP = cv2.Rodrigues(np.array([-2.2444, 1.7091, -0.5543]))[0]
    OBS_Q = [float(a + b) for a, b in zip(P.HOME_RAD, (0.0, -0.25, 0.0, 0.0, 0.35, 0.0))]
    TOOL_LEN = 0.1358   # link6 origin -> finger centre (joint7/8 origin) along link6 +z
    TOOL_OFF = TOOL_LEN * R_GRASP[:, 2]
    print("TOOL_OFF (link6->fingertips, base frame) =", np.round(TOOL_OFF, 4).tolist(), flush=True)

    pipe, align, dscale = open_rgbd()
    t0 = time.time()
    while time.time() - t0 < 2.5:
        grab_rgbd(pipe, align, dscale)
    print("CAMERA_READY (rgbd)", flush=True)

    if args.dry_run:
        bus = P.make_bus(args.can)
        time.sleep(1.5)
        q_cur, grip_m = P.read_rad(bus)
        if not args.skip_observe:
            q_cur = list(OBS_Q)
    else:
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
        q_cur, grip_m = P.read_rad(bus)
        if abs(grip_m - P.HOME_GRIPPER_M) > 0.01:
            P.send(bus, q_cur, P.HOME_GRIPPER_M, 30)
            time.sleep(0.8)
            q_cur, grip_m = P.read_rad(bus)
            print("GRIPPER_RESET live=%.4f" % grip_m, flush=True)
        if not args.skip_observe:
            P.slow_move(bus, OBS_Q, grip_m, 0.25, 25)
            time.sleep(0.4)
            q_cur, _ = P.read_rad(bus)
            print("AT_OBSERVE", flush=True)

    vlm = None if args.scripted else VLM()
    done = []
    anchors = {}        # query(lower) -> (u, v, x, y)
    anchor = None
    grip = "open"
    plan_iter = iter(SCRIPTED)

    def move_to(x, y, z):
        nonlocal q_cur
        if not (0.15 <= x <= 0.62 and -0.32 <= y <= 0.32 and TABLE_Z + 0.03 <= z <= TABLE_Z + 0.45):
            raise RuntimeError("workspace bound hit: (%.3f, %.3f, %.3f)" % (x, y, z))
        q_t, err, T = kin.ik(np.array([x, y, z]), q0=q_cur, ori=R_GRASP, w_ori=0.35)
        if err > 0.005:
            raise RuntimeError("IK failed err=%.4f m at (%.3f, %.3f, %.3f)" % (err, x, y, z))
        print("  move EE -> (%.3f, %.3f, %.3f) ik_err=%.1fmm q=%s" % (x, y, z, err * 1000, np.round(q_t, 3).tolist()), flush=True)
        if not args.dry_run:
            P.slow_move(bus, q_t.tolist(), grip_m, 0.3, 30)
            time.sleep(0.2)
            q_live, g_live = P.read_rad(bus)
            terr = max(abs(a - b) for a, b in zip(q_live, q_t))
            print("  arrived tracking_err=%.3f rad" % terr, flush=True)
            if terr > 0.10:
                raise RuntimeError("tracking error too large: %.3f" % terr)
            q_cur = q_live
        else:
            q_cur = q_t.tolist()

    def set_grip(state):
        nonlocal grip_m, grip
        grip_m = CLOSE_M if state == "close" else OPEN_M
        grip = state
        print("  gripper -> %s (%.3f m)" % (state, grip_m), flush=True)
        if not args.dry_run:
            cur, _ = P.read_rad(bus)
            P.send(bus, cur, grip_m, 30)
            time.sleep(0.8)
            _, live_g = P.read_rad(bus)
            print("  live_grip=%.4f m" % live_g, flush=True)
            if state == "close" and live_g < 0.012:
                raise RuntimeError("empty_grasp (live_grip=%.4f)" % live_g)

    try:
        for step in range(args.max_steps):
            img, depth = grab_rgbd(pipe, align, dscale)
            cv2.imwrite("/tmp/agent_step_%02d.jpg" % step, img)
            op = None
            if vlm is not None:
                op, raw = vlm.next_op(img, args.task, done[-6:], None if anchor is None else [round(anchor[2], 3), round(anchor[3], 3)], grip)
                print("step %d VLM -> %s (raw %r)" % (step, op, raw.strip()[:140]), flush=True)
                if op is None:
                    op = next(plan_iter, None)
                    print("step %d VLM unparsable, fallback -> %s" % (step, op), flush=True)
            else:
                op = next(plan_iter, None)
            if op is None:
                print("NO MORE OPS")
                break
            print("step %d DO %s" % (step, op), flush=True)
            kind = op["op"]
            if kind == "ground":
                g = ground(str(op.get("query", "")), img)
                if g is None:
                    print("  GROUND FAILED for %r" % op.get("query"))
                    raise RuntimeError("ground failed")
                u, v, area, comp = g
                ql = str(op.get("query", "")).lower()
                if not args.no_depth and ("orange" in ql or "cube" in ql):
                    res3 = eye.top_face_center(comp, depth, q_cur)
                    if res3 is not None:
                        c3, nsel, zt, zlo = res3
                        if not (0.15 <= c3[0] <= 0.55 and abs(c3[1]) <= 0.28):
                            print("  DEPTH_GROUND outside reachable: (%.4f, %.4f, %.4f)" % (float(c3[0]), float(c3[1]), float(c3[2])), flush=True)
                            raise RuntimeError("object unreachable")
                        anchor = (u, v, float(c3[0]), float(c3[1]), float(c3[2]))
                        anchors[ql] = anchor
                        print("  grounded(depth) %r -> top surface xyz=(%.4f, %.4f, %.4f) height=%.1fmm n=%d zlo=%.4f"
                              % (op.get("query"), c3[0], c3[1], c3[2], (c3[2] - TABLE_Z) * 1000, nsel, zlo), flush=True)
                        done.append(kind)
                        continue
                    print("  DEPTH_GROUND unusable, falling back to 2D", flush=True)
                ys, xs = np.nonzero(comp)
                clipped = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= 638 or ys.max() >= 478
                if clipped:
                    print("  WARN blob touches frame border (partially visible)", flush=True)
                    if str(op.get("query", "")).lower() in anchors:
                        print("  keeping previous anchor for %r" % op.get("query"), flush=True)
                        done.append(kind)
                        continue
                stride = max(1, len(xs) // 400)
                xs, ys = xs[::stride].astype(float), ys[::stride].astype(float)
                P3 = eye.pixels_to_plane(xs, ys, q_cur)
                keep = (P3[:, 0] <= 0.55) & (P3[:, 0] >= 0.15) & (np.abs(P3[:, 1]) <= 0.28)
                if not keep.any():
                    print("  GROUND: %r outside reachable zone" % op.get("query"))
                    raise RuntimeError("object unreachable")
                anchor = (float(xs[keep].mean()), float(ys[keep].mean()), float(P3[keep, 0].mean()), float(P3[keep, 1].mean()))
                if "orange" in str(op.get("query", "")).lower() or "cube" in str(op.get("query", "")).lower():
                    anchor = (anchor[0], anchor[1], anchor[2] - CUBE_CENTROID_BIAS[0], anchor[3] - CUBE_CENTROID_BIAS[1])
                anchors[str(op.get("query", "")).lower()] = anchor
                print("  grounded %r -> pixel (%.1f, %.1f) area=%d kept=%d/%d -> base XY (%.4f, %.4f)"
                      % (op.get("query"), anchor[0], anchor[1], area, int(keep.sum()), len(keep), anchor[2], anchor[3]), flush=True)
            elif kind == "move_pose":
                tgt = str(op.get("target", "")).lower()
                use = anchors.get(tgt, anchor) if tgt else anchor
                if use is None:
                    raise RuntimeError("move_pose without ground anchor")
                h = float(op.get("height", ABOVE_H))
                move_to(use[2] - TOOL_OFF[0], use[3] - TOOL_OFF[1], TABLE_Z + h)
            elif kind == "servo":
                tgt = str(op.get("target", "orange cube")).lower()
                h = float(op.get("height", 0.26))
                iters = int(op.get("iters", 3))
                cur = anchors.get(tgt)
                if cur is None:
                    raise RuntimeError("servo without ground anchor")
                if args.dry_run or args.no_depth:
                    print("  servo skipped (%s)" % ("dry-run" if args.dry_run else "no-depth"), flush=True)
                    done.append(kind)
                    continue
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
                    print("  servo it%d observed=(%.4f,%.4f,%.4f) target=(%.4f,%.4f) err=(%+.1f,%+.1f)mm"
                          % (it, c3[0], c3[1], c3[2], cur[2], cur[3], ex * 1000, ey * 1000), flush=True)
                    if abs(ex) < 0.003 and abs(ey) < 0.003:
                        print("  servo converged", flush=True)
                        break
                    ex = max(-0.02, min(0.02, ex))
                    ey = max(-0.02, min(0.02, ey))
                    cur = (cur[0], cur[1], cur[2] + ex, cur[3] + ey, float(c3[2]))
                    move_to(cur[2] - TOOL_OFF[0], cur[3] - TOOL_OFF[1], TABLE_Z + h)
                    anchors[tgt] = cur
                anchor = anchors[tgt]
            elif kind == "move_delta":
                T = kin.fk(q_cur)
                move_to(float(T[0, 3] + op.get("dx", 0.0)), float(T[1, 3] + op.get("dy", 0.0)), float(T[2, 3] + op.get("dz", 0.0)))
            elif kind == "set_gripper":
                set_grip(str(op.get("state", "close")))
            elif kind == "finish":
                done.append("finish")
                print("FINISH", flush=True)
                break
            done.append(kind)
    except Exception as exc:
        print("ABORT:", type(exc).__name__, exc)

    try:
        cv2.imwrite("/tmp/agent_final.jpg", grab_rgbd(pipe, align, dscale)[0])
    except Exception:
        pass
    if not args.dry_run:
        print("RETURNING_TO_HOME (grip %.3f)" % grip_m, flush=True)
        P.slow_move(bus, P.HOME_RAD, grip_m, 0.15, 20)
    pipe.stop()
    print("DONE dry_run=%s" % args.dry_run)


if __name__ == "__main__":
    main()
