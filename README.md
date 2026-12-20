# Robotic Arm Passes a Block

AgileX Piper 6-DOF arm + wrist Intel RealSense D435i on a Jetson Orin (LeRobot v0.7.0).
Task evolution: orange cube pick-and-place onto a silver plate (ACT end-to-end, then
RUA-style minimal primitives with geometric closed loop), then handover prototype to a
human hand.

## Layout

- `mycode/` - all scripts (paths inside assume Orin `/home/s10orin/piper_pickup_deploy/mycode`)
  - `piper_rua_agent.py` - primitive agent: `ground / move_pose / servo / move_delta / set_gripper / finish`;
    scripted sequence for cube->silver (`--scripted`), 2D baseline (`--no-depth`), local
    Qwen2.5-VL-3B step planner with scripted fallback
  - `handover.py` - pick cube + MediaPipe hand landmarker + look-around/raise search -> release above palm
  - `vision_geo.py` - pixel<->base geometry (eye-in-hand), depth top-face 3D centre (`top_face_center`)
  - `piper_ik.py` - URDF FK + damped-least-squares IK (matches piper_sdk FK to 0.1 mm)
  - `calib_handeye.py` - AprilTag 36h11 eye-in-hand calibration (solvePnP + calibrateHandEye + torch refine)
  - `grasp_probe.py`, `search_cube.py`, `vlm_bench.py`, `calib_*.py` - diagnostics / calibration helpers
- `docs/组会汇报_ACT到RUA原语.md` - Chinese group-meeting report (ACT training -> RUA-style primitives -> handover)
- `urdf/piper_description.urdf` - official AgileX URDF (kinematics chain joint1..joint6)

## Method summary

1. **ACT phase**: 26 demos (15503 frames, 30 fps), ACT chunk=100, bf16 on Orin, 20k steps.
   Deployment pitfalls fixed: raw-unit `observation.state` vs rad/m action, 30 Hz control,
   chunk boundary jumps (temporal ensemble broke release), etc.
2. **RUA-style phase**: five primitives; semantic-pixel decoupling (VLM only emits short JSON op,
   pixels come from HSV masks; orange cube uses **depth top-face 3D centre**, silver plate uses
   2D + reachability clip). Eye-in-hand AprilTag calibration (reproj 2.2 px, tag XY check 3.8 mm),
   demo-mean grasp orientation `R_GRASP` (tilt 26.9 deg) + fingertip offset `TOOL_OFF`, look-move-look
   `servo` (<=3 mm), guarded close (`live_grip < 12 mm` -> abort). Successful run: `live_grip=0.0346`.
3. **Handover prototype**: MediaPipe HandLandmarker (tasks API), palm 3D via min depth of landmarks,
   look-around + raise levels, release above palm (+7 cm).

## Notes

- Device-specific values (camera serial, LAN IPs) are scrubbed to `<...>` placeholders.
- Calibration artefacts (`eye_in_hand.npz`, model weights) and diagnostic images are not committed.
