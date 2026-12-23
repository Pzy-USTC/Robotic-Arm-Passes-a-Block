"""RGB-D open-hand localization and clearance checks for the handover prototype."""

import numpy as np

from piper_guard import TABLE_Z, GuardStop, tip_position


HAND_MODEL = "/home/s10orin/models/hand_landmarker.task"
APPROACH_DZ = 0.09
RELEASE_DZ = 0.07
RETREAT_DZ = 0.08
WAIT_TIP = np.array([0.36, 0.0, 0.34])
SEARCH_CENTER_Q = np.array([0.0, 1.25, -1.32, 0.0, 1.18, -1.82])
SEARCH_VIEWS = (
    ("raise", 0.0),
    ("left", 35.0),
    ("center", 0.0),
    ("right", -35.0),
)

# Fingertip positions (base frame, m) for camera-down search views covering palm heights.
SEARCH_TIPS = (
    ("center", (0.36, 0.00, 0.34)),
    ("left", (0.36, 0.10, 0.34)),
    ("right", (0.36, -0.10, 0.34)),
    ("near", (0.30, 0.00, 0.32)),
    ("far", (0.44, 0.00, 0.33)),
    ("high", (0.34, 0.00, 0.38)),
    ("left_high", (0.34, 0.10, 0.38)),
    ("right_high", (0.34, -0.10, 0.38)),
)

# Verified joint-space search poses (J5<=1.22 limit; palm x=0.22-0.46m at 8-20cm above table in FOV).
_SEARCH_NEAR = [0.0, 0.95, -1.10, 0.0, 1.20, -1.82]
_SEARCH_MID = [0.0, 1.15, -1.20, 0.0, 1.20, -1.82]
_SEARCH_FAR = [0.0, 1.35, -1.35, 0.0, 1.15, -1.82]
SEARCH_JOINTS = (
    ("mid_center", _SEARCH_MID),
    ("near_center", _SEARCH_NEAR),
    ("far_center", _SEARCH_FAR),
    ("mid_left", [0.38, *_SEARCH_MID[1:]]),
    ("mid_right", [-0.38, *_SEARCH_MID[1:]]),
    ("near_left", [0.38, *_SEARCH_NEAR[1:]]),
    ("near_right", [-0.38, *_SEARCH_NEAR[1:]]),
    ("far_left", [0.38, *_SEARCH_FAR[1:]]),
    ("far_right", [-0.38, *_SEARCH_FAR[1:]]),
)


def palm_position(eye, landmarks, depth, joints, diag=None):
    """GitHub-proven palm estimate: landmark 9 pixel + minimum valid depth across 21 landmarks."""
    if diag is None:
        diag = {}
    if len(landmarks) != 21 or depth.ndim != 2:
        diag["reason"] = "bad_landmark_count_or_depth"
        return None
    height, width = depth.shape
    lm9 = landmarks[9]
    u = min(width - 1.0, max(0.0, lm9.x * width))
    v = min(height - 1.0, max(0.0, lm9.y * height))
    zs = []
    for p in landmarks:
        px = min(width - 1, max(0, int(p.x * width)))
        py = min(height - 1, max(0, int(p.y * height)))
        pz = float(depth[py, px])
        if np.isfinite(pz) and 0.05 < pz < 1.5:
            zs.append(pz)
    if not zs:
        diag["reason"] = "landmark_depth_all_invalid"
        return None
    z = float(np.min(zs))
    K = eye.K
    pc = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    T = eye.T_base_cam(joints)
    center = T[:3, :3] @ pc + T[:3, 3]
    if not np.isfinite(center).all():
        diag["reason"] = "nonfinite_center"
        return None
    if not (0.15 <= center[0] <= 0.56 and abs(center[1]) <= 0.32 and
            TABLE_Z + 0.04 <= center[2] <= TABLE_Z + 0.45):
        diag["reason"] = f"palm_out_of_bounds(xyz={np.round(center, 3).tolist()})"
        return None
    diag["reason"] = "ok"
    return center


class PalmTracker:
    def __init__(self, eye, model_path=HAND_MODEL):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self.eye, self.cv2, self.mp = eye, cv2, mp
        self.last_hand_seen = False
        self.last_diag = {}
        self.detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.IMAGE, num_hands=1))

    def observe(self, img, depth, joints, diag=None):
        if diag is None:
            diag = self.last_diag
        diag.clear()
        rgb = self.cv2.cvtColor(img, self.cv2.COLOR_BGR2RGB)
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        self.last_hand_seen = bool(result.hand_landmarks)
        if not self.last_hand_seen:
            diag["reason"] = "mediapipe_no_hand_landmark"
            return None
        p = palm_position(self.eye, result.hand_landmarks[0], depth, joints, diag)
        return p

    def close(self):
        self.detector.close()


def check_palm_path(kin, start, end, palm):
    """Check the fingertip clearance near the measured palm along the commanded path."""
    count = max(1, int(np.ceil(np.max(np.abs(np.subtract(end, start))) / 0.005)))
    for joints in np.linspace(start, end, count + 1):
        tip = tip_position(kin, joints)
        if np.linalg.norm(tip[:2] - palm[:2]) < 0.10 and tip[2] - palm[2] < 0.04:
            raise GuardStop("handover path too close to palm")


def check_search_path(kin, start, end, *, raising=False):
    """Legacy helper kept for import compatibility (new search uses Cartesian IK waypoints)."""
    count = max(1, int(np.ceil(np.max(np.abs(np.subtract(end, start))) / 0.005)))
    for joints in np.linspace(start, end, count + 1):
        tip = tip_position(kin, joints)
        if not (0.08 <= tip[0] <= 0.62 and abs(tip[1]) <= 0.36 and tip[2] >= TABLE_Z + 0.12):
            raise GuardStop("search path exceeds workspace")
