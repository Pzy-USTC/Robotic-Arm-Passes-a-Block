"""Shared limits for the calibrated Piper, 33–35 mm cube and wrist camera."""

import time

import numpy as np


TABLE_Z = -0.0131
TOOL_LEN = 0.1358
MIN_CLEARANCE = 0.004
OPEN_M = 0.075
CLOSE_M = 0.0


class GuardStop(RuntimeError):
    """End the operation without automatic retry, release or return motion."""


def tip_position(kin, joints):
    transform = kin.fk(joints)
    tip = transform[:3, 3] + TOOL_LEN * transform[:3, 2]
    if not np.isfinite(tip).all() or tip[2] < TABLE_Z + MIN_CLEARANCE:
        raise GuardStop(f"finger centre below clearance or invalid: {tip}")
    return tip


def check_path(kin, start, end):
    """Sample the joint interpolation used by slow_move, including both endpoints."""
    start, end = np.asarray(start), np.asarray(end)
    if start.shape != (6,) or end.shape != (6,) or not np.isfinite([start, end]).all():
        raise GuardStop("invalid joint path")
    if np.any(end < kin.lo) or np.any(end > kin.hi):
        raise GuardStop("target exceeds joint limits")
    count = max(1, int(np.ceil(np.max(np.abs(end - start)) / 0.005)))
    for q in np.linspace(start, end, count + 1):
        tip_position(kin, q)


def guarded_move(driver, bus, kin, target, grip, speed, rate, *, monitor=None, segment_rad=0.05):
    start, _ = driver.read_rad(bus)
    check_path(kin, start, target)
    if monitor is None:
        driver.slow_move(bus, target, grip, speed, rate)
    else:
        # Reacquire the palm between short segments of the approach.
        if not 0 < segment_rad <= 0.08:
            raise GuardStop("invalid monitored motion segment")
        n = max(1, int(np.ceil(np.max(np.abs(np.subtract(target, start))) / segment_rad)))
        for waypoint in np.linspace(start, target, n + 1)[1:]:
            live, _ = driver.read_rad(bus)
            if np.max(np.abs(np.subtract(live, waypoint))) > 0.10:
                raise GuardStop("lost tracking during palm approach")
            check_path(kin, live, waypoint)
            monitor(live)
            driver.slow_move(bus, waypoint.tolist(), grip, speed, rate)
            time.sleep(0.12)
    time.sleep(0.2)
    live, _ = driver.read_rad(bus)
    tip_position(kin, live)
    if np.max(np.abs(np.subtract(live, target))) > 0.10:
        raise GuardStop("joint tracking error exceeds 0.10 rad")
    return live


def width_state(width):
    if not np.isfinite(width) or not 0.0 <= width <= 0.085:
        raise GuardStop(f"invalid gripper feedback: {width}")
    if width >= 0.070:
        return "OPEN"
    if width < 0.012:
        return "EMPTY"
    if 0.020 <= width <= 0.050:
        return "HOLDING"
    return "UNKNOWN"


def command_grip(driver, bus, target, rate=30, timeout=3.0):
    """Only accept settled readings consistent with the requested operation."""
    joints, before = driver.read_rad(bus)
    if target not in (OPEN_M, CLOSE_M):
        raise GuardStop("unsupported grip target")
    if target == CLOSE_M and width_state(before) != "OPEN":
        raise GuardStop("close requires a confirmed open gripper")
    driver.send(bus, joints, target, rate)
    deadline = time.monotonic() + timeout
    width = before
    samples = []
    while time.monotonic() < deadline:
        time.sleep(0.15)
        _, width = driver.read_rad(bus)
        state = width_state(width)
        expected = state == "OPEN" if target == OPEN_M else state in ("EMPTY", "HOLDING")
        if not expected:
            samples.clear()
            continue
        samples = samples[-3:] + [width]
        if len(samples) == 4 and max(samples) - min(samples) < 0.001:
            return width
    raise GuardStop(f"gripper timeout: target={target}, feedback={width}")


def check_palm(reference, fresh, tip=None):
    if fresh is None or not np.isfinite(fresh).all():
        raise GuardStop("lost palm or invalid depth")
    if reference is None or not np.isfinite(reference).all() or np.linalg.norm(np.subtract(fresh, reference)) > 0.06:
        raise GuardStop(f"palm moved {np.linalg.norm(np.subtract(fresh, reference)) * 100:.1f} cm, stop handover")
    if tip is not None:
        delta = np.subtract(tip, fresh)
        if not (np.linalg.norm(delta[:2]) <= 0.04 and 0.03 <= delta[2] <= 0.14):
            raise GuardStop(f"release requires fingertip above current palm (dxdy={np.linalg.norm(delta[:2]):.3f}, dz={delta[2]:.3f})")
