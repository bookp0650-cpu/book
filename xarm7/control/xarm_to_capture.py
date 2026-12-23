#!/usr/bin/env python3
"""Move xArm7 directly from its current joints to the saved right CAPTURE pose."""

import argparse
import math
from pathlib import Path
import time

import yaml
from xarm.wrapper import XArmAPI

from xarm7.control import xarm_init_to_capture as source
from xarm7.control.xarm7 import CAPTURE_RIGHT_STRAGE, XArm7


ARRIVAL_TOLERANCE_RAD = math.radians(1.0)
MOTION_TIMEOUT_SEC = 120.0


def load_capture_target():
    """Read the final CAPTURE joint angles used by xarm_init_to_capture."""
    path = Path(source.BASE_DIR) / source.YAML_NAME
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    waypoints = data["waypoints"]
    if data.get("joint_order") != [f"joint{i}" for i in range(1, 8)]:
        raise RuntimeError(f"Unexpected joint order: {path}")
    if not waypoints or waypoints[-1].get("name") != "p3":
        raise RuntimeError(f"CAPTURE final waypoint missing: {path}")
    target_deg = waypoints[-1]["q"]
    if len(target_deg) != 7 or not all(math.isfinite(float(q)) for q in target_deg):
        raise RuntimeError(f"Invalid CAPTURE joint angles: {path}")
    if target_deg != CAPTURE_RIGHT_STRAGE:
        raise RuntimeError("Route end differs from shared CAPTURE_RIGHT_STRAGE")
    return source.deg2rad_list(target_deg)


def close_to(actual, target, tolerance=ARRIVAL_TOLERANCE_RAD):
    return (len(actual) == len(target) == 7
            and all(math.isfinite(float(a)) and abs(float(a) - b) <= tolerance
                    for a, b in zip(actual, target)))


def check_status(arm, where, allow_moving=False):
    state = arm.get_state()
    error, warning = arm.get_err_warn()
    if not allow_moving:
        print(f"xArm status at {where}: state={state}, error={error}, warning={warning}")
    # set_state(0) is a command; get_state() normally reports 2 when READY.
    allowed_states = (0, 1, 2) if allow_moving else (0, 2)
    if state not in allowed_states or error != 0 or warning != 0:
        raise RuntimeError(
            f"xArm not ready at {where}: state={state}, error={error}, "
            f"warning={warning}; no further motion sent"
        )


def preflight_controller(host):
    """Inspect a stopped controller before XArm7's normal initialization.

    The normal constructor can clear SDK errors. Only enter it when no error
    or warning exists; states 4 and 5 may then be handled by its normal enable path.
    """
    probe = XArmAPI(host, is_radian=True)
    try:
        code, state = probe.get_state()
        if code != 0:
            raise RuntimeError(f"Pre-initialization get_state failed: SDK code={code}")
        code, err_warn = probe.get_err_warn_code()
        if code != 0:
            raise RuntimeError(f"Pre-initialization get_err_warn_code failed: SDK code={code}")
        if not isinstance(err_warn, (list, tuple)) or len(err_warn) < 2:
            raise RuntimeError(f"Invalid pre-initialization error response: {err_warn!r}")
        error, warning = int(err_warn[0]), int(err_warn[1])
        print(f"xArm status before initialization: "
              f"state={state}, error={error}, warning={warning}")
        if state not in (0, 2, 4, 5) or error != 0 or warning != 0:
            raise RuntimeError(
                f"Controller cannot be initialized automatically: "
                f"state={state}, error={error}, warning={warning}"
            )
    finally:
        probe.disconnect()


def check_joint_limit(arm, joints, where):
    code, at_limit = arm.arm.is_joint_limit(joints, is_radian=True)
    if code != 0 or at_limit is not False:
        raise RuntimeError(
            f"Joint limit check failed at {where}: SDK code={code}, "
            f"at_limit={at_limit}; no motion sent"
        )


def wait_for_arrival(arm, target):
    deadline = time.monotonic() + MOTION_TIMEOUT_SEC
    while time.monotonic() < deadline:
        check_status(arm, "moving", allow_moving=True)
        moving = arm.arm.get_is_moving()
        actual = arm.get_joint_angle(is_radian=True)
        if not moving and close_to(actual, target):
            check_status(arm, "arrival")
            return
        time.sleep(0.1)
    raise RuntimeError(
        f"MoveJ completion timed out after {MOTION_TIMEOUT_SEC}s: "
        f"state={arm.get_state()}, error/warning={arm.get_err_warn()}, "
        f"joints={arm.get_joint_angle(is_radian=True)}"
    )


def move_to_capture(arm, target):
    """Send one joint-space MoveJ to CAPTURE from the current joint angles."""
    print("=" * 40)
    print("xArm7 Move to CAPTURE")
    print("=" * 40)
    check_status(arm, "connection")
    current = arm.get_joint_angle(is_radian=True)
    current_tcp = arm.get_tcp_pose(is_radian=True)
    if len(current) != 7 or not all(math.isfinite(float(q)) for q in current):
        raise RuntimeError(f"Invalid current joint angles: {current}")
    print(f"Current joint angles : {current}  (rad)")
    print(f"Current TCP pose     : {current_tcp}  (mm, rad)")
    print(f"Target joint angles  : {target}  (rad)")
    print("Target pose          : CAPTURE")
    check_joint_limit(arm, current, "current pose")
    check_joint_limit(arm, target, "CAPTURE target")

    if not close_to(current, target):
        print("\nMoving to CAPTURE...")
        check_status(arm, "before MoveJ")
        code = arm.arm.set_servo_angle(
            angle=target,
            speed=source.DEFAULT_SPEED,
            mvacc=source.DEFAULT_ACCEL,
            is_radian=True,
            wait=False,
        )
        if code != 0:
            raise RuntimeError(
                f"MoveJ to CAPTURE failed: SDK code={code}, "
                f"state={arm.get_state()}, error/warning={arm.get_err_warn()}"
            )
        wait_for_arrival(arm, target)
        print("\nMoveJ completed.")
    else:
        print("\nAlready at CAPTURE; no motion sent.")

    check_status(arm, "final")
    final = arm.get_joint_angle(is_radian=True)
    final_tcp = arm.get_tcp_pose(is_radian=True)
    print(f"\nFinal joint angles   : {final}  (rad)")
    print(f"Final TCP pose       : {final_tcp}  (mm, rad)")
    if not close_to(final, target):
        raise RuntimeError("Final joints are outside CAPTURE arrival tolerance")
    print("\nCAPTURE POSITION REACHED")
    print("=" * 40)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-check", action="store_true",
                        help="validate the saved route without connecting to xArm")
    args = parser.parse_args(argv)
    target = load_capture_target()
    if args.offline_check:
        print("CAPTURE target validated against existing definitions")
        print(f"Target joint angles (rad): {target}")
        print(f"Speed={source.DEFAULT_SPEED} rad/s, "
              f"acceleration={source.DEFAULT_ACCEL} rad/s^2")
        return 0

    import rclpy

    node = None
    arm = None
    rclpy.init()
    try:
        node = rclpy.create_node("xarm_to_capture")
        preflight_controller(source.XARM_HOST)
        # Match the working scripts' normal connection/initialization path.
        arm = XArm7(node=node, host=source.XARM_HOST)
        time.sleep(1.5)
        check_status(arm, "after initialization")
        move_to_capture(arm, target)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"\nCAPTURE MOVE FAILED: {exc}")
        return 1
    finally:
        if arm is not None:
            arm.disconnect()
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
