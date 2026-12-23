"""Experiment-only return after the existing retreat. No hardware imports."""
from datetime import datetime
import math
import time


POSITION_TOLERANCE_MM = 5.0  # Same position tolerance as the existing capture return.
ORIENTATION_TOLERANCE_DEG = 1.0


class CorrectionLimitExceeded(RuntimeError):
    """Only a valid, finite correction plan may enter the recognition retry."""

    def __init__(self, correction, limit):
        delta = float(correction['delta_robot_y_mm'])
        if not math.isfinite(delta) or not math.isfinite(limit) or limit <= 0:
            raise RuntimeError('Invalid correction request/limit; retry forbidden')
        self.correction = correction
        self.limit = limit
        super().__init__(f'Reprojection correction {delta:+.2f} mm reaches/exceeds {limit:.1f} mm limit')


def retreat_before_insertion(arm, monitor, safe_motion, initial_pose, planning_pose,
                             reaching, side, stopped_check, close_hand, record):
    """Withdraw along X to the existing capture clearance, then close the hand.

    Unlike the post-insertion current recovery, no stop-state reset is needed:
    require an already healthy, stopped arm/hand. Keep Y/Z/RPY unchanged near
    the book. The shared capture-return gate handles the remaining axes later.
    """
    started = time.perf_counter()
    data = {'status': 'failed', 'stage': 'precheck', 'motion_called': False,
            'motion_completed': False, 'hand_close_result': None}
    try:
        capture = pose_values(initial_pose)
        planned = pose_values(planning_pose)
        target = pose_values(reaching['commanded_tcp_pose'])
        sdk = reaching.get('approach_sdk_return')
        if not (sdk is True or (sdk is not False and sdk == 0)):
            raise RuntimeError('Reaching SDK completion not verified; retry forbidden')
        require_monitor_ready(monitor)
        stopped_check()
        before = pose_values(arm.get_tcp_pose(is_radian=True))
        data.update(pose_before_mm_rad=before, monitor_status=list(monitor.get_status()),
                    arm_and_hand_stopped=True, reaching_target_pose_mm_rad=target)
        for expected in (planned, target):
            distance, angles = pose_error(before, expected)
            if distance > 1.0 or max(map(abs, angles)) > ORIENTATION_TOLERANCE_DEG:
                raise RuntimeError('Pre-insertion reaching pose not verified; retry forbidden')
        # Existing insertion directions are +X (right) / -X (left).
        dx = capture[0] - before[0]
        if side not in ('right', 'left') or (dx >= 0 if side == 'right' else dx <= 0):
            raise RuntimeError('Capture X is not behind the pre-insertion pose')
        retreat = before.copy()
        retreat[0] = capture[0]
        data.update(retreat_target_pose_mm_rad=retreat, stage='retreat')

        def move():
            data['motion_called'] = True
            result = arm._moveL(retreat, velocity=80.0, acceleration=40.0, asynchronous=False)
            data['sdk_return'] = result
            data['motion_completed'] = result is True or (result is not False and result == 0)
            return result

        safe_motion(move, monitor, 'correction_limit_retreat')
        require_monitor_ready(monitor)
        stopped_check()
        after = pose_values(arm.get_tcp_pose(is_radian=True))
        distance, angles = pose_error(after, retreat)
        data.update(pose_after_mm_rad=after, position_error_mm=distance,
                    orientation_error_deg=angles)
        if (not data['motion_completed'] or distance > POSITION_TOLERANCE_MM
                or max(map(abs, angles)) > ORIENTATION_TOLERANCE_DEG):
            raise RuntimeError('Pre-insertion retreat arrival not verified; hand close blocked')
        data['stage'] = 'hand_close'
        data['hand_close_result'] = close_hand()
        require_monitor_ready(monitor)
        stopped_check()
        data.update(status='completed', stage='completed')
        return retreat
    except BaseException as exc:
        data['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        data['retreat_and_close_time_s'] = time.perf_counter() - started
        record(data)


def pose_values(pose):
    values = [float(v) for v in pose]
    if len(values) != 6 or not all(math.isfinite(v) for v in values):
        raise RuntimeError('Invalid measured/target TCP pose')
    return values


def pose_error(actual, target):
    position = math.sqrt(sum((a - b) ** 2 for a, b in zip(actual[:3], target[:3])))
    angles = [math.degrees(math.atan2(math.sin(a - b), math.cos(a - b)))
              for a, b in zip(actual[3:], target[3:])]
    return position, angles


def require_monitor_ready(monitor):
    if monitor.is_abnormal():
        raise RuntimeError('Retry capture blocked: monitor abnormal')
    state, error, warning = monitor.get_status()
    if state is None or state in (4, 5) or error != 0:
        raise RuntimeError(f'Retry capture blocked: state={state}, error={error}, warning={warning}')


def return_to_initial_capture(arm, monitor, safe_motion, initial_pose, context,
                              stopped_check, record):
    """Run only after the original stop/retreat and archive have completed.

    Elapsed time includes pre/post TCP and stopped-state checks, excludes the
    original retreat, recognition and the record callback. Failures are timed
    as failed return operations, never represented as successful movement.
    """
    started = time.perf_counter()
    data = {**context, 'started_at': datetime.now().astimezone().isoformat(),
            'target_pose_mm_rad': None, 'pose_before_mm_rad': None,
            'pose_after_mm_rad': None, 'motion_called': False,
            'motion_completed': False, 'sdk_return': None, 'status': 'failed',
            'position_tolerance_mm': POSITION_TOLERANCE_MM,
            'orientation_tolerance_deg': ORIENTATION_TOLERANCE_DEG}
    try:
        target = pose_values(initial_pose)
        retreat_target = pose_values(context['retreat_target_pose_mm_rad'])
        data['target_pose_mm_rad'] = target
        require_monitor_ready(monitor)
        stopped_check()
        before = pose_values(arm.get_tcp_pose(is_radian=True))
        data['pose_before_mm_rad'] = before
        distance, angles = pose_error(before, retreat_target)
        data['retreat_position_error_mm'] = distance
        data['retreat_orientation_error_deg'] = angles
        if distance > POSITION_TOLERANCE_MM or max(map(abs, angles)) > ORIENTATION_TOLERANCE_DEG:
            raise RuntimeError('Original retreat arrival not verified; no capture-return command sent')

        def move():
            data['motion_called'] = True
            result = arm._moveL(target, velocity=80.0, acceleration=40.0, asynchronous=False)
            data['sdk_return'] = result
            data['motion_completed'] = result is True or (result is not False and result == 0)
            return result

        safe_motion(move, monitor, 'retry_capture_return')
        require_monitor_ready(monitor)
        stopped_check()
        after = pose_values(arm.get_tcp_pose(is_radian=True))
        data['pose_after_mm_rad'] = after
        if not data['motion_called'] or not data['motion_completed']:
            raise RuntimeError('Capture-return motion skipped or failed')
        distance, angles = pose_error(after, target)
        data['position_error_mm'] = distance
        data['orientation_error_deg'] = angles
        if distance > POSITION_TOLERANCE_MM or max(map(abs, angles)) > ORIENTATION_TOLERANCE_DEG:
            raise RuntimeError('Capture-return position/orientation mismatch')
        data['status'] = 'completed'
        return data
    except BaseException as exc:
        data['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        data['capture_return_time_s'] = time.perf_counter() - started
        data['finished_at'] = datetime.now().astimezone().isoformat()
        record(data)
