"""Formal75-only backlash schedule and pose checks. No hardware imports.

Angles supplied by recognition are degrees; SDK poses are [mm, mm, mm, rad,
rad, rad]. The mounting/profile declaration is not a physical measurement.
"""
import math
from numbers import Real

from retry_capture import ORIENTATION_TOLERANCE_DEG

BACKLASH_POLICY = 'linear_D'  # 'constant' restores the original count schedule.
BACKLASH_START_ANGLE_DEG = -10.0
BACKLASH_END_ANGLE_DEG = -15.0
BACKLASH_POLICY_VERSION = 1
HAND_MOUNTING = 'left_movable_right_fixed'
MECHANISM_STATE = 'packing_added_reported_transition_and_dimensions_unverified'
POSE_PROFILE = 'formal75_right_shelf_capture_20261216'
REFERENCE_RPY_RAD = (-3.121040, 0.001007, 3.140004)


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'invalid_{label}: {value!r}')
    return float(value)


def settings():
    return dict(policy=BACKLASH_POLICY, policy_version=BACKLASH_POLICY_VERSION,
                start_angle_deg=BACKLASH_START_ANGLE_DEG, end_angle_deg=BACKLASH_END_ANGLE_DEG,
                hand_mounting=HAND_MOUNTING, mechanism_state=MECHANISM_STATE,
                pose_profile=POSE_PROFILE, reference_rpy_rad=list(REFERENCE_RPY_RAD),
                orientation_tolerance_deg=ORIENTATION_TOLERANCE_DEG)


def schedule(theta_deg, nominal_backlash_counts, *, policy=None, start=None, end=None):
    theta = finite(theta_deg, 'theta_deg')
    nominal = finite(nominal_backlash_counts, 'nominal_backlash_counts')
    policy = BACKLASH_POLICY if policy is None else policy
    start = finite(BACKLASH_START_ANGLE_DEG if start is None else start, 'start_angle_deg')
    end = finite(BACKLASH_END_ANGLE_DEG if end is None else end, 'end_angle_deg')
    if policy not in ('constant', 'linear_D') or not -90 < end < start <= 0:
        raise ValueError('invalid_backlash_policy_or_boundaries')
    if not -90 < theta < 90 or nominal < 0 or int(nominal) != nominal or nominal >= 2**31:
        raise ValueError('invalid_angle_range_or_nominal_backlash')
    k = 1.0 if policy == 'constant' else max(0.0, min(1.0, (theta-end)/(start-end)))
    effective = round(int(nominal)*k)  # Python round, as in the saved D analysis.
    return dict(policy=policy, policy_version=BACKLASH_POLICY_VERSION,
                start_angle_deg=start, end_angle_deg=end, theta_deg=theta, k=k,
                nominal_backlash_counts=int(nominal), effective_backlash_counts=effective,
                removed_backlash_counts=int(nominal)-effective)


def validate_recognition_angles(raw_pca_roll_deg, recognized_book_roll_deg):
    raw = finite(raw_pca_roll_deg, 'raw_pca_roll_deg')
    recognized = finite(recognized_book_roll_deg, 'recognized_book_roll_deg')
    if not -180 <= raw <= 180 or not -90 < recognized < 90:
        raise ValueError('unsupported_recognition_angle_range')
    theta = -recognized
    axis_theta = (raw % 180.0)-90.0
    # Detect degree/radian mistakes and PCA branch changes without changing the
    # recognition/reaching algorithm. An unhandled 180-degree branch must stop.
    if not math.isclose(axis_theta, theta, abs_tol=1e-6, rel_tol=0):
        raise ValueError('PCA_axis_and_reaching_roll_disagree')
    return theta


def pose(values, label):
    if values is None or len(values) != 6:
        raise ValueError(f'invalid_{label}')
    result = [finite(v, label) for v in values]
    if any(abs(v) > 2*math.pi for v in result[3:]):
        raise ValueError(f'expected_radian_pose_{label}')
    return result


def wrapped_deg(rad):
    return (math.degrees(rad)+180.0) % 360.0-180.0


def evaluate(nominal_backlash_counts, *, raw_pca_roll_deg, recognized_book_roll_deg,
             tcp_pose_before_opening_mm_rad, reaching_diagnostics, side):
    theta = validate_recognition_angles(raw_pca_roll_deg, recognized_book_roll_deg)
    result = schedule(theta, nominal_backlash_counts)
    if (side != 'right' or HAND_MOUNTING != 'left_movable_right_fixed'
            or POSE_PROFILE != 'formal75_right_shelf_capture_20261216'
            or not isinstance(MECHANISM_STATE, str) or not MECHANISM_STATE.strip()):
        raise ValueError('unsupported_shelf_mounting_or_mechanism_profile')
    if not isinstance(reaching_diagnostics, dict):
        raise ValueError('missing_reaching_diagnostics')
    d = reaching_diagnostics
    if d.get('approach_side') != side or d.get('approach_sdk_return') is False or d.get('approach_sdk_return') != 0:
        raise ValueError('reaching_side_or_completion_not_verified')
    before = pose(d.get('approach_pose_before_motion'), 'approach_pose_before_motion')
    commanded = pose(d.get('commanded_tcp_pose'), 'commanded_tcp_pose')
    actual = pose(tcp_pose_before_opening_mm_rad, 'tcp_pose_before_opening')
    reference_errors = [wrapped_deg(a-b) for a,b in zip(before[3:], REFERENCE_RPY_RAD)]
    relative_error = wrapped_deg(commanded[3]-before[3]-math.radians(recognized_book_roll_deg))
    # Command construction is deterministic; this is not a physical tolerance.
    if abs(relative_error) > 1e-6 or any(abs(wrapped_deg(commanded[i]-before[i])) > 1e-6 for i in (4,5)):
        raise ValueError('relative_roll_command_inconsistent')
    actual_errors = [wrapped_deg(a-b) for a,b in zip(actual[3:], commanded[3:])]
    if any(abs(e) > ORIENTATION_TOLERANCE_DEG for e in reference_errors+actual_errors):
        raise ValueError('unsupported_reference_or_actual_TCP_orientation')
    result.update(raw_pca_roll_deg=float(raw_pca_roll_deg),
        recognized_book_roll_deg=float(recognized_book_roll_deg),
        tcp_pose_before_opening_mm_rad=actual, approach_pose_before_motion_mm_rad=before,
        commanded_tcp_pose_mm_rad=commanded, actual_orientation_error_deg=actual_errors,
        reference_orientation_error_deg=reference_errors,
        actual_relative_roll_deg=wrapped_deg(actual[3]-before[3]),
        side=side, hand_mounting=HAND_MOUNTING, mechanism_state=MECHANISM_STATE,
        pose_profile=POSE_PROFILE, orientation_tolerance_deg=ORIENTATION_TOLERANCE_DEG,
        angle_source='minus recognized_book_roll_deg; PCA axis and actual TCP cross-checked',
        validation_error=None)
    return result


def prepare(nominal_backlash_counts, **context):
    """Preserve invalid context in the opening log; never substitute a policy.

    open_verified rejects validation_error before torque/position writes.
    """
    try:
        return evaluate(nominal_backlash_counts, **context)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return dict(settings(), validation_error=f'{type(exc).__name__}: {exc}',
                    rejected_context=repr(context), nominal_backlash_counts=nominal_backlash_counts)
