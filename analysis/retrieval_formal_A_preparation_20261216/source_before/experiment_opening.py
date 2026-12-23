"""Dedicated, single-command opening with measured completion and durable evidence.

No SDK import or reconnection. The caller owns emergency stop and hardware cleanup.
The constant policy matches shared open_until_width (gravity=False). Partial
backlash removal is applied once, before the original position clamp.
"""
from datetime import datetime
import math
from pathlib import Path
import sys
import time

from experiment_runtime import atomic_json

POLL_INTERVAL_S = 0.05  # Existing DXL_MONITOR_INTERVAL_SEC.
STABLE_SAMPLES = 3
VELOCITY_UNIT_RPM = 0.229  # X-series Present Velocity register unit.
COUNTS_PER_REVOLUTION = 4096


class OpeningError(RuntimeError):
    pass


def check_monitor(monitor):
    if monitor.is_abnormal():
        raise OpeningError('monitor_abnormal')
    state, error, warning = monitor.get_status()
    if state is None or state in (4, 5) or error != 0:
        raise OpeningError(f'monitor_not_ready_or_unsafe: {state}, {error}, {warning}')


def _integer(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value:
        raise OpeningError(f'invalid_{label}: {value!r}')
    if not -(2**31) <= value < 2**31:
        raise OpeningError(f'out_of_range_{label}: {value!r}')
    return int(value)


def _returned(value, label):
    if value is False or (isinstance(value, int) and not isinstance(value, bool) and value != 0):
        raise OpeningError(f'{label}_failed: {value!r}')


def wait_budget(distance, position_threshold, velocity_threshold):
    # Conservative *deadline policy*, not a prediction or a claimed motor speed.
    # A stroke at the existing stop-threshold speed plus two position tolerances
    # and the stability window. No success is inferred from elapsed time.
    counts_per_s = velocity_threshold * VELOCITY_UNIT_RPM * COUNTS_PER_REVOLUTION / 60.
    return (abs(distance) + 2 * position_threshold) / counts_per_s + STABLE_SAMPLES * POLL_INTERVAL_S


def open_verified(dxl, width, *, config, monitor, log_path, clock=time,
                  effective_backlash_counts=None, backlash_metadata=None):
    path = Path(log_path)
    if path.exists():
        raise OpeningError('opening_log_exists; refusing a second relative command')
    started = clock.monotonic()
    stamp = lambda: datetime.now().astimezone().isoformat()
    record = dict(schema_version=1, status='started', success=False, started_at=stamp(),
        requested_width_mm=float(width), calibrated_width_mm=None, gravity=False,
        position_before_command=None, target_position=None, final_position=None,
        command_requested_at=None, command_returned_at=None, completed_at=None,
        command_count=0, command_returned=False, samples=[], reason=None,
        position_unit='motor encoder counts', velocity_unit='raw Present Velocity counts',
        width_definition='requested/calibrated algorithm input; not measured jaw separation',
        configuration=dict(config),
        velocity_threshold=config['velocity_threshold'], position_threshold=config['position_threshold'],
        stable_samples_required=STABLE_SAMPLES, poll_interval_s=POLL_INTERVAL_S,
        timeout_policy='(abs(goal-start)+2*position_threshold)/(velocity_threshold*0.229*4096/60)+3*0.05')
    command_started = None
    torque_enable_attempted = False
    try:
        atomic_json(path, record)  # Must be durable before any device write.
        if backlash_metadata is not None:
            record['backlash'] = dict(backlash_metadata)
            if backlash_metadata.get('validation_error'):
                raise OpeningError(backlash_metadata['validation_error'])
        nominal = _integer(config['backlash'], 'nominal_backlash_counts')
        # The no-metadata form preserves the former low-level API as constant
        # compensation. Production always supplies verified pose metadata.
        effective = nominal if effective_backlash_counts is None else _integer(
            effective_backlash_counts, 'effective_backlash_counts')
        if nominal < 0 or not 0 <= effective <= nominal:
            raise OpeningError('invalid_effective_backlash_range')
        if backlash_metadata is None:
            if effective != nominal:
                raise OpeningError('partial_backlash_requires_validated_pose_metadata')
            record['backlash'] = dict(policy='constant', policy_version=1, k=1.0,
                nominal_backlash_counts=nominal, effective_backlash_counts=effective,
                removed_backlash_counts=0, angle_source='legacy_low_level_constant_call')
        else:
            if (effective_backlash_counts is None
                    or backlash_metadata.get('nominal_backlash_counts') != nominal
                    or backlash_metadata.get('effective_backlash_counts') != effective
                    or backlash_metadata.get('removed_backlash_counts') != nominal-effective):
                raise OpeningError('inconsistent_backlash_metadata')
        removed = nominal-effective
        if not math.isfinite(record['requested_width_mm']) or record['requested_width_mm'] <= 0:
            raise OpeningError('invalid_requested_width')
        check_monitor(monitor)
        calibrated = (float(width) - config['calib_b']) / config['calib_a']
        record['calibrated_width_mm'] = calibrated
        asin_value = (calibrated + 20) / 80 - config['theta_zero']
        if not -1 <= asin_value <= 1:
            raise OpeningError('opening_asin_out_of_range')
        baseline_d_step = int(config['gear_ratio'] * math.asin(asin_value) * config['rad_to_step'] + config['backlash'])
        d_step = baseline_d_step - removed
        check_monitor(monitor)
        torque_enable_attempted = True
        _returned(dxl.enable_torque(config['gripper_id']), 'enable_torque')
        check_monitor(monitor)
        initial = _integer(dxl.read_position(config['gripper_id']), 'position')
        goal = max(config['close'], min(initial + d_step, config['full_open']))
        record.update(baseline_delta_counts=baseline_d_step,
            baseline_target_before_clamp=initial+baseline_d_step,
            baseline_target_position=max(config['close'], min(initial+baseline_d_step, config['full_open'])),
            target_before_clamp=initial+d_step, target_after_clamp=goal,
            corrected_target_position=goal, target_clamped=(goal != initial+d_step))
        pos_threshold, vel_threshold = config['position_threshold'], config['velocity_threshold']
        if pos_threshold <= 0 or vel_threshold <= 0:
            raise OpeningError('invalid_existing_thresholds')
        distance = goal - initial
        budget = wait_budget(distance, pos_threshold, vel_threshold)
        record.update(position_before_command=initial, target_position=goal,
                      commanded_delta_counts=distance, timeout_s=budget, status='command_pending')
        check_monitor(monitor)
        # Intent persisted before the sole write. A failed/uncertain reply is never retried.
        record.update(command_count=1, command_requested_at=stamp(), status='command_requested')
        atomic_json(path, record)
        b = record['backlash']
        print(f"[BACKLASH] policy={b['policy']} book_tilt={b.get('theta_deg')} deg "
              f"ratio={b['k']:.3f} nominal={nominal} effective={effective} removed={removed}")
        print(f"[GRIPPER] requested_width={float(width):.3f} mm calibrated_width={calibrated:.3f} mm "
              f"baseline_goal={record['baseline_target_position']} corrected_goal={goal}")
        command_started = clock.monotonic()
        record['command_called_at'] = stamp()
        record['command_monotonic_s'] = command_started
        deadline = command_started + budget
        _returned(dxl.write_position(config['gripper_id'], goal), 'write_position')
        record.update(command_returned=True, command_returned_at=stamp(), status='waiting')
        atomic_json(path, record)
        stable = stalled = 0
        motion_seen = distance == 0
        while True:
            check_monitor(monitor)
            if clock.monotonic() >= deadline:
                raise OpeningError('opening_timeout')
            sample = dict(at=stamp(), elapsed_s=clock.monotonic()-command_started,
                          position=None, velocity=None)
            record['samples'].append(sample)
            position = _integer(dxl.read_position(config['gripper_id']), 'position')
            sample['position'] = position
            check_monitor(monitor)
            velocity = _integer(dxl.read_velocity(config['gripper_id']), 'velocity')
            sample.update(velocity=velocity, position_error_counts=goal-position,
                          read_completed_elapsed_s=clock.monotonic()-command_started)
            check_monitor(monitor)
            if clock.monotonic() >= deadline:
                raise OpeningError('opening_timeout_during_read')
            if position < min(initial, goal)-pos_threshold or position > max(initial, goal)+pos_threshold:
                raise OpeningError('position_outside_commanded_travel')
            motion_seen |= abs(velocity) >= vel_threshold or abs(position-initial) >= min(pos_threshold, abs(distance))
            near = abs(goal-position) < pos_threshold
            slow = abs(velocity) < vel_threshold
            stable = stable + 1 if near and slow and motion_seen else 0
            stalled = stalled + 1 if not near and slow and motion_seen else 0
            sample.update(motion_observed=bool(motion_seen), stable_samples=stable,
                          stopped_before_target_samples=stalled)
            record['final_position'] = position
            record['final_velocity'] = velocity
            atomic_json(path, record)
            if stalled >= STABLE_SAMPLES:
                raise OpeningError('stopped_before_target')
            if stable >= STABLE_SAMPLES:
                record.update(success=True, status='completed', completed_at=stamp(),
                              reason='target_reached_and_velocity_stable',
                              opening_time_s=clock.monotonic()-command_started)
                break
            # Poll pacing only; the position/velocity condition determines completion.
            clock.sleep(min(POLL_INTERVAL_S, max(0., deadline-clock.monotonic())))
    except BaseException as exc:
        record.update(success=False, status='failed', reason=f'{type(exc).__name__}: {exc}')
        # Same existing torque-OFF API as grasp failure/main cleanup. Do not
        # leave this motor moving while tracker.stop joins its camera thread.
        if torque_enable_attempted:
            try:
                _returned(dxl.disable_torque(config['gripper_id']), 'failure_torque_off')
                record['failure_torque_off'] = {'success': True}
            except BaseException as off_exc:
                record['failure_torque_off'] = {'success': False, 'error': str(off_exc)}
                print(f'[OPENING STOP ERROR] {off_exc}', file=sys.stderr, flush=True)
        raise
    finally:
        record['finished_at'] = stamp()
        record['elapsed_s'] = clock.monotonic()-started
        if command_started is not None:
            record['command_elapsed_s'] = clock.monotonic()-command_started
        atomic_json(path, record)
    return record
