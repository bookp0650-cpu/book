"""Hand-only measurement tool; importing this module never imports a hardware SDK.

Run from the project root:
  python -B -m Dynamixel_win_pro_hand_book.HandBook_Retrieval_calibration

Normal mode calls the production open_until_width unchanged. A restricted proxy
intercepts its actual read/write arguments and asks Enter before transmission.
Normal mode opens once to TEST_WIDTH_MM, then closes after a second Enter.
Calibration mode bypasses A/B and uses the verified production increment model.
No coefficients are installed. Calibration fits w_real = A*w_hat + B, for one
fixed pose and opening direction, within 5 encoder steps of the first start.
Exit (including Ctrl+C) uses production torque-off/port-close cleanup, never grasp.
Only run with an empty, supported hand and exclusive access to its serial port.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid
from zoneinfo import ZoneInfo

TEST_WIDTH_MM = 20.0

SOURCE_CONTRACT = '3e48cddfa5e0ba634c0ede8f775be24ce71ac0fc732bceccb360be48828790e2'
START_TOLERANCE_STEPS = 5
ARRIVAL_TIMEOUT_S = 5.0
POLL_INTERVAL_S = 0.05
STABLE_SAMPLES = 3
FORMULAS = {
    'normal': 'wc=(requested_mm-B)/A; calls production open_until_width(gravity=False)',
    'calibration': 'wc=model_input_mm; no A/B applied',
    'increment': 'int(G*asin((wc+20)/80-theta0)*R+BL)',
    'goal': 'clip(calculation_start_steps+increment, CLOSE, FULL_OPEN); gravity=False',
    'inverse': '80*(sin((arrival_steps-start_steps-BL)/(R*G))+theta0)-20',
    'fit': 'w_real=A*w_hat+B; numpy.polyfit(w_hat, w_real, 1)',
    'error': 'measured_mm-input_mm; calibration input is UNCALIBRATED model input, not a calibrated real-width request',
}
CSV_FIELDS = ['measurement_id', 'timestamp', 'mode', 'pose_label', 'input_mm',
              'current_A', 'current_B', 'corrected_width_mm', 'calculation_start_steps',
              'start_steps', 'increment_steps', 'unclipped_target_steps', 'target_steps',
              'clipped', 'gravity', 'send_attempt_target_steps', 'sent_target_steps',
              'send_status', 'arrival_steps', 'arrival_velocity_raw', 'arrival_status',
              'measured_mm', 'signed_error_mm', 'absolute_error_mm', 'w_hat_mm',
              'reference_start_steps', 'start_action', 'conditions_confirmed',
              'close_status', 'close_position_steps', 'status', 'exclusion_reasons', 'error']


class MeasurementAbort(BaseException):
    """Bypass production Exception handlers: no bus recovery/repeated relative move."""


def timestamp():
    return datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(timespec='milliseconds')


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('有限の数値を入力してください')
    return value


def confirm_enter(ask, prompt):
    if ask(prompt) != '':
        raise MeasurementAbort('Enter以外が入力されたため、動作をキャンセルしました')


def settings_from(module):
    names = ['GRIPPER_ID', 'GRIPPER_CALIB_A', 'GRIPPER_CALIB_B', 'GRIPPER_CLOSE',
             'GRIPPER_FULL_OPEN', 'GRIPPER_BL', 'GRIPPER_THETA_0', 'GRIPPER_R2S',
             'GRIPPER_GR', 'VELOCITY_THRESHOLD', 'POSITION_THRESHOLD', 'PORT', 'BAUDRATE']
    cfg = {name: getattr(module, name) for name in names}
    for name, value in cfg.items():
        if name != 'PORT':
            finite(value)
    if (cfg['GRIPPER_CALIB_A'] == 0 or cfg['GRIPPER_R2S'] <= 0 or cfg['GRIPPER_GR'] <= 0
            or cfg['GRIPPER_CLOSE'] >= cfg['GRIPPER_FULL_OPEN']
            or cfg['VELOCITY_THRESHOLD'] <= 0 or cfg['POSITION_THRESHOLD'] < 0):
        raise ValueError('不正な設定値。ハンドには接続しません')
    return cfg


def verify_source(path):
    tree = ast.parse(Path(path).read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('calib_width', 'open_until_width')]
    digest = hashlib.sha256(ast.dump(ast.Module(body=functions, type_ignores=[]),
                                    include_attributes=False).encode()).hexdigest()
    if digest != SOURCE_CONTRACT:
        raise ValueError('出庫用の開口関数が変更されています。計算式とラッパーを再確認してください')
    return digest


def plan_motion(model_width, start, cfg):
    wc = finite(model_width)
    u = (wc + 20) / 80 - cfg['GRIPPER_THETA_0']
    if not -1 <= u <= 1:
        raise ValueError('現行開口式のasin入力範囲外')
    increment = int(cfg['GRIPPER_GR'] * math.asin(u) * cfg['GRIPPER_R2S'] + cfg['GRIPPER_BL'])
    raw = int(start) + increment
    target = max(cfg['GRIPPER_CLOSE'], min(raw, cfg['GRIPPER_FULL_OPEN']))
    return {'corrected_width_mm': wc, 'calculation_start_steps': int(start),
            'increment_steps': increment, 'unclipped_target_steps': raw,
            'target_steps': int(target), 'clipped': target != raw, 'gravity': False}


def inverse_width(arrival, start, cfg):
    angle = (finite(arrival) - finite(start) - cfg['GRIPPER_BL']) / cfg['GRIPPER_R2S']
    return 80 * (math.sin(angle / cfg['GRIPPER_GR']) + cfg['GRIPPER_THETA_0']) - 20


def atomic_write(path, text):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class Journal:
    def __init__(self, root, mode, cfg, pose, sources):
        stamp = datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%Y%m%d_%H%M%S_%f')
        self.directory = Path(root) / f'{stamp}_{mode}_{uuid.uuid4().hex[:8]}'
        self.directory.mkdir(parents=True, exist_ok=False)
        self.rows = []
        self.cfg = cfg
        self.metadata = {'mode': mode, 'pose_label': pose, 'settings': cfg,
                         'formulas': FORMULAS, 'source_provenance': sources,
                         'start_tolerance_steps': START_TOLERANCE_STEPS,
                         'arrival_timeout_s': ARRIVAL_TIMEOUT_S,
                         'stable_samples': STABLE_SAMPLES, 'gravity': False,
                         'exit_policy': 'production torque off and port close; no automatic grasp',
                         'created_at': timestamp()}
        self.json('settings_and_formulas.json', self.metadata)
        self.save()

    def json(self, name, value):
        atomic_write(self.directory / name, json.dumps(value, ensure_ascii=False, indent=2,
                                                       allow_nan=False) + '\n')

    def event(self, kind, **data):
        with (self.directory / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'timestamp': timestamp(), 'kind': kind, **data},
                                    ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def save(self):
        self.json('measurements.json', self.rows)
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in self.rows:
            values = {key: row.get(key) for key in CSV_FIELDS}
            values['exclusion_reasons'] = ';'.join(row.get('exclusion_reasons', []))
            writer.writerow(values)
        atomic_write(self.directory / 'measurements.csv', stream.getvalue())


class GripperOnly:
    """Record real API arguments; forbid spacer operations and automatic recovery.

    SDK failures become BaseException so production open_until_width cannot
    replace this proxy with an unobserved connection or replay a relative move.
    During existing cleanup, ordinary exceptions are retained so port-close is
    still attempted after torque-off failure.
    """
    def __init__(self, raw, cfg, journal, ask=input):
        self.raw, self.cfg, self.journal, self.ask = raw, cfg, journal, ask
        self.row = None
        self.operation = 'idle'
        self.calculation_start = None
        self.cleanup_errors = []

    def _io(self, method, motor_id=None, *args):
        if motor_id is not None and motor_id != self.cfg['GRIPPER_ID']:
            raise MeasurementAbort('スペーサへのアクセスを拒否しました')
        try:
            result = getattr(self.raw, method)(*(() if motor_id is None else (motor_id,)), *args)
            if method.startswith('read_'):
                finite(result)
            return result
        except Exception as exc:
            if self.operation == 'cleanup':
                self.cleanup_errors.append(f'{method}: {exc}')
                raise
            raise MeasurementAbort(f'{method}: 通信異常。自動再試行せず終了します: {exc}') from exc

    def enable_torque(self, motor_id):
        return self._io('enable_torque', motor_id)

    def disable_torque(self, motor_id):
        return self._io('disable_torque', motor_id)

    def set_mode_ex_position(self, motor_id):
        return self._io('set_mode_ex_position', motor_id)

    def close_port(self):
        return self._io('close_port')

    def read_position(self, motor_id):
        value = int(self._io('read_position', motor_id))
        if self.operation == 'opening':
            self.calculation_start = value
        return value

    def read_velocity(self, motor_id):
        return self._io('read_velocity', motor_id)

    def write_position(self, motor_id, goal):
        if motor_id != self.cfg['GRIPPER_ID']:
            raise MeasurementAbort('スペーサへの指令を拒否しました')
        if not self.cfg['GRIPPER_CLOSE'] <= goal <= self.cfg['GRIPPER_FULL_OPEN']:
            raise MeasurementAbort('既存可動範囲外の指令を拒否しました')
        if self.operation == 'closing':
            if goal != self.cfg['GRIPPER_CLOSE']:
                raise MeasurementAbort('確認した閉位置以外への指令を拒否しました')
            self.journal.event('explicit_close_send_attempt', target_steps=goal)
            return self._io('write_position', motor_id, goal)
        if self.operation != 'opening' or self.row is None or self.calculation_start is None:
            raise MeasurementAbort('確認されていない位置指令を拒否しました')
        row = self.row
        try:
            plan = plan_motion(row['corrected_width_mm'], self.calculation_start, self.cfg)
            row.update(plan)
            if goal != plan['target_steps']:
                raise MeasurementAbort('出庫関数の指令値と表示用計算が一致しません')
            if plan['increment_steps'] <= 0 or goal <= self.calculation_start:
                row['exclusion_reasons'].append('not_opening_direction')
                raise MeasurementAbort('開口方向にならない計測指令を拒否しました')
            if plan['clipped']:
                row['exclusion_reasons'].append('range_clipped')
            self.journal.save()
            print(f"要求値: {row['input_mm']:.6f} mm / 補正後幅: {row['corrected_width_mm']:.6f} mm")
            print(f"A={self.cfg['GRIPPER_CALIB_A']}, B={self.cfg['GRIPPER_CALIB_B']}, gravity=False")
            print(f"開口前位置: {self.calculation_start} step / 増分: {plan['increment_steps']} step")
            print(f"制限前目標: {plan['unclipped_target_steps']} / 制限後目標: {goal} step")
            if plan['clipped']:
                print('可動範囲で制限されています。この点は回帰から除外します。')
            confirm_enter(self.ask, '無負荷・姿勢・開口経路の安全を確認し、Enterで開口: ')
            row['conditions_confirmed'] = True
            # Fresh physical start, after human confirmation and immediately before send.
            velocity = self.read_velocity(motor_id)
            start = int(self._io('read_position', motor_id))
            row['start_steps'] = start
            if abs(velocity) >= self.cfg['VELOCITY_THRESHOLD'] or abs(start - self.calculation_start) > START_TOLERANCE_STEPS:
                row['exclusion_reasons'].append('start_moved_during_confirmation')
                raise MeasurementAbort('確認中に開始位置が変化しました。指令を送らず終了します')
            if abs(start - row['reference_start_steps']) > START_TOLERANCE_STEPS:
                row['exclusion_reasons'].append('different_start_state')
                if row['mode'] == 'calibration':
                    raise MeasurementAbort('校正の開始位置が基準と一致しません。指令を送らず終了します')
            row.update(send_attempt_target_steps=int(goal), send_status='attempting')
            self.journal.save()
            self.journal.event('opening_send_attempt', measurement_id=row['measurement_id'], target_steps=int(goal), start_steps=start)
        except Exception as exc:
            raise MeasurementAbort(f'送信前の確認・記録に失敗: {exc}') from exc
        try:
            result = self._io('write_position', motor_id, goal)
        except BaseException:
            row['send_status'] = 'unconfirmed'
            raise
        row.update(sent_target_steps=int(goal), send_status='sdk_returned')
        self.operation = 'waiting'
        try:
            self.journal.save()
            self.journal.event('opening_send_returned', measurement_id=row['measurement_id'], target_steps=int(goal))
        except Exception as exc:
            raise MeasurementAbort(f'送信後の記録に失敗: {exc}') from exc
        return result


def wait_reached(hand, goal, journal, *, row=None, clock=time, timeout=ARRIVAL_TIMEOUT_S):
    deadline = clock.monotonic() + timeout
    stable = 0
    cfg, mid = hand.cfg, hand.cfg['GRIPPER_ID']
    while clock.monotonic() < deadline:
        position, velocity = hand.read_position(mid), hand.read_velocity(mid)
        journal.event('arrival_sample', target_steps=goal, position_steps=position, velocity_raw=velocity)
        if row is not None:
            row.update(arrival_steps=position, arrival_velocity_raw=velocity)
        if abs(position - goal) <= cfg['POSITION_THRESHOLD'] and abs(velocity) < cfg['VELOCITY_THRESHOLD']:
            stable += 1
            if stable >= STABLE_SAMPLES:
                if row is not None:
                    row['arrival_status'] = 'reached_and_stopped'
                return position
        else:
            stable = 0
        clock.sleep(POLL_INTERVAL_S)
    if row is not None:
        row['arrival_status'] = 'timeout'
        row['exclusion_reasons'].append('arrival_failed')
    raise MeasurementAbort('位置到達と速度停止を確認できません。次の動作には進みません')


def exclusion_reasons(row):
    reasons = list(row.get('exclusion_reasons', []))
    if row.get('status') != 'measured':
        reasons.append('measurement_incomplete')
    if row.get('arrival_status') != 'reached_and_stopped':
        reasons.append('arrival_not_confirmed')
    if row.get('measured_mm') is None:
        reasons.append('missing_measurement')
    if not row.get('conditions_confirmed'):
        reasons.append('conditions_not_confirmed')
    return list(dict.fromkeys(reasons))


def fit_rows(rows, cfg):
    import numpy as np
    eligible = [r for r in rows if not exclusion_reasons(r)]
    result = {'relation': FORMULAS['fit'], 'current_A': cfg['GRIPPER_CALIB_A'],
              'current_B': cfg['GRIPPER_CALIB_B'], 'included_ids': [r['measurement_id'] for r in eligible],
              'excluded': [{'measurement_id': r['measurement_id'], 'reasons': exclusion_reasons(r)}
                           for r in rows if exclusion_reasons(r)], 'A': None, 'B': None,
              'status': 'insufficient_distinct_points', 'settings_updated': False}
    if len(eligible) < 2:
        return result
    x = np.array([r['w_hat_mm'] for r in eligible], dtype=float)
    y = np.array([r['measured_mm'] for r in eligible], dtype=float)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.ptp(x) < 0.1:
        return result
    a, b = np.polyfit(x, y, 1)
    residuals = y - (a * x + b)
    result.update(A=finite(a), B=finite(b), status='fit' if a > 0 else 'nonpositive_slope_unusable',
                  delta_A=float(a - cfg['GRIPPER_CALIB_A']), delta_B=float(b - cfg['GRIPPER_CALIB_B']),
                  residuals_mm=residuals.tolist(), rmse_mm=float(np.sqrt(np.mean(residuals**2))),
                  point_count=len(eligible), note='候補係数。独立した幅検証が必要。YAMLには反映しない。')
    return result


def save_plots(journal, fit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    rows = [r for r in journal.rows if r.get('measured_mm') is not None and r.get('w_hat_mm') is not None]
    included = [r for r in rows if r['measurement_id'] in fit['included_ids']]
    for kind in ('fit', 'residuals', 'requested_vs_measured', 'absolute_error'):
        fig, ax = plt.subplots()
        if kind == 'fit':
            ax.scatter([r['w_hat_mm'] for r in rows], [r['measured_mm'] for r in rows], marker='x', label='all measured')
            ax.scatter([r['w_hat_mm'] for r in included], [r['measured_mm'] for r in included], label='included')
            if fit['A'] is not None:
                x = np.linspace(min(r['w_hat_mm'] for r in included), max(r['w_hat_mm'] for r in included), 100)
                ax.plot(x, fit['A'] * x + fit['B'], label=f"new: A={fit['A']:.6g}, B={fit['B']:.6g}")
                ax.plot(x, fit['current_A'] * x + fit['current_B'], '--', label='current coefficients')
            ax.set(xlabel='Model width from actual displacement [mm]', ylabel='Measured opening [mm]')
        elif kind == 'residuals':
            if fit['A'] is not None:
                ax.scatter([r['w_hat_mm'] for r in included], fit['residuals_mm'])
            ax.axhline(0, color='gray')
            ax.set(xlabel='Model width [mm]', ylabel='Measured - fitted opening [mm]')
        else:
            x = [r['input_mm'] for r in rows]
            y = [r['measured_mm'] if kind == 'requested_vs_measured' else r['absolute_error_mm'] for r in rows]
            ax.scatter(x, y)
            if kind == 'requested_vs_measured' and x:
                ax.plot([min(x), max(x)], [min(x), max(x)], '--', label='input = measured')
            ax.set(xlabel='Requested real width [mm]' if journal.metadata['mode'] == 'normal'
                   else 'Uncalibrated model input [mm]',
                   ylabel='Measured opening [mm]' if kind == 'requested_vs_measured' else '|Measured - input| [mm]')
        ax.set_title(kind + (' (no valid fit)' if kind in ('fit', 'residuals') and fit['A'] is None else ''))
        ax.grid(True)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend()
        fig.tight_layout()
        fig.savefig(journal.directory / f'{kind}.png', dpi=160)
        plt.close(fig)


class MeasurementSession:
    def __init__(self, module, hand, journal, ask=input, clock=time):
        self.module, self.hand, self.journal = module, hand, journal
        self.ask, self.clock = ask, clock
        self.reference_start = None

    def close(self, row=None, *, initial=False):
        """Only an explicit Enter can start grasp; never called from cleanup."""
        hand, cfg, journal = self.hand, self.hand.cfg, self.journal
        try:
            confirm_enter(self.ask, ('校正の開始位置を揃えます。' if initial else '')
                          + '閉鎖経路の安全を確認し、Enterでハンド閉鎖: ')
            if row is not None:
                row['close_status'] = 'confirmed'
                journal.save()
            hand.operation = 'closing'
            journal.event('operator_confirmed_close', initial=initial)
            result = self.module.grasp(hand)
            journal.event('explicit_close_returned', result=result)
            hand.operation = 'waiting'
            position = wait_reached(hand, cfg['GRIPPER_CLOSE'], journal, clock=self.clock)
            if row is not None:
                row.update(close_status='reached_and_stopped', close_position_steps=position)
            print(f'閉鎖完了: {position} step（位置到達・速度停止確認済み）')
        except BaseException as exc:
            if row is not None:
                row.update(close_status='aborted', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            hand.operation = 'idle'
            journal.save()

    def measure(self, value):
        cfg, hand, journal = self.hand.cfg, self.hand, self.journal
        mode = journal.metadata['mode']
        value = finite(value)
        if value < 0:
            raise ValueError('入力幅は0 mm以上にしてください')
        wc = (value - cfg['GRIPPER_CALIB_B']) / cfg['GRIPPER_CALIB_A'] if mode == 'normal' else value
        row = dict.fromkeys(CSV_FIELDS)
        row.update(measurement_id=len(journal.rows) + 1, timestamp=timestamp(), mode=mode,
                   pose_label=journal.metadata['pose_label'], input_mm=value,
                   current_A=cfg['GRIPPER_CALIB_A'], current_B=cfg['GRIPPER_CALIB_B'],
                   corrected_width_mm=wc, gravity=False, status='preparing',
                   arrival_status='not_started', exclusion_reasons=[])
        journal.rows.append(row)
        hand.row = row
        try:
            journal.save()
            hand.operation = 'idle'
            position = hand.read_position(cfg['GRIPPER_ID'])
            velocity = hand.read_velocity(cfg['GRIPPER_ID'])
            if abs(velocity) >= cfg['VELOCITY_THRESHOLD']:
                raise MeasurementAbort('開始時にモータが停止していません')
            print(f'現在位置: {position} step。開口指令は現在位置からの増分です。')
            row['start_action'] = 'current_position'
            # The first calibration point must also start closed. Later points
            # must match that actual start; do not silently mix start states.
            if mode == 'calibration' and self.reference_start is None:
                if abs(position - cfg['GRIPPER_CLOSE']) > START_TOLERANCE_STEPS:
                    row['start_action'] = 'initial_confirmed_close'
                    self.close(row, initial=True)
            start = hand.read_position(cfg['GRIPPER_ID'])
            if mode == 'calibration' and abs(start - cfg['GRIPPER_CLOSE']) > START_TOLERANCE_STEPS:
                row['exclusion_reasons'].append('start_not_closed')
                raise MeasurementAbort('校正開始位置が閉位置から許容差を超えています。開口せず終了します')
            if self.reference_start is None:
                self.reference_start = start
            row['reference_start_steps'] = self.reference_start
            if abs(start - self.reference_start) > START_TOLERANCE_STEPS:
                row['exclusion_reasons'].append('different_start_state')
                raise MeasurementAbort('開始位置が基準と一致しません。開口せず終了します')
            plan_motion(wc, start, cfg)  # domain validation before enabling torque
            hand.operation = 'opening'
            hand.calculation_start = None
            if mode == 'normal':
                # Intentionally the exact production API; no rewritten normal motion.
                self.module.open_until_width(hand, value, gravity=False)
            else:
                hand.enable_torque(cfg['GRIPPER_ID'])
                start = hand.read_position(cfg['GRIPPER_ID'])
                plan = plan_motion(value, start, cfg)  # no current A/B here
                hand.write_position(cfg['GRIPPER_ID'], plan['target_steps'])
            if row.get('send_status') != 'sdk_returned':
                raise MeasurementAbort('送信値を確認できませんでした')
            hand.operation = 'waiting'
            arrival = wait_reached(hand, row['sent_target_steps'], journal, row=row, clock=self.clock)
            row['w_hat_mm'] = inverse_width(arrival, row['start_steps'], cfg)
            if arrival <= row['start_steps']:
                row['exclusion_reasons'].append('actual_direction_not_opening')
            journal.save()
            print(f"送信位置: {row['sent_target_steps']} step / 到達位置: {arrival} step / 位置到達・速度停止: 確認済み")
            if mode == 'normal':
                row['status'] = 'measurement_skipped'
                return row  # No invented measurement or zero error in the log.
            print('トルクは保持中です。可動部に手を入れず、安全に測定してください。')
            while True:
                answer = self.ask('実測値(mm): ').strip()
                try:
                    measured = finite(answer)
                    if measured < 0:
                        raise ValueError('実測幅は0 mm以上にしてください')
                    break
                except ValueError as exc:
                    print(exc)
            row.update(measured_mm=measured, signed_error_mm=measured - value,
                       absolute_error_mm=abs(measured - value), status='measured')
            # A slow drift during manual measurement must not enter the regression.
            measured_velocity = hand.read_velocity(cfg['GRIPPER_ID'])
            measured_position = hand.read_position(cfg['GRIPPER_ID'])
            row.update(post_measurement_steps=measured_position,
                       post_measurement_velocity_raw=measured_velocity)
            if (abs(measured_velocity) >= cfg['VELOCITY_THRESHOLD']
                    or abs(measured_position - arrival) > START_TOLERANCE_STEPS):
                row['exclusion_reasons'].append('moved_during_measurement')
                raise MeasurementAbort('実測値入力中にモータ位置が変化しました。次の動作には進みません')
            print(f"開口幅誤差: {row['signed_error_mm']:+.6f} mm / 絶対誤差: {row['absolute_error_mm']:.6f} mm")
            if mode == 'calibration':
                print('この誤差は未校正モデル入力との差です。回帰残差とは別です。')
            return row
        except BaseException as exc:
            row.update(status='aborted', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            row['exclusion_reasons'] = exclusion_reasons(row)
            journal.save()
            hand.operation = 'idle'


def run_interactive(module, cfg, journal, ask=input, *, factory=None, clock=time):
    hand = None
    exit_status = 'finished'
    try:
        raw = (factory or module.Dynamixel)(port=cfg['PORT'], baudrate=cfg['BAUDRATE'])
        hand = GripperOnly(raw, cfg, journal, ask)
        hand.disable_torque(cfg['GRIPPER_ID'])
        clock.sleep(0.05)
        hand.set_mode_ex_position(cfg['GRIPPER_ID'])
        session = MeasurementSession(module, hand, journal, ask, clock)
        if journal.metadata['mode'] == 'normal':
            row = session.measure(TEST_WIDTH_MM)
            session.close(row)
        else:
            print('校正モードの幅はA/B補正なしのモデル入力です。姿勢・測定箇所・無負荷条件を一定に保ってください。')
            while True:
                text = ask('開きたい幅(mm) or q: ').strip()
                if text.lower() == 'q':
                    break
                try:
                    value = finite(text)
                    if value < 0:
                        raise ValueError('入力幅は0 mm以上にしてください')
                except ValueError as exc:
                    print(exc)
                    continue
                row = session.measure(value)
                session.close(row)
    except (MeasurementAbort, KeyboardInterrupt, EOFError, Exception) as exc:
        exit_status = f'aborted: {type(exc).__name__}: {exc}'
        print(exit_status)
    finally:
        # Do this before potentially expensive fitting/plotting, even after Ctrl+C.
        if hand is not None:
            hand.operation = 'cleanup'
            try:
                module._cleanup_dynamixel(hand)
            except BaseException as exc:
                hand.cleanup_errors.append(f'cleanup interrupted: {exc}')
                try:
                    hand.close_port()
                except BaseException as close_exc:
                    hand.cleanup_errors.append(str(close_exc))
            if hand.cleanup_errors:
                exit_status += '; cleanup errors: ' + '; '.join(hand.cleanup_errors)
                print('終了処理を完全には確認できません:', hand.cleanup_errors)
        journal.json('exit_status.json', {'status': exit_status, 'timestamp': timestamp(),
                                          'cleanup_errors': hand.cleanup_errors if hand else []})
    try:
        fit = fit_rows(journal.rows, cfg)
        journal.json('regression.json', fit)
        save_plots(journal, fit)
    except Exception as exc:
        journal.json('analysis_error.json', {'error': str(exc), 'hardware_cleanup_already_attempted': True})
        print('測定ログは保存済みですが、回帰・描画に失敗しました:', exc)
        return 2
    print(f"現在 A={cfg['GRIPPER_CALIB_A']}, B={cfg['GRIPPER_CALIB_B']}")
    print(f"推定 A={fit['A']}, B={fit['B']} / {fit['status']}（YAML変更なし）")
    print('保存先:', journal.directory)
    return 0 if exit_status == 'finished' else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=Path(__file__).resolve().parent / 'calibration_results')
    parser.add_argument('--pose-label', default=None, help='任意の姿勢・測定条件の識別名（省略時は自動生成）')
    args = parser.parse_args(argv)
    print('1: 通常テスト\n2: キャリブレーション')
    mode = input('mode: ').strip()
    if mode not in ('1', '2'):
        print('終了しました。ハンドには接続していません。')
        return 0
    source = Path(__file__).with_name('HandBook_Retrieval.py')
    verify_source(source)
    # Import the production module only after choosing a mode; no __main__ code.
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    from Dynamixel_win_pro_hand_book import HandBook_Retrieval as module
    if module.ENABLE_DXL_VOLTAGE_DIAGNOSTICS or module.DXL_RETRIES != 1:
        raise ValueError('追加ID診断や自動通信再試行が有効です。この単体テストでは開始しません')
    cfg = settings_from(module)
    config_path = Path(module.CFG_PATH).resolve()
    files = [source, config_path, Path(__file__), source.with_name('dynamixel_cross_platform.py')]
    provenance = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    pose = (args.pose_label or '').strip() or f'auto_{datetime.now(ZoneInfo("Asia/Tokyo")):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}'
    print('空のハンドを支持し、アーム・スペーサを動かさず、他プロセスがポートを使用していないことを確認してください。')
    print('終了・中断時は既存の終了処理でハンドのトルクをOFFにします。自動把持・閉鎖は行いません。')
    # Check plotting dependencies before any hardware is opened.
    import numpy
    import matplotlib
    journal = Journal(args.output_root, 'normal' if mode == '1' else 'calibration', cfg, pose, provenance)
    atomic_write(journal.directory / 'Dynamixel_config.used.yaml', config_path.read_text())
    return run_interactive(module, cfg, journal)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print('中断しました。自動把持・閉鎖は行いません。')
