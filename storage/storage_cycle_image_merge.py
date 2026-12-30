from __future__ import annotations
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any
import json
import math
import time
import numpy as np
import sys
import traceback
import threading
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from Dynamixel_win_pro_hand_book.spacer_virtual_tcp import (
    calculate_spacer_tip_position_robot,
)

from storage.storage_logging import (
    log_storage_space_classification,
    log_triangular_spacer_geometry,
    log_triangular_forward_plan,
    log_storage_spacer_plan,
    log_storage_capture_candidate,
    log_two_view_selection,
    _print_storage_timing_summary,
)

from storage.motion import (
    wait_xarm_motion_done,
    restore_tilted_pre_insert_rpy,
    reverse_sp_rot_one_second_after_insert,
    execute_storage_first_insert,
    execute_storage_final_push_with_z_lowering,
    reset_then_retract_during_final_push,
    validate_spacer_virtual_tcp_runtime_configuration,
    _require_spacer_virtual_tcp_geometry,
    _read_spacer_virtual_tcp_state,
    _spacer_virtual_tcp_status_record,
    _record_left_tilted_virtual_tcp_rotation,
    _save_storage_0911_motion_log,
    move_storage_0911_absolute_approach,
    move_storage_0911_relative_x,
    move_storage_0911_tilted_lower,
    move_storage_post_release,
)

from storage.planner import (
    validate_storage_0911_depth_constants,
    build_storage_0911_depth_plan,
)

from xarm7.control.xarm_monitor import assert_xarm_normal
from xarm7.control.robot_base_coordinate import cam_mm_to_robot_mm
from xarm7.control.xarm7 import (
    XArm7,
    INSERT_BOOK_FULL_DX,
    INSERT_BOOK_TIP_DX,
    TCP_ACC_2,
    TCP_VEL_2,
)
from storage.motion import (
    reset_spacer_rotation_before_linear_retraction,
    execute_right_tilted_support_plan,
)
from storage.planner import (
    finite_float,
    should_use_right_tilted_sp_lin_partial_expansion,
    should_use_right_tilted_support_sync,
    calculate_storage_final_tip_forward_mm,
    plan_triangular_forward_split,
    plan_storage_spacer,
    build_tilted_book_high_reach_target_robot,
    build_right_and_forward_move_delta,
    classify_boundary_tilts,
    resolve_ambiguous_storage_space,
    classify_storage_space,
    evaluate_storage_capture_candidate,
    select_best_storage_capture,
)

from storage.models import (
    TriangularSpacerGeometry,
    TriangularForwardPlan,
    AmbiguousStorageResolution,
    StorageSpacerPlan,
    StorageSpaceClassification,
    StorageCaptureCandidate,
)

from storage.analysis import (
    estimate_contact_height_opening_mm,
    calculate_bottleneck_percentile_mm,
    estimate_selected_space_row_widths_mm,
    evaluate_physical_bottom_narrowing_rule,
    evaluate_selected_space_vertical_width_check,
    estimate_rectangular_bottleneck_mm,
    build_real_world_right_side_target_camera,
    build_real_world_left_boundary_target_camera,
    build_physical_shelf_frame,
    build_left_tilted_book_right_edge_target_camera,
    save_left_tilted_book_target_geometry_overlay,
)

from storage.config import (
    STORAGE_SETTLE_AFTER_GRASP_SEC,
    TILTED_MOTION_BOOK_HEIGHT_MM,
    LEFT_TILTED_Y_TRAVEL_SCALE,
    RIGHT_TILTED_Y_TRAVEL_SCALE,
    SP_ROT_ASIN_DISPLACEMENT_MM,
    SP_ROT_TILT_REDUCTION_FACTOR,
    TILTED_PRE_INSERT_ROLL_FACTOR,
    RIGHT_TILTED_SIMULTANEOUS_VELOCITY_MM_S,
    RIGHT_TILTED_SIMULTANEOUS_ACCELERATION_MM_S2,
    SP_LIN_TASK_COMPLETION_TIMEOUT_SEC,
    SP_LIN_TASK_POLL_INTERVAL_SEC,
    TILTED_REACH_RPY_TOLERANCE_DEG,
    # 書籍・スペーサ基本設定
    TEST_BOOK_WIDTH_MM,
    STORAGE_CLEARANCE_MM,
    SPACER_EFFECTIVE_LENGTH_MM,
    STORAGE_SPACER_FINAL_TIP_ADDITIONAL_MM,
    SPACER_CONTACT_HEIGHT_MM,
    RIGHT_TILTED_SPACER_CONTACT_HEIGHT_MM,
    # 収納スペース認識・分類
    RECTANGULAR_BOTTLENECK_PERCENTILE,
    CONTACT_OPENING_MIN_VALID_ROWS,
    TWO_VIEW_BOTTLENECK_TIE_TOLERANCE_MM,
    VERTICAL_ANGLE_TOLERANCE_DEG,
    BOUNDARY_TILT_DIFFERENCE_THRESHOLD_DEG,
    AMBIGUOUS_TILT_EQUAL_EPSILON_DEG,
    MIN_SUPPORTED_SPACE_WIDTH_PX,
    # アーム位置・姿勢補正
    LEFT_BOOK_REACH_Z_OFFSET_MM,
    UPRIGHT_XARM_D_ROLL_RAD,
    LEFT_TILTED_REACH_BACKOFF_MM,
    STORAGE_CAPTURE_Z_OFFSET_MM,
    BOOK_PUSH_HEIGHT_MM,
    LEFT_BOOK_LATERAL_SHIFT_MM,
    # 撮影・認識
    STORAGE_CAPTURE_ROOT,
    AUTO_RUN,
    STORAGE_TARGET_3D_MODE,
    storage_geometry_run_kwargs,
    SECOND_CAPTURE_DY_MM,
    CAPTURE_SHIFT_VELOCITY_MM_S,
    CAPTURE_SHIFT_ACCELERATION_MM_S2,
    THIRD_CAPTURE_VELOCITY_MM_S,
    THIRD_CAPTURE_ACCELERATION_MM_S2,
    RECOGNITION_TO_REACH_WAIT_SEC,
    STORAGE_TERMINAL_LOG_FILENAME,
    # ハンド・スペーサ制御
    SPACER_ROTATION_START_DELAY_SEC,
    SPACER_ROTATION_RESET_ADVANCE_SEC,
    SPACER_ROTATION_RESET_BASE_WAIT_SEC,
    SPACER_RESET_OVERSHOOT_DEG,
    SPACER_ROTATION_RESET_WAIT_SEC,
    GRIPPER_OPEN_TO_GRASP_WAIT_SEC,
    ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC,
    STORAGE_PRE_INSERT_YAW_DEG,
    LEFT_BOOK_TILTED_REACH_PITCH_DEG,
    RIGHT_TILTED_INSERT_Y_MM,
    STORAGE_INSERT_XYZ_TOLERANCE_MM,
    STORAGE_INSERT_YAW_TOLERANCE_DEG,
    LEFT_TILTED_PRE_INSERT_YAW_VELOCITY_MM_S,
    LEFT_TILTED_PRE_INSERT_YAW_ACCELERATION_MM_S2,
    MAX_REACH_ROLL_DEG,
    RIGHT_TILTED_RETURN_Y_MM,
    # リーチング・入庫深さ
    TCP_TO_BOOK_REAR_MM,
    APPROACH_BACKOFF_MM,
    INSERT_WITH_SPACER_MM,
    FINAL_BOOK_PUSH_MM,
    STORAGE_POST_RELEASE_RETREAT_X_MM,
    STORAGE_POST_RELEASE_LOWER_Z_MM,
    STORAGE_RELEASE_LOWER_Z_MM,
    # 入庫時の速度・加速度
    TILTED_SPACER_INSERT_VELOCITY_MM_S,
    TILTED_SPACER_INSERT_ACCELERATION_MM_S2,
    FINAL_BOOK_PUSH_VELOCITY_MM_S,
    FINAL_BOOK_PUSH_ACCELERATION_MM_S2,
    FINAL_PUSH_TO_RELEASE_WAIT_SEC,
    # 動作完了監視
    XARM_MOTION_DONE_TIMEOUT_SEC,
    XARM_MOTION_IDLE_CONFIRM_SEC,
    XARM_MOTION_POLL_INTERVAL_SEC,
    # 実行・安全設定
    ENABLE_XARM_LATERAL_CORRECTION,
    ENABLE_SPACER_VIRTUAL_TCP,
    SPACER_VIRTUAL_TCP_GEOMETRY,
    XARM_HOST,
    SHUTDOWN_SETTLE_WAIT_SEC,
)

# 嶋崎改良 開始：実世界左側書籍が傾斜する場合のY復帰配分
# 0.0: 従来どおり最後に全復帰、0.5: 1回目と最後で半分ずつ。
LEFT_TILTED_FIRST_Y_RESTORE_RATIO = 0.5


# 嶋崎改良 終了


class FrozenTcpArm:
    """Use the saved capture-time TCP for camera-to-robot conversion."""

    def __init__(self, arm: Any, tcp_pose: Any) -> None:
        self._arm = arm
        self._tcp_pose = np.asarray(
            tcp_pose,
            dtype=np.float64,
        ).reshape(6).copy()

    def get_tcp_pose(self, is_radian: bool = True) -> list[float]:
        pose = self._tcp_pose.copy()
        if not is_radian:
            pose[3:6] = np.degrees(pose[3:6])
        return pose.tolist()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._arm, name)


def _is_no_space_error(exc: RuntimeError) -> bool:
    return "収納スペース候補が見つかりませんでした" in str(exc)


def _is_retryable_storage_recognition_error(exc: RuntimeError) -> bool:
    """Keep only known image/geometry failures nonfatal between two views."""
    message = str(exc)
    return (
            _is_no_space_error(exc)
            or "geometry calculation failed" in message
            or "held-book detection undetermined" in message
    )


def _latest_capture_shot_dir(capture_root: Path) -> str | None:
    """Recover the per-shot directory even when recognition raises later."""
    if not capture_root.is_dir():
        return None
    shot_dirs = [path for path in capture_root.iterdir() if path.is_dir()]
    if not shot_dirs:
        return None
    return str(max(shot_dirs, key=lambda path: path.name))


class Tee:
    """ターミナルへの表示とファイル保存を同時に行う。"""

    def __init__(self, terminal, logfile):
        self.terminal = terminal
        self.logfile = logfile

    def write(self, message):
        self.terminal.write(message)
        self.logfile.write(message)
        self.logfile.flush()

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()

    def isatty(self):
        return self.terminal.isatty()


# 左側書籍のみ。手動ログ由来の暫定値。安全機能ではない。
J7_CUTOFF_A = 1.6  # 押し込み打ち切り [A]
J7_CONTINUOUS_SPEED_MM_S = 20.0  # 横移動のみ [mm/s]
J7_CONTINUOUS_ACCELERATION_MM_S2 = 150.0  # 横移動のみ [mm/s²]
J7_REPORT_TIMEOUT_S = 0.55


import queue
import socket
import struct

def _torque_exact(sock, n):
    b = bytearray()
    while len(b) < n:
        part = sock.recv(n-len(b))
        if not part:
            raise ConnectionError("disconnected")
        b.extend(part)
    return bytes(b)

def _torque_packet(s):
    header = _torque_exact(s,4)
    size, = struct.unpack('>I',header)
    if not 383 <= size <= 8192:
        raise ValueError(f'Unsupported rich _torque_packet size {size}')
    return header+_torque_exact(s,size-4)

def _torque_decode(p):
    if p[146]!=7:
        raise ValueError(f'Expected xArm7, axis count={p[146]}')
    torque_mode = len(p)>=495 and not (p[494]&4)
    q = struct.unpack_from('<7f',p,7)
    xyz = struct.unpack_from('<3f',p,35)
    current = struct.unpack_from('<7f',p,355)
    tau = struct.unpack_from('<7f',p,59) if torque_mode else None
    load = struct.unpack_from('<4f',p,115)
    if not all(math.isfinite(x) for x in (*q,*xyz,*current,*load)) or (tau is not None and not all(map(math.isfinite,tau))):
        raise ValueError('Nonfinite report')
    return tau,current,tuple(map(math.degrees,q)),xyz,load,p[4]&15,p[4]>>4,p[89],p[90]

class _TorqueReader:
    """Read-only UFACTORY private TCP protocol. Only two fixed queries."""
    def __init__(self, host):
        self.host=host
        self.sock=None
        self.seq=0
    def close(self):
        if self.sock:
            self.sock.close()
            self.sock=None
    def read(self, event):
        if not self.sock:
            self.sock=socket.create_connection((self.host,502),timeout=.5)
        self.seq=self.seq%65535+1
        query=bytes([234,101]) if event else bytes([55])
        self.sock.sendall(struct.pack('>HHH',self.seq,2,len(query))+query)
        seq,proto,n=struct.unpack('>HHH',_torque_exact(self.sock,6))
        if (seq,proto,n)!=(self.seq,2,11 if event else 30):
            raise ValueError(f'Invalid reply {(seq,proto,n)}')
        body=_torque_exact(self.sock,n)
        if body[0]!=query[0] or body[1]&8:
            raise ValueError('Read rejected')
        if event:
            axis,t,a=struct.unpack('<Bff',body[2:])
            if not 1<=axis<=7 or not all(map(math.isfinite,(t,a))):
                raise ValueError('Invalid C31 info')
            return axis,t,a
        t=struct.unpack_from('<7f',body,2)
        if not all(map(math.isfinite,t)):
            raise ValueError('Invalid torque')
        return t

class _ShelfTorqueLog:
    """One read-only stream per shelf trial. Motion code never waits for file/network I/O."""
    def __init__(self, host, folder):
        self.host = host
        self.path = Path(folder) / "joint_torque_J1_J7.txt"
        self.events = queue.SimpleQueue()
        self.origin = None
        self.phase = "PREPARE"
        self.deadline = float("inf")
        self.thread = threading.Thread(target=self._run, name="shelf-torque", daemon=True)
        self.thread.start()

    def mark(self, phase):
        if self.deadline != float("inf"):
            return
        now = time.monotonic()
        if self.origin is None:
            self.origin = now
        self.phase = phase
        self.events.put((now, phase))

    def finish(self, phase):
        if self.deadline == float("inf"):
            self.mark(phase)
            self.deadline = time.monotonic() + (1.5 if "ERROR" in phase else 0.)

    def _run(self):
        try:
            with self.path.open("x", encoding="utf-8", buffering=1) as stream:
                print("[J1-J7 LOG]", self.path, flush=True)
                self._record(stream)
        except Exception as exc:
            print(f"[J1-J7 LOG] unavailable: {exc!r}", flush=True)

    def _record(self, f):
        from datetime import datetime
        jobs = queue.Queue()
        cache = {}
        fresh_tau = threading.Event()
        lock = threading.Lock()
        def line(*fields):
            with lock:
                f.write("\t".join(map(str,fields))+"\n")

        line("# xArm7 | continuous theoretical torque [Nm]; actual torque only for C31 fault axis")
        line("# timestamps: host receive time; age_ms = report time minus torque reply time (negative: reply later); NA = missing")
        line("elapsed_s","local_time","phase",*[f"J{k}_theory_Nm" for k in range(1,8)],
             *[f"J{k}_A" for k in range(1,8)],*[f"J{k}_deg" for k in range(1,8)],
             "X_mm","Y_mm","Z_mm","state","mode","error","warn","load_kg","cx_mm","cy_mm","cz_mm",
             "source","age_ms","dt_ms","monotonic_s","session")

        def queries():
            reader = _TorqueReader(self.host)
            try:
                while True:
                    job = jobs.get()
                    if job is None:
                        return
                    event = job[0]=="C31"
                    try:
                        value = reader.read(event)
                        if event:
                            axis,t,a = value
                            line("# C31",*job[1:],f"J{axis}",f"theoretical_Nm={t:.4f}",
                                 f"actual_Nm={a:.4f}",f"delta_Nm={a-t:+.4f}")
                        else:
                            received = time.monotonic()
                            cache["sample"] = (received,value)
                            fresh_tau.set()
                            line("# GET55_Nm",f"{received-self.origin:.6f}",*["%.5f"%v for v in value])
                    except (ValueError,OSError) as exc:
                        reader.close()
                        line("# READ_ERROR",*job,repr(exc))
                        if not event:
                            cache["retry"] = time.monotonic()+2
                    finally:
                        if not event:
                            cache["busy"] = False
            finally:
                reader.close()

        def drain():
            while not self.events.empty():
                at,label = self.events.get()
                line("# EVENT",f"{at-self.origin:.6f}",label,f"monotonic={at:.6f}")

        th = threading.Thread(target=queries, name="shelf-torque-read", daemon=True)
        th.start()
        count = valid = session = 0
        next_poll = 0.
        last = None
        peak = None
        fault_seen = None
        was31 = False
        try:
            while time.monotonic() < self.deadline:
                drain()
                try:
                    with socket.create_connection((self.host,30002),timeout=.6) as sock:
                        session += 1
                        cache.pop("sample", None)
                        while time.monotonic() < self.deadline:
                            p = _torque_packet(sock)
                            now = time.monotonic()
                            phase = self.phase
                            stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
                            drain()
                            if now >= self.deadline:
                                break
                            if phase == "PREPARE":
                                continue
                            tau,current,q,xyz,load,state,mode,err,warn = _torque_decode(p)
                            elapsed = f"{now-self.origin:.6f}"
                            if err==31 and not was31:
                                fault_seen = elapsed
                                line("# C31_DETECTED",elapsed,stamp,phase)
                                jobs.put(("C31",elapsed,stamp,phase))
                            was31 = err==31
                            source = "rich"
                            age = ""
                            if tau is None:
                                source = "get55"
                                if now >= max(next_poll,cache.get("retry",0)) and not cache.get("busy"):
                                    cache["busy"] = True
                                    fresh_tau.clear()
                                    jobs.put(("get55",elapsed))
                                    next_poll = now+.05
                                    # Wait on this logger only, never in motion callbacks.
                                    if last is None or now-last >= .1:
                                        fresh_tau.wait(.04)
                                when,values = cache.get("sample",(-1.,None))
                                if -.05 <= now-when <= .15 and values is not None:
                                    tau = values
                                    age = f"{1000*(now-when):.2f}"
                            if peak is None or abs(current[1])>abs(peak[0]):
                                peak = (current[1],elapsed,phase,xyz[2])
                            dt = "" if last is None else f"{1000*(now-last):.3f}"
                            last = now
                            if tau is not None:
                                valid += 1
                            fmt = lambda xs: [f"{v:.5f}" for v in xs]
                            line(elapsed,stamp,phase,*(fmt(tau) if tau is not None else ["NA"]*7),
                                 *fmt(current),*fmt(q),*fmt(xyz),state,mode,err,warn,*fmt(load),
                                 source,age,dt,f"{now:.6f}",session)
                            count += 1
                except OSError as exc:
                    if isinstance(exc, (PermissionError,FileNotFoundError)) or getattr(exc,"errno",None) in (28,122,5):
                        raise
                    line("# REPORT_GAP",time.monotonic(),repr(exc))
                    time.sleep(.2)
        finally:
            drain()
            jobs.put(None)
            th.join()
            drain()
            if peak is not None:
                line("# J2_PEAK",f"{peak[0]:+.4f} A",f"time_s={peak[1]}",peak[2],f"Z_mm={peak[3]:.3f}")
            if fault_seen is not None:
                line("# C31_FIRST_RECEIVED",f"time_s={fault_seen}")
            line("# END",f"reports={count}",f"rows_with_torque={valid}")
            print(f"[J1-J7 LOG] {valid}/{count} rows with torque: {self.path}",flush=True)


def _j7_packet(sock):
    # Same xArm7 rich report layout as xarm_current_logger.py. Receive only.
    import struct
    def exact(n):
        data = bytearray()
        while len(data) < n:
            block = sock.recv(n-len(data))
            if not block:
                raise ConnectionError("J7 report disconnected")
            data.extend(block)
        return data
    header = exact(4)
    size = struct.unpack(">I", header)[0]
    if not 417 <= size <= 8192:
        raise RuntimeError(f"Unsupported rich report size {size}")
    p = header + exact(size-4)
    if p[146] != 7 or p[314] != 0 or (p[4] & 15) not in (0, 1, 2, 5) or p[89] or p[90]:
        raise RuntimeError(f"J7 invalid robot status axis={p[146]} sim={p[314]} "
                           f"state={p[4]&15} err={p[89]} warn={p[90]}")
    currents = struct.unpack_from("<7f", p, 355)
    if not all(map(math.isfinite, currents)) or not any(currents):
        raise RuntimeError("No usable joint current report")
    y = struct.unpack_from("<f",p,39)[0]
    if not math.isfinite(y):
        raise RuntimeError("Invalid reported Y")
    return currents[-1], (p[4] & 15, y, p[4] >> 4)


if not all(0 < v < math.inf for v in (J7_CUTOFF_A, J7_CONTINUOUS_SPEED_MM_S, J7_CONTINUOUS_ACCELERATION_MM_S2)):
    raise RuntimeError("Invalid J7 settings")


class _J7Watch:
    """Latch even transient samples during MoveL and SP_ROT."""
    def __init__(self, host, limit):
        self.host, self.limit = host, limit
        self.cv = threading.Condition()
        self.stopping = threading.Event()
        self.error = self.hit = self.value = None
        self.last = 0.0
        self.seq = 0
        self.peak = 0.0
        self.mode = 0
        self.transition = None
        self.feedback = None

    def __enter__(self):
        import socket
        self.sock = socket.create_connection((self.host, 30002), timeout=2.)
        self.sock.settimeout(J7_REPORT_TIMEOUT_S)
        self.thread = threading.Thread(target=self._run, name="J7-rich", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        import socket
        self.stopping.set()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        self.thread.join(timeout=1.)

    def _run(self):
        try:
            while not self.stopping.is_set():
                v, feedback = _j7_packet(self.sock)
                with self.cv:
                    state, _, mode = feedback
                    if self.transition is None:
                        if mode != self.mode or state == 5:
                            raise RuntimeError(f"Unexpected mode={mode}, state={state}")
                    elif mode not in (self.mode, self.transition) or state == 1:
                        raise RuntimeError("Unexpected motion or mode during switch")
                    now = time.monotonic()
                    if self.seq and now-self.last > J7_REPORT_TIMEOUT_S:
                        raise TimeoutError("J7 report gap")
                    self.seq += 1
                    self.last, self.value = now, v
                    self.feedback = feedback
                    self.peak = max(self.peak, abs(v))
                    if self.hit is None and abs(v) + 1e-7 >= self.limit:
                        self.hit = v
                    self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def check(self, fresh=False):
        with self.cv:
            if fresh:
                old = self.seq
                if not self.cv.wait_for(lambda: self.error or self.seq > old,
                                        timeout=J7_REPORT_TIMEOUT_S):
                    raise TimeoutError("J7 fresh report timeout")
            if self.error:
                raise RuntimeError("J7 monitoring failed") from self.error
            if not self.seq or time.monotonic()-self.last > J7_REPORT_TIMEOUT_S:
                raise TimeoutError("J7 stale report")
            return self.hit is not None


def _j7_open(xarm7, hand_worker, start, goal, angle, velocity, acceleration,
             records, path, watch, spacer_plan, torque_log=None):
    phase = _j7_drive(xarm7, hand_worker, start, goal, angle, velocity, acceleration,
                      records, path, watch, torque_log)
    if not watch.check():
        if phase is not None:
            raise RuntimeError("J7 cutoff without a latched current sample")
        return None
    confirmed = angle
    skipped = phase == "rotation_cutoff"
    phase = phase or "target_reached"

    # A latched application threshold can end the push. Do not clear faults
    # or continue on a trip before the first completed spacer command.
    if not (0 < confirmed <= angle + 1e-6):
        raise RuntimeError("J7 before confirmed SP_ROT movement; insertion blocked")
    wait_xarm_motion_done(xarm7)
    assert_xarm_normal(xarm7)
    samples = []
    for _ in range(2):
        watch.check(fresh=True)
        if watch.feedback[0] != 2 or xarm7.get_state() != 2:
            raise RuntimeError("J7: no idle confirmation")
        sample = np.array(xarm7.get_tcp_pose(is_radian=True), dtype=float).reshape(6)
        if not np.isfinite(sample).all():
            raise RuntimeError("J7: invalid TCP feedback")
        samples.append(sample)
    actual = samples[-1]
    drift = actual-samples[0]
    if (np.max(np.abs(drift[:3])) > .15 or
            np.max(np.abs(np.rad2deg(np.arctan2(np.sin(drift[3:]),np.cos(drift[3:]))))) > .15):
        raise RuntimeError("J7: TCP still moving")
    moved = float(actual[1]-start[1])
    planned = float(goal[1]-start[1])
    measured_dy = moved
    if skipped:
        # 回転完了時点で閾値到達。Y指令は出していないため復帰量もゼロ。
        _j7_verify_stopped_pose(actual, start)
        if abs(moved) > .15:
            raise RuntimeError("J7 unexpected Y travel before push")
        moved = 0.0
    elif moved > 0 or moved < planned-.25:
        raise RuntimeError("J7: missing or out-of-range Y travel")
    fraction = min(1., moved/planned)
    # Reject a geometrically insufficient opening. This is only a projection
    # based on the last acknowledged SP_ROT target, not a measured gap.
    length = float(spacer_plan.triangular_geometry.spacer_effective_length_mm)
    width = float(spacer_plan.book_width_mm)
    margin = float(spacer_plan.clearance_mm)
    projected = length*math.sin(math.radians(confirmed))
    if (not all(map(math.isfinite,(width,length,margin,projected))) or
            width <= 0 or margin < 0 or projected < width+margin):
        raise RuntimeError(f"J7: estimated opening insufficient {projected:.2f} mm")
    angular = goal[3:]-start[3:]
    expected = start.copy()
    expected[1] += moved
    expected[3:] += fraction*np.arctan2(np.sin(angular),np.cos(angular))
    _j7_verify_stopped_pose(actual, expected)
    watch.check()
    assert_xarm_normal(xarm7)
    if xarm7.arm.mode != 0 or xarm7.get_err_warn() != (0, 0) or xarm7.get_state() != 2:
        raise RuntimeError("J7 insertion requires normal position mode")
    result = dict(type="j7_push_complete", actual_dy_mm=moved, planned_dy_mm=planned,
                  cutoff_phase=phase, y_skipped=skipped, measured_dy_mm=measured_dy,
                  hit_A=watch.hit, peak_abs_A=watch.peak, sp_rot_ack_deg=confirmed,
                  projected_mm=projected, expected_pose=expected.tolist(),
                  stopped_pose=actual.tolist(), progress=fraction)
    records.append(result)
    _save_storage_0911_motion_log(path,records)
    watch.check()
    print("[J7 PUSH COMPLETE] -> insertion checks", result, flush=True)
    return result


def _j7_verify_stopped_pose(actual, expected):
    err = np.asarray(actual,dtype=float)-np.asarray(expected,dtype=float)
    degrees = np.rad2deg(np.arctan2(np.sin(err[3:]),np.cos(err[3:])))
    if (not np.isfinite(err).all() or
            np.max(np.abs(err[:3])) > STORAGE_INSERT_XYZ_TOLERANCE_MM or
            abs(err[1]) > .25 or np.max(np.abs(degrees[:2])) > .30 or
            abs(degrees[2]) > STORAGE_INSERT_YAW_TOLERANCE_DEG):
        raise RuntimeError("J7: TCP outside planned partial trajectory")


def _j7_drive(xarm7, hand_worker, start, goal, angle, velocity, acceleration,
              records, path, watch, torque_log=None):
    dy = float(goal[1]-start[1])
    if not np.isfinite([*start, *goal, angle, velocity, acceleration]).all() or dy >= 0 or min(angle, velocity, acceleration) <= 0:
        raise RuntimeError("Invalid left-book trajectory")
    speed = min(float(velocity), J7_CONTINUOUS_SPEED_MM_S)
    acceleration = min(float(acceleration), J7_CONTINUOUS_ACCELERATION_MM_S2)
    def pose():
        p = np.asarray(xarm7.get_tcp_pose(is_radian=True), dtype=float).reshape(6)
        if not np.isfinite(p).all():
            raise RuntimeError("Invalid measured pose")
        return p
    def log(phase):
        row = dict(type="j7_open", phase=phase, j7_A=watch.value,
                   peak_abs_A=watch.peak, hit_A=watch.hit, limit_A=watch.limit,
                   actual_pose=pose().tolist())
        records.append(row)
        _save_storage_0911_motion_log(path, records)
        print("[J7]", row, flush=True)
    api = xarm7.arm

    def status(allowed):
        state = xarm7.get_state()
        err, warn = xarm7.get_err_warn()
        if not api.connected or err or warn or state not in allowed:
            raise RuntimeError(f"J7 blocked: state={state} err={err} warn={warn}")
        return state

    def switch(target):
        # Only a locally requested idle mode change may enter MODE_CHANGED.
        # Never clear an error, enable a motor or resume an external stop.
        watch.check(fresh=True)
        status((2,))
        with watch.cv:
            if watch.feedback[0] != 2 or api.mode != watch.mode:
                raise RuntimeError("J7 mode switch requires idle feedback")
            watch.transition = target
        if api.set_mode(target) != 0:
            raise RuntimeError(f"J7 mode {target} rejected")
        until = time.monotonic()+.45
        while True:
            watch.check(fresh=True)
            state, _, mode = watch.feedback
            if time.monotonic() >= until:
                raise TimeoutError(f"J7 mode {target} not confirmed")
            if mode == target and api.mode == target and state in (2,5) and xarm7.get_state() == state:
                break
        if status((2,5)) == 5:
            watch.check()
            if (watch.feedback[2] != target or watch.feedback[0] != 5
                    or api.mode != target or status((5,)) != 5
                    or api.set_state(0) != 0):
                raise RuntimeError("J7 mode initialization failed")
        while time.monotonic() < until:
            watch.check(fresh=True)
            with watch.cv:
                if watch.feedback[0] == 2 and watch.feedback[2] == target:
                    watch.mode = target
                    watch.transition = None
                    break
        else:
            raise TimeoutError("J7 mode change did not settle")
        status((2,))
        print(f"[J7 MODE] mode={target} idle", flush=True)

    watch.check(fresh=True)
    assert_xarm_normal(xarm7)
    if xarm7.get_state() != 2 or watch.check():
        raise RuntimeError("J7 not ready before spacer rotation")
    import re
    code, version = api.get_version()
    fw = re.search(r"(?<![0-9])v?([0-9]+)[.]([0-9]+)[.]([0-9]+)", str(version))
    if code != 0 or not fw or tuple(map(int, fw.groups())) < (1,11,0):
        raise RuntimeError(f"J7 requires verified firmware >=1.11.0: {version}")
    print(f"[J7 FW] {version}", flush=True)
    log("before_rotation")
    if watch.check() or api.mode != 0:
        raise RuntimeError("J7 not ready before SP_ROT")
    _j7_verify_stopped_pose(pose(), start)
    switch(7)
    _j7_verify_stopped_pose(pose(), start)
    status((2,))
    hit = watch.check(fresh=True)
    if watch.feedback[0] != 2 or api.mode != 7:
        raise RuntimeError("J7 invalid mode before Y motion")
    if hit or watch.check():
        switch(0)
        raise RuntimeError("J7 cutoff before SP_ROT start; opening unconfirmed")

    def rotate():
        if watch.check():
            raise RuntimeError("J7 cutoff before SP_ROT dispatch")
        if torque_log is not None:
            torque_log.mark("SP_ROT_START")
        if hand_worker.rotate_spacer(angle) is False:
            raise RuntimeError("SP_ROT failed")
        if torque_log is not None:
            torque_log.mark("SP_ROT_DONE")

    def check_rotation():
        if rotation.done():
            rotation.result()  # Propagate worker failures during asynchronous MoveL.

    print(f"[J7 PARALLEL] SP_ROT={angle:.2f} deg speed={speed} mm/s "
          f"acc={acceleration} mm/s^2 limit={watch.limit} A", flush=True)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="J7_SP_ROT") as pool:
        try:
            rotation = pool.submit(rotate)
            check_rotation()
            skipped = watch.check()
            if not skipped:
                if xarm7._moveL(goal.tolist(), speed, acceleration, True) != 0:
                    raise RuntimeError("Continuous MoveL rejected")
                hold_deadline = None
                hold = None
                stable_since = None
                while True:
                    check_rotation()
                    hit = watch.check()
                    state, y, mode = watch.feedback
                    if mode != 7 or y > start[1]+.25 or y < goal[1]-.25:
                        raise RuntimeError("J7 invalid mode or Y outside trajectory")
                    if hold_deadline is not None and time.monotonic() >= hold_deadline:
                        raise TimeoutError(f"J7 cutoff stop unconfirmed: y={y:.3f} state={state}")
                    if hit and hold is None:
                        # Mode 7 replaces the running target. Never queue a second MoveL in Mode 0.
                        hold = pose()
                        if not goal[1]-.25 <= hold[1] <= start[1]+.25:
                            raise RuntimeError("J7 hold target outside Y range")
                        status((1,2))
                        watch.check()
                        if api.mode != 7 or watch.feedback[2] != 7:
                            raise RuntimeError("Online planning lost")
                        if xarm7._moveL(hold.tolist(), speed, acceleration, True) != 0:
                            raise RuntimeError("J7 target replacement failed")
                        hold_deadline = time.monotonic()+1.
                        stable_since = None
                        print(f"[J7 CUTOFF] hit={watch.hit} hold_y={hold[1]:.3f}", flush=True)
                        continue
                    target = goal if hold is None else hold
                    if hold is not None and abs(y-hold[1]) > .25:
                        raise RuntimeError("J7 hold drift")
                    if state == 2 and abs(y-target[1]) <= .2:
                        if stable_since is None:
                            stable_since = time.monotonic()
                        if time.monotonic()-stable_since >= .12:
                            status((2,))
                            _j7_verify_stopped_pose(pose(), target)
                            break
                    else:
                        stable_since = None
                    with watch.cv:
                        watch.cv.wait_for(lambda: watch.error or
                                          (hold is None and watch.hit is not None), timeout=.01)
            # Independent motion profiles. Only the insertion requires both.
            while not rotation.done():
                watch.check(fresh=True)
                if watch.feedback[0] != 2 or watch.feedback[2] != 7:
                    raise RuntimeError("J7 left idle while waiting for SP_ROT")
            rotation.result()
            watch.check(fresh=True)
            status((2,))
            _j7_verify_stopped_pose(pose(), start if skipped else target)
        except BaseException:
            # Stop the arm before waiting for any outstanding worker RPC.
            xarm7.emergency_stop()
            raise
    log("rotation_complete")
    switch(0)
    watch.check(fresh=True)
    _j7_verify_stopped_pose(pose(), start if skipped else target)
    if skipped:
        return "rotation_cutoff"
    log("cutoff" if watch.hit is not None else "complete")
    if watch.hit is not None:
        return "push_cutoff"


def open_tilted_spacer_y_roll_parallel(
        *,
        hand_worker: Any,
        xarm7: Any,
        classification: str,
        spacer_command_angle_deg: float,
        tilted_pre_insert_y_mm: float,
        image_guide_angle_deg: float,
        pre_insert_original_pose: np.ndarray,
        motion_records: list[dict[str, Any]],
        motion_log_path: Path,
        spacer_plan=None,
        j7_result=None,
        torque_log=None,
) -> float:
    """Open SP_ROT and move Y/Roll concurrently. Physical LEFT uses continuous J7-limited motion.

    The xArm has only one active motion command. This helper joins the
    Dynamixel rotation thread and verifies xArm target before insertion.
    Right-book tilt keeps the existing +Yaw pre-insert maneuver; its Yaw is
    restored separately before insertion. Left-book tilt restores Yaw here.

    Returns the |alpha| * TILTED_PRE_INSERT_ROLL_FACTOR angle in degrees.
    """
    if classification not in {"triangular_left_tilted", "triangular_right_tilted"}:
        raise RuntimeError(f"unsupported tilted classification: {classification}")
    if ENABLE_SPACER_VIRTUAL_TCP:
        raise RuntimeError(
            "Parallel SP_ROT/Y/Roll is not validated with spacer virtual TCP enabled"
        )
    angle = float(spacer_command_angle_deg)
    dy = float(tilted_pre_insert_y_mm)
    guide_angle = float(image_guide_angle_deg)
    original = np.asarray(pre_insert_original_pose, dtype=float).reshape(6)
    if not all(np.isfinite(v) for v in (angle, dy, guide_angle)):
        raise RuntimeError("nonfinite parallel SP_ROT/Y/Roll command")
    if angle < 0.0 or (classification == "triangular_left_tilted" and angle == 0.0):
        raise RuntimeError(f"invalid SP_ROT opening command: {angle}")

    # Physical RIGHT book tilt: no Roll compensation. LEFT book remains -|alpha|/2.
    roll_offset_deg = (
        0.0 if classification == "triangular_left_tilted"
        else abs(90.0 - guide_angle) * TILTED_PRE_INSERT_ROLL_FACTOR
    )
    start_pose = np.asarray(
        xarm7.get_tcp_pose(is_radian=True), dtype=float,
    ).reshape(6)
    target_pose = start_pose.copy()
    target_pose[1] += dy

    # 実世界RIGHT傾斜：リーチング時のRollをそのまま維持する。
    if classification == "triangular_left_tilted":
        target_pose[3] = float(start_pose[3])
    elif classification == "triangular_right_tilted":
        # 実世界LEFT傾斜：これまでどおり基準Roll - |alpha|/2。
        target_pose[3] = float(original[3]) - np.deg2rad(roll_offset_deg)

    target_pose[4] = float(start_pose[4])  # Pitchは変更しない

    if classification == "triangular_left_tilted":
        # Real-world right book tilt: preserve original +Yaw maneuver.
        yaw_change_deg = -float(STORAGE_PRE_INSERT_YAW_DEG)
        if yaw_change_deg <= 0.0:
            raise RuntimeError(f"invalid RIGHT +Yaw command: {yaw_change_deg}")
        if dy >= 0.0:
            raise RuntimeError(f"RIGHT tilted Y must be negative: {dy}")
        target_pose[5] += np.deg2rad(yaw_change_deg)
        velocity = float(RIGHT_TILTED_SIMULTANEOUS_VELOCITY_MM_S)
        acceleration = float(RIGHT_TILTED_SIMULTANEOUS_ACCELERATION_MM_S2)
        xyz_tolerance_mm = 3.0
    else:
        # Real-world left book tilt: original Yaw is recovered concurrently.
        target_pose[5] = float(original[5])
        velocity = J7_CONTINUOUS_SPEED_MM_S
        acceleration = J7_CONTINUOUS_ACCELERATION_MM_S2
        xyz_tolerance_mm = float(STORAGE_INSERT_XYZ_TOLERANCE_MM)

    label = "PARALLEL SP_ROT + xArm Y/ROLL/YAW"
    if classification == "triangular_right_tilted":
        label = "PARALLEL SP_ROT + J7 online Y/ROLL/YAW"
    print(f"\n[{label}]")
    print(f"classification={classification}; SP_ROT={angle:+.2f}deg")
    print(f"xArm dY={dy:+.2f}mm; Roll offset from base={-roll_offset_deg:+.2f}deg")
    print(f"xArm target pose={target_pose.tolist()}")
    motion_records.append({
        "type": "motion_command",
        "label": label,
        "start_tcp_pose_mm_rad": start_pose.tolist(),
        "target_tcp_pose_mm_rad": target_pose.tolist(),
        "sp_rot_command_deg": angle,
        "velocity_mm_s": velocity,
        "acceleration_mm_s2": acceleration,
    })
    _save_storage_0911_motion_log(motion_log_path, motion_records)

    # The old left-book sequence waited before starting SP_ROT.
    # Preserve that configured wait, but apply it before BOTH concurrent moves.
    if classification == "triangular_right_tilted":
        time.sleep(SPACER_ROTATION_START_DELAY_SEC)

        with _J7Watch(xarm7.host, J7_CUTOFF_A) as watch:
            if spacer_plan is None or j7_result is None:
                raise RuntimeError("J7 insertion context missing")
            result = _j7_open(xarm7, hand_worker, start_pose, target_pose, angle,
                              velocity, acceleration, motion_records, motion_log_path,
                              watch, spacer_plan, torque_log)
            if result is not None:
                j7_result.update(result)
        return float(roll_offset_deg)

    rotation_errors: list[Exception] = []

    def rotate() -> None:
        try:
            if torque_log is not None:
                torque_log.mark("SP_ROT_START")
            if hand_worker.rotate_spacer(angle) is False:
                raise RuntimeError("SP_ROT opening failed")
            if torque_log is not None:
                torque_log.mark("SP_ROT_DONE")
        except Exception as exc:
            rotation_errors.append(exc)

    rotation_thread = threading.Thread(
        target=rotate, name="parallel_sp_rot_open", daemon=False,
    )
    rotation_thread.start()
    arm_error: BaseException | None = None
    ret: Any = None
    try:
        # Single Cartesian command for Y + Roll (+ Yaw): no xArm command race.
        ret = xarm7._moveL(target_pose.tolist(), velocity, acceleration, False)
    except BaseException as exc:
        arm_error = exc
    finally:
        rotation_thread.join()
    if rotation_errors or arm_error is not None or ret != 0:
        raise RuntimeError(
            "Parallel SP_ROT/Y/Roll failed; insertion blocked: "
            f"SP_ROT_errors={rotation_errors!r}, xArm_error={arm_error!r}, "
            f"xArm_return={ret!r}"
        )

    wait_xarm_motion_done(xarm7)
    assert_xarm_normal(xarm7)
    actual = np.asarray(xarm7.get_tcp_pose(is_radian=True), dtype=float).reshape(6)
    xyz_error = actual[:3] - target_pose[:3]
    rpy_error_deg = np.rad2deg(np.arctan2(
        np.sin(actual[3:6] - target_pose[3:6]),
        np.cos(actual[3:6] - target_pose[3:6]),
    ))
    print(f"[PARALLEL OPEN DONE] XYZ error [mm]={xyz_error.tolist()}")
    print(f"[PARALLEL OPEN DONE] RPY error [deg]={rpy_error_deg.tolist()}")
    if (np.any(np.abs(xyz_error) > xyz_tolerance_mm)
            or np.any(np.abs(rpy_error_deg) > STORAGE_INSERT_YAW_TOLERANCE_DEG)):
        raise RuntimeError("Parallel SP_ROT/Y/Roll xArm target not reached; insertion blocked")
    print("[PARALLEL OPEN DONE] SP_ROT and xArm Y/Roll complete")
    return float(roll_offset_deg)


def run_one_view_without_held_book_recognition(
        *,
        rgb_path: str | Path,
        depth_path: str | Path,
        camera_params_path: str | Path,
        output_dir: str | Path,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Run one normal SAM3 Without recognition from saved RGB-D only.

    This deliberately excludes grasping, multi-view capture/selection, camera,
    ROS, and robot motion so the same path can be used by the thesis 100-scene
    recognition evaluation without changing the existing storage cycle.
    """
    from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
        run_saved_rgbd_without_held_book,
    )

    return run_saved_rgbd_without_held_book(
        rgb_path,
        depth_path,
        camera_params_path,
        shot_dir=output_dir,
        recognition_profile="E_noD",
    )


# Image-merge-only settings. Original storage/config.py stays unchanged.
IMAGE_MERGE_SETTLE_AFTER_MOVE_SEC = 0.05  # short settling; verify vibration/blur on hardware
IMAGE_MERGE_CAMERA_FPS = 15  # set to 6 if the actual RGB-D stream is unsupported


def _verify_gap_inset(res, classification):
    """異なる版の認識結果や左右の不一致を実機指令に渡さない。"""
    info = res.get("gap_inset") or {}
    expected = {"triangular_right_tilted": "right",
                "triangular_left_tilted": "left"}.get(classification)
    if not expected or info.get("method") != "edge_normal_v2" or info.get("side") != expected:
        raise RuntimeError("Gap inset missing or side mismatch: check Storage_SAM3_merge_geometry.py")
    x, y = info["selected_x"], info["target_y"]
    lo, hi = info["allowed_x"]
    mask = np.asarray(res["selected_space_mask"], dtype=bool)
    if (res.get("target_3d_mode") != "depth_ref" or
            tuple(res["first_target_px_selected"]) != (x, y) or
            mask.ndim != 2 or not 0 <= y < mask.shape[0] or
            not 0 <= lo <= x <= hi < mask.shape[1] or not mask[y, x]):
        raise RuntimeError("Gap inset: invalid point or depth mode")
    print(f"[GAP INSET] image_side={expected} pixel=({x},{y}) "
          f"normal_inset={info['actual_inset_mm']:.3f} mm clamped={info['clamped']}", flush=True)


def _open_with_payload(callback, **kwargs):
    if callback is None:
        return open_tilted_spacer_y_roll_parallel(**kwargs)
    return callback(open_tilted_spacer_y_roll_parallel, **kwargs)


def run_one_storage_cycle(
        *,
        hand_worker: Any,
        xarm7: Any,
        cycle_index: int,
        capture_cycle_root: Path,
        camera_session: Any,
        already_holding_book: bool = False,
        book_width_mm: float = TEST_BOOK_WIDTH_MM,
        on_capture_return=None,
        sweep_center_pose=None,
        sweep_mm: float = 70.0,
        on_stage_update=None,
        during_spacer_open=None,
) -> bool:
    """Run one complete grasp/recognition/storage/return cycle.

    Hardware objects are owned by :func:`main` and reused here.  Returning
    ``False`` preserves the existing Ctrl+D meaning: end the whole program
    normally after returning toward the capture side.
    """
    from Dynamixel_win_pro_hand_book.HandBook_Storage import (
        RIGHT_TILTED_SP_LIN_REDUCTION_STEPS,
        SP_LIN_RIGHT_TILTED_FRONT,
    )
    from detection.pro_handbook.sam_py_demo.Storage_SAM3_image_merge import (
        capture_storage_view,
        recognize_storage_views_live,
        prepare_captured_pair, MERGE_SCALE, MERGE_THREADS,
    )
    import cv2
    from xarm7.control.robot_base_coordinate import cam_mm_to_robot_mm
    from xarm7.control.xarm7 import (
        TCP_ACC_1,
        TCP_ACC_2,
        TCP_VEL_1,
        TCP_VEL_2,
    )

    _shelf_trace = None
    try:
        book_width_mm = float(book_width_mm)
        if not math.isfinite(book_width_mm) or book_width_mm <= 0.0:
            raise ValueError("Book width must be finite and positive")
        print(f"[STORAGE] held book width = {book_width_mm:.2f} mm")
        # This check intentionally runs before the first cycle motion.
        validate_storage_0911_depth_constants()
        validate_spacer_virtual_tcp_runtime_configuration()
        print(
            "\n"
            "==================================================\n"
            f" STORAGE CYCLE {cycle_index} START\n"
            "=================================================="
        )

        # A new function frame is created for every cycle.  Keep all mutable
        # recognition, planning, target, and spacer state explicit here so no
        # result or capture TCP pose can leak from the previous book.
        capture_tcp_pose_1 = None
        capture_tcp_pose_2 = None
        capture_tcp_pose_3 = None
        decision = None
        res = None
        recognition_source = None
        rectangular_bottleneck_info = None
        selected_space_width_info = None
        diagnostic_current_opening_mm = None
        motion_target_cam = None
        right_side_target_info = None
        left_boundary_target_info = None
        spacer_required = False
        spacer_rotation_reset = False

        if already_holding_book:
            print("[STORAGE] existing grasp and capture pose retained")
            assert_xarm_normal(xarm7)
        else:
            ret = xarm7.moveJ_to_capture_right_strage(asynchronous=False)
            print("[STORAGE] capture pose ret =", ret)
            if ret != 0:
                raise RuntimeError(f"capture pose move failed: ret={ret}")

            capture_offset_before_pose = np.asarray(
                xarm7.get_tcp_pose(is_radian=True),
                dtype=np.float64,
            ).reshape(6)
            print("\n[STORAGE CAPTURE HEIGHT OFFSET]")
            print(
                "capture Z offset = "
                f"{STORAGE_CAPTURE_Z_OFFSET_MM:+.2f} mm"
            )
            if STORAGE_CAPTURE_Z_OFFSET_MM < 0.0:
                print("direction = robot -Z")
            elif STORAGE_CAPTURE_Z_OFFSET_MM > 0.0:
                print("direction = robot +Z")
            else:
                print("direction = none (0 mm offset)")
            print("applied before grasp = True")
            print("before offset TCP =", capture_offset_before_pose.tolist())
            capture_z_ret = xarm7.moveL_z_offset(
                z_offset=STORAGE_CAPTURE_Z_OFFSET_MM,
                asynchronous=False,
            )
            print("capture Z MoveL ret =", capture_z_ret)
            if capture_z_ret != 0:
                raise RuntimeError(
                    "storage capture Z offset failed after grasp: "
                    f"ret={capture_z_ret}"
                )
            capture_offset_after_pose = np.asarray(
                xarm7.get_tcp_pose(is_radian=True),
                dtype=np.float64,
            ).reshape(6)
            print("after offset TCP =", capture_offset_after_pose.tolist())
            capture_offset_state = xarm7.get_state()
            capture_offset_error = int(xarm7.arm.error_code)
            capture_offset_warn = int(xarm7.arm.warn_code)
            print(
                "[STORAGE CAPTURE HEIGHT OFFSET] xArm check: "
                f"state={capture_offset_state}, "
                f"error={capture_offset_error}, warn={capture_offset_warn}"
            )
            if capture_offset_state in (4, 5) or capture_offset_error != 0:
                raise RuntimeError(
                    "xArm abnormal after storage capture Z offset: "
                    f"state={capture_offset_state}, "
                    f"error={capture_offset_error}, warn={capture_offset_warn}"
                )
            # Z降下完了後に書籍を把持
            hand_worker.open_until_full(asynchronous=False)
            time.sleep(GRIPPER_OPEN_TO_GRASP_WAIT_SEC)
            hand_worker.grasp()

            print(f"1st capture Z offset applied = {STORAGE_CAPTURE_Z_OFFSET_MM != 0.0}")
            print(f"2nd capture keeps same Z offset = {STORAGE_CAPTURE_Z_OFFSET_MM:+.2f} mm")

        from storage.sweep_capture_ik import make_sweep_poses, assert_pose_close
        sweep_poses = None if sweep_center_pose is None else make_sweep_poses(sweep_center_pose, sweep_mm)
        reference_view = 1 if sweep_poses is None else 2
        if sweep_poses is not None:
            if not already_holding_book:
                raise RuntimeError("Sweep start requires verified integrated capture pose")
            assert_pose_close(xarm7.get_tcp_pose(is_radian=True), sweep_poses[0], "1st capture start")
            print(f"[SHELF SWEEP] reference={reference_view}, targets Y={[float(p[1]) for p in sweep_poses]}")
        (capture_cycle_root / "capture_order.json").write_text(json.dumps({
            "reference_view": reference_view,
            "offsets_y_mm": [0.0, float(SECOND_CAPTURE_DY_MM),
                             -float(SECOND_CAPTURE_DY_MM)] if sweep_poses is None else [-float(sweep_mm), 0.0,
                                                                                        float(sweep_mm)],
            "planned_tcp_poses_mm_rad": None if sweep_poses is None else [p.tolist() for p in sweep_poses],
        }, indent=2), encoding="utf-8")

        def move_to_second_capture() -> None:
            nonlocal capture_tcp_pose_1
            capture_tcp_pose_1 = xarm7.get_tcp_pose(is_radian=True)
            print("[STORAGE] 1st capture TCP pose =", capture_tcp_pose_1)
            if sweep_poses is not None:
                assert_pose_close(capture_tcp_pose_1, sweep_poses[0], "1st capture TCP")
                second_capture_move_ret = xarm7._moveL(
                    sweep_poses[1].tolist(), velocity=CAPTURE_SHIFT_VELOCITY_MM_S * 2.5,
                    acceleration=CAPTURE_SHIFT_ACCELERATION_MM_S2 * 2.5, asynchronous=True)
            else:
                second_capture_move_ret = xarm7.moveL_y_offset(
                    SECOND_CAPTURE_DY_MM,
                    velocity=CAPTURE_SHIFT_VELOCITY_MM_S * 2.5,
                    acceleration=CAPTURE_SHIFT_ACCELERATION_MM_S2 * 2.5,
                    asynchronous=True,
                )
            print(
                "[STORAGE] move to 2nd capture ret =",
                second_capture_move_ret,
            )
            if second_capture_move_ret != 0:
                raise RuntimeError(
                    "move to second storage capture failed: "
                    f"ret={second_capture_move_ret}"
                )

        def move_to_third_capture() -> None:
            nonlocal capture_tcp_pose_2
            capture_tcp_pose_2 = xarm7.get_tcp_pose(is_radian=True)
            print("[STORAGE] 2nd capture TCP pose =", capture_tcp_pose_2)
            print("[STORAGE] Mandatory 3rd capture")
            if sweep_poses is not None:
                assert_pose_close(capture_tcp_pose_2, sweep_poses[1], "2nd/center capture TCP")
                ret = xarm7._moveL(sweep_poses[2].tolist(),
                                   velocity=THIRD_CAPTURE_VELOCITY_MM_S * 2.5,
                                   acceleration=THIRD_CAPTURE_ACCELERATION_MM_S2 * 2.5, asynchronous=True)
                if ret != 0:
                    raise RuntimeError(f"move to third sweep capture failed: {ret}")
                return
            first_pose = np.asarray(
                capture_tcp_pose_1,
                dtype=np.float64,
            ).reshape(6)
            current_pose = np.asarray(
                capture_tcp_pose_2,
                dtype=np.float64,
            ).reshape(6)
            third_target_y_mm = (
                    float(capture_tcp_pose_1[1]) - SECOND_CAPTURE_DY_MM
            )
            third_move_dy_mm = third_target_y_mm - float(current_pose[1])

            print("[STORAGE] 3rd target is symmetric about 1st capture")
            print(f"[STORAGE] 1st capture Y = {float(first_pose[1]):.3f} mm")
            print(
                "[STORAGE] 2nd/current Y = "
                f"{float(current_pose[1]):.3f} mm"
            )
            print(f"[STORAGE] 3rd target Y = {third_target_y_mm:.3f} mm")
            print(f"[STORAGE] move to 3rd capture dY = {third_move_dy_mm:.3f} mm")

            third_capture_move_ret = xarm7.moveL_y_offset(
                third_move_dy_mm,
                velocity=THIRD_CAPTURE_VELOCITY_MM_S * 2.5,
                acceleration=THIRD_CAPTURE_ACCELERATION_MM_S2 * 2.5,
                asynchronous=True,
            )
            if third_capture_move_ret != 0:
                raise RuntimeError(
                    "move to third storage capture failed: "
                    f"ret={third_capture_move_ret}"
                )

        first_capture_root = capture_cycle_root / "1st"
        second_capture_root = capture_cycle_root / "2nd"
        third_capture_root = capture_cycle_root / "3rd"
        view_timings: dict[int, dict[str, float]] = {}
        if on_stage_update is not None:
            on_stage_update("SHELF_RECOGNITION")
        storage_recognition_started = time.perf_counter()
        if not camera_session.is_started:
            camera_session.start()
        else:
            print("[PARALLEL] reuse prewarmed RealSense session")

        # New recognition mode: capture first, infer after all 3 views.
        geometry_kwargs = dict(storage_geometry_run_kwargs())
        geometry_kwargs['fps'] = int(camera_session.fps)
        cv2.setNumThreads(MERGE_THREADS)
        print(f"[FAST CAPTURE] fps={camera_session.fps}, settle={IMAGE_MERGE_SETTLE_AFTER_MOVE_SEC:.2f}s")
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="merge_feature") as feature_executor, \
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="merge_save") as save_executor, \
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera_stop") as camera_executor:
            views = []
            view_timings[1] = {}
            print("\n========== STORAGE 1st CAPTURE ==========")
            if not already_holding_book:
                time.sleep(STORAGE_SETTLE_AFTER_GRASP_SEC)
            else:
                # Keep a short settling interval after the verified shelf pose.
                time.sleep(IMAGE_MERGE_SETTLE_AFTER_MOVE_SEC)
            views.append(capture_storage_view(
                out_dir=first_capture_root, camera_session=camera_session,
                geometry_kwargs=geometry_kwargs,
                after_capture_callback=move_to_second_capture,
                timing_sink=view_timings[1],
                feature_executor=feature_executor, save_executor=save_executor,
            ))
            if capture_tcp_pose_1 is None:
                raise RuntimeError("1st capture completed without capture-time TCP")
            print(f"[STORAGE] 1st shot_dir = {views[0]['shot_dir']}")

            wait_xarm_motion_done(xarm7)
            second_capture_state = xarm7.get_state()
            second_capture_error = int(xarm7.arm.error_code)
            second_capture_warn = int(xarm7.arm.warn_code)
            print(
                "[STORAGE] arrived at 2nd capture position: "
                f"state={second_capture_state}, error={second_capture_error}, "
                f"warn={second_capture_warn}"
            )
            if second_capture_state in (4, 5) or second_capture_error != 0:
                raise RuntimeError(
                    "xArm abnormal before second storage capture: "
                    f"state={second_capture_state}, error={second_capture_error}, "
                    f"warn={second_capture_warn}"
                )
            view_timings[2] = {}
            print("\n========== STORAGE 2nd CAPTURE ==========")
            if sweep_poses is not None:
                assert_pose_close(xarm7.get_tcp_pose(is_radian=True), sweep_poses[1], "2nd capture arrival")
            time.sleep(IMAGE_MERGE_SETTLE_AFTER_MOVE_SEC)
            views.append(capture_storage_view(
                out_dir=second_capture_root, camera_session=camera_session,
                geometry_kwargs=geometry_kwargs,
                after_capture_callback=move_to_third_capture,
                timing_sink=view_timings[2],
                feature_executor=feature_executor, save_executor=save_executor,
            ))
            print(f"[STORAGE] 2nd shot_dir = {views[1]['shot_dir']}")
            if capture_tcp_pose_2 is None:
                raise RuntimeError("2nd capture completed without capture-time TCP")
            # Directed pair: first donor -> actual reference view.
            donor_idx, ref_idx = (0, 1) if reference_view == 2 else (1, 0)
            pair_future = feature_executor.submit(prepare_captured_pair, views[donor_idx], views[ref_idx], MERGE_SCALE)
            wait_xarm_motion_done(xarm7)
            third_capture_state = xarm7.get_state()
            third_capture_error = int(xarm7.arm.error_code)
            third_capture_warn = int(xarm7.arm.warn_code)
            print(
                "[STORAGE] arrived at 3rd capture position: "
                f"state={third_capture_state}, error={third_capture_error}, "
                f"warn={third_capture_warn}"
            )
            if third_capture_state in (4, 5) or third_capture_error != 0:
                raise RuntimeError(
                    "xArm abnormal before third storage capture: "
                    f"state={third_capture_state}, "
                    f"error={third_capture_error}, "
                    f"warn={third_capture_warn}"
                )

            def record_third_pose():
                nonlocal capture_tcp_pose_3
                capture_tcp_pose_3 = xarm7.get_tcp_pose(is_radian=True)
                print("[STORAGE] 3rd capture TCP pose =", capture_tcp_pose_3)
                if sweep_poses is not None:
                    assert_pose_close(capture_tcp_pose_3, sweep_poses[2], "3rd capture TCP")

            view_timings[3] = {}
            print("\n========== STORAGE 3rd CAPTURE ==========")
            if sweep_poses is not None:
                assert_pose_close(xarm7.get_tcp_pose(is_radian=True), sweep_poses[2], "3rd capture arrival")
            time.sleep(IMAGE_MERGE_SETTLE_AFTER_MOVE_SEC)
            views.append(capture_storage_view(
                out_dir=third_capture_root, camera_session=camera_session,
                geometry_kwargs=geometry_kwargs,
                after_capture_callback=record_third_pose,
                timing_sink=view_timings[3],
                feature_executor=feature_executor, save_executor=save_executor,
            ))
            print(f"[STORAGE] 3rd shot_dir = {views[2]['shot_dir']}")
            if capture_tcp_pose_3 is None:
                raise RuntimeError("3rd capture completed without capture-time TCP")
            if len({str(v['shot_dir']) for v in views}) != 3:
                raise RuntimeError("Repeated storage shot_dir; insertion blocked")
            # The three captures are owned copies, including depth and intrinsics.
            # No more acquisition in this cycle; overlap camera shutdown with recognition.
            camera_stop_started = time.perf_counter()

            def stop_captured_camera():
                camera_session.stop()
                return time.perf_counter() - camera_stop_started

            camera_stop_future = camera_executor.submit(stop_captured_camera)
            print("[STORAGE MODE] IMAGE MERGE + REAL RGB-D VERIFICATION")
            merged_timings = {}
            selected_index, merged_result = recognize_storage_views_live(
                views,
                out_dir=capture_cycle_root / "image_merge",
                show_debug_images=not AUTO_RUN,
                timing_sink=merged_timings,
                pair_future=pair_future,
                reference_view=reference_view,
                book_width_mm=book_width_mm,
            )
            if selected_index != reference_view:
                raise RuntimeError("Recognition reference mismatch; insertion blocked")
            for i, view in enumerate(views, 1):
                # Surface asynchronous write failures before any insertion planning.
                view_timings[i]['raw_save_time_s'] = view['save_future'].result()
                print(
                    f"[FAST CAPTURE] view={i}, acquisition={view['capture_sec']:.3f}s, background_save={view_timings[i]['raw_save_time_s']:.3f}s")
            camera_stop_wait_started = time.perf_counter()
            camera_stop_total = camera_stop_future.result()
            merged_timings["camera_stop_background_s"] = camera_stop_total
            merged_timings["camera_stop_remaining_s"] = time.perf_counter() - camera_stop_wait_started
            print(
                f"[PARALLEL] camera stop total={camera_stop_total:.3f}s, remaining={merged_timings['camera_stop_remaining_s']:.3f}s")
            print(f"[FAST CAPTURE] remaining feature wait={merged_timings.get('remaining_feature_wait_s', 0):.3f}s")
        view_timings[selected_index].update(merged_timings)
        # The original planner receives the actual-view result, and uses the
        # capture-time TCP from that same view. No fake geometry is supplied.
        candidates = []
        for index, (label, pose, view) in enumerate(zip(
                ("1st", "2nd", "3rd"),
                (capture_tcp_pose_1, capture_tcp_pose_2, capture_tcp_pose_3),
                views,
        ), start=1):
            if index == selected_index:
                candidate = evaluate_storage_capture_candidate(
                    label=label, capture_index=index, result=merged_result,
                    capture_tcp_pose=pose, book_width_mm=book_width_mm,
                )
            else:
                candidate = StorageCaptureCandidate(
                    label=label, capture_index=index,
                    capture_tcp_pose=tuple(np.asarray(pose, dtype=np.float64).reshape(6).tolist()),
                    shot_dir=str(view['shot_dir']),
                    recognition_error="not selected for real RGB-D verification by merged proposal",
                )
            candidates.append(candidate)
            if candidate.decision is not None:
                log_storage_space_classification(candidate.decision, f"{label} capture")
            log_storage_capture_candidate(candidate)
        if not any(candidate.usable for candidate in candidates):
            raise RuntimeError("Merged candidate failed original storage planner; insertion blocked")

        selected_candidate, selection_reason = (
            select_best_storage_capture(candidates)
        )

        log_two_view_selection(
            candidates,
            selected_candidate,
            selection_reason,
        )
        storage_recognition_total_s = (
                time.perf_counter() - storage_recognition_started
        )
        _print_storage_timing_summary(
            camera_session,
            view_timings,
            storage_recognition_total_s,
        )

        if (
                selected_candidate.result is None
                or selected_candidate.decision is None
                or selected_candidate.spacer_plan is None
                or selected_candidate.capture_tcp_pose is None
        ):
            raise RuntimeError(
                "selected storage candidate is missing required state"
            )
        if (
                selected_candidate.decision.classification not in {
            "triangular_left_tilted", "triangular_right_tilted"
        }
                or not selected_candidate.spacer_plan.spacer_required
                or not selected_candidate.spacer_plan.feasible
        ):
            raise RuntimeError("Mandatory spacer plan required; direct insertion prohibited")
        angle_rad, first_target_cam, res = selected_candidate.result
        decision = selected_candidate.decision
        _verify_gap_inset(res, decision.classification)
        # 最終的に採用した認識画像を親フォルダに保存
        selected_final_path = (
                Path(selected_candidate.shot_dir)
                / "final_space_target_point.png"
        )

        output_final_path = capture_cycle_root / "final.png"

        if selected_final_path.is_file():
            shutil.copy2(
                selected_final_path,
                output_final_path,
            )

            print(
                f"[STORAGE FINAL IMAGE] "
                f"selected={selected_candidate.label}"
                f" -> {output_final_path}"
            )
        else:
            print(
                f"[WARN] Selected final image not found: "
                f"{selected_final_path}"
            )
        spacer_plan = selected_candidate.spacer_plan
        if not math.isclose(float(spacer_plan.book_width_mm), book_width_mm,
                            rel_tol=0.0, abs_tol=1e-9):
            raise RuntimeError("Selected spacer plan book width mismatch")
        # G_max > book certifies only capacity; all insertions use a spacer.
        if decision.classification == "triangular_left_tilted":
            motion_mode = "right_book_tilt_with_spacer"
        elif decision.classification == "triangular_right_tilted":
            motion_mode = "left_book_tilt_with_spacer"
        else:
            raise RuntimeError(
                f"unsupported motion classification: {decision.classification}"
            )
        print(
            "[STORAGE SELECTED METHOD] capacity=AVAILABLE; "
            f"classification={decision.classification}; method={motion_mode}"
        )
        rectangular_bottleneck_info = (
            selected_candidate.rectangular_bottleneck_info
        )
        selected_space_width_info = (
            selected_candidate.selected_space_width_info
        )
        diagnostic_current_opening_mm = (
            selected_candidate.diagnostic_current_opening_mm
        )
        coordinate_transform_arm = FrozenTcpArm(
            xarm7,
            selected_candidate.capture_tcp_pose,
        )
        recognition_source = selected_candidate.label
        print(
            "[STORAGE] coordinate transform uses saved "
            f"{recognition_source} capture TCP pose"
        )

        log_storage_spacer_plan(
            spacer_plan,
            rectangular_bottleneck_info=rectangular_bottleneck_info,
            selected_space_width_info=selected_space_width_info,
            diagnostic_current_opening_mm=diagnostic_current_opening_mm,
        )
        if ENABLE_XARM_LATERAL_CORRECTION:
            raise RuntimeError(
                "ENABLE_XARM_LATERAL_CORRECTION must remain False for this "
                "standalone geometry-based spacer experiment"
            )
        if not spacer_plan.feasible:
            raise RuntimeError(
                "storage spacer plan aborted before reaching/spacer motion: "
                f"decision={spacer_plan.decision}, "
                f"reason={spacer_plan.reason}"
            )
        spacer_angle_magnitude_deg = (
            spacer_plan.spacer_angle_magnitude_deg
        )
        spacer_command_angle_deg = spacer_plan.spacer_command_angle_deg

        # 左右傾斜のSP_ROTと、1回目挿入直前のxArm Y移動を決定する。
        # α=90-image_angle（実世界左傾きで負、右傾きで正）。
        # SP_ROTは傾斜角の絶対値に比例させる。
        # θは 90deg - abs(α)/2 を上限とする（θ + abs(α)/2 <= 90deg）。
        # θ=clip((H/D - 傾斜補正係数)*abs(α), 0, 90 - abs(α)/2)[deg]。
        # Dには従来のSP_ROT_ASIN_DISPLACEMENT_MMを利用する（変数名のみ旧称）。
        # 実世界左右の傾きに応じたY移動式・符号は維持する。
        tilted_pre_insert_y_mm = 0.0
        if decision.classification in {
            "triangular_left_tilted", "triangular_right_tilted"
        } and spacer_plan.spacer_required:
            guide_angle = decision.image_guide_angle_deg
            if guide_angle is None or not np.isfinite(guide_angle):
                raise RuntimeError("SP_ROT/y motion: invalid image guide angle")
            if spacer_command_angle_deg is None:
                raise RuntimeError("SP_ROT/y motion: original command angle missing")
            alpha_deg = 90.0 - float(guide_angle)
            if abs(alpha_deg) > MAX_REACH_ROLL_DEG:
                raise RuntimeError(f"SP_ROT/y motion: excessive tilt {alpha_deg:+.2f} deg")
            displacement_mm = TILTED_MOTION_BOOK_HEIGHT_MM * np.sin(np.deg2rad(alpha_deg))
            # Y移動の割合は config に集約。実世界右のみ -Y に固定。
            y_scale = (LEFT_TILTED_Y_TRAVEL_SCALE if decision.classification == "triangular_right_tilted"
                       else RIGHT_TILTED_Y_TRAVEL_SCALE)
            tilted_pre_insert_y_mm = float(
                -abs(y_scale * displacement_mm)
                if decision.classification == "triangular_left_tilted"
                else y_scale * displacement_mm
            )
            # 初期の小角度近似と同じ一定傾きでSP_ROTを増加させる。
            # 上限は本の傾きごとに変化し、90deg - abs(alpha_deg)/2とする。
            linear_gain = (
                    TILTED_MOTION_BOOK_HEIGHT_MM / SP_ROT_ASIN_DISPLACEMENT_MM
                    - SP_ROT_TILT_REDUCTION_FACTOR
            )
            if not np.isfinite(linear_gain) or linear_gain <= 0.0:
                raise RuntimeError(
                    "SP_ROT linear gain must be positive: "
                    f"H={TILTED_MOTION_BOOK_HEIGHT_MM}, "
                    f"D={SP_ROT_ASIN_DISPLACEMENT_MM}, "
                    f"factor={SP_ROT_TILT_REDUCTION_FACTOR}"
                )
            theta_unclamped_deg = linear_gain * abs(alpha_deg)
            theta_limit_deg = max(0.0, 90.0 - 0.5 * abs(alpha_deg))
            theta_deg = float(np.clip(theta_unclamped_deg, 0.0, theta_limit_deg))
            original_spacer_angle_deg = float(spacer_command_angle_deg)
            spacer_command_angle_deg = float(np.copysign(
                theta_deg, original_spacer_angle_deg
            ))
            print("\n[TILTED PRE-INSERT Y / SP_ROT]")
            print(f"classification={decision.classification}, alpha={alpha_deg:+.2f}deg")
            print(f"Y={y_scale:.1f}*H*sin(alpha)={tilted_pre_insert_y_mm:+.2f}mm")
            print(
                f"theta=clip((H/D-factor)*abs(alpha),0,90-abs(alpha)/2) "
                f"= clip({linear_gain:.3f}*{abs(alpha_deg):.2f},0,{theta_limit_deg:.2f}) "
                f"= {theta_deg:.2f}deg"
            )
            if theta_unclamped_deg > theta_limit_deg:
                print(f"[NOTICE] SP_ROT angle capped at {theta_limit_deg:.2f}deg (90-abs(alpha)/2)")
            print(f"signed SP_ROT={spacer_command_angle_deg:+.2f}deg")

        # 認識画像 final_space_target_point.png の点をそのまま使用
        # 分類ごとの左右境界への目標点変更は行わない
        motion_target_cam = np.asarray(
            first_target_cam,
            dtype=np.float64,
        ).reshape(3).copy()

        right_side_target_info = None
        left_boundary_target_info = None

        print("\n[STORAGE RAW RECOGNITION TARGET]")
        print("target method = raw recognition point")
        print(f"recognition camera XYZ [m] = {first_target_cam.tolist()}")
        print(f"motion camera XYZ [m] = {motion_target_cam.tolist()}")
        print("additional camera target shift = 0 mm")

        angle_deg = float(np.degrees(angle_rad))
        oblique_line = float(res.get("guide_edge_length_mm", 0.0))
        dy = -oblique_line * np.cos(angle_rad) / 2.0

        print("========== run_capture_and_pca result ==========")
        print(f"[RESULT] angle_rad = {angle_rad:.6f} rad")
        print(f"[RESULT] angle_deg = {angle_deg:.2f} deg")
        print(f"[RESULT] recognition_source = {recognition_source}")
        print(f"[RESULT] pair_indices = {res.get('pair_indices')}")
        print(f"[RESULT] line_p0 = {res.get('line_p0')}")
        print(f"[RESULT] line_p1 = {res.get('line_p1')}")
        print(f"[RESULT] guide_side = {res.get('guide_side')}")
        print(f"[RESULT] target pixel = {res.get('first_target_px_selected')}")
        print(f"[RESULT] depth_ref_m = {res.get('depth_ref_m')}")
        print(f"[RESULT] target 3D mode = {res.get('target_3d_mode')}")
        print(f"[RESULT] target camera XYZ [m] = {first_target_cam.tolist()}")
        print(f"[RESULT] target camera Z [m] = {float(first_target_cam[2])}")
        print("================================================")

        if (
                left_boundary_target_info is not None
                and decision.classification == "triangular_left_tilted"
        ):
            print("\n[RIGHT-TILTED REACH TARGET]")
            print("classification = triangular_left_tilted")
            print("image tilted side = left boundary")
            print("real-world tilted side = RIGHT")
            print("reach boundary = real-world LEFT")
            print("image boundary = right")
            print("target method = image-right selected-space boundary")
            print(
                "original target px = "
                f"{left_boundary_target_info['original_target_px']}"
            )
            print(
                "modified boundary target px = "
                f"{left_boundary_target_info['modified_target_px']}"
            )
            print(
                "selected mask row run = "
                f"{left_boundary_target_info['selected_row_run_xy']}, "
                "inside_mask="
                f"{left_boundary_target_info['target_inside_selected_space_mask']}"
            )
            print(
                "original target cam [m] = "
                f"{left_boundary_target_info['original_target_cam_m']}"
            )
            print(
                "modified target cam [m] = "
                f"{left_boundary_target_info['modified_target_cam_m']}"
            )
        elif (
                right_side_target_info is not None
                and decision.classification == "triangular_right_tilted"
        ):
            print("\n[LEFT-BOOK-TILTED STORAGE]")
            print(f"classification = {decision.classification}")
            print("image tilted side = right boundary")
            print("real-world tilted side = left book")
            print("target side = real-world right")
            print("target method = existing right-side target")
            print(
                "selected right-side target = image-left side of selected "
                "space (real-world right-book side)"
            )
            print(
                "original target px = "
                f"{right_side_target_info['original_target_px']}"
            )
            print(
                "modified target px = "
                f"{right_side_target_info['modified_target_px']}"
            )
            print(
                "selected mask row run = "
                f"{right_side_target_info['selected_row_run_xy']}, "
                f"inset={right_side_target_info['target_inset_px']} px, "
                "inside_mask="
                f"{right_side_target_info['target_inside_selected_space_mask']}"
            )
            print(
                "original target cam [m] = "
                f"{right_side_target_info['original_target_cam_m']}"
            )
            print(
                "modified target cam [m] = "
                f"{right_side_target_info['modified_target_cam_m']}"
            )
            print(
                "spacer command angle = "
                f"{spacer_command_angle_deg:+.2f} deg (absolute)"
            )
            print(f"xArm d_roll = {decision.xarm_d_roll_rad:+.6f} rad")
        first_target_cam_mm = 1000.0 * np.asarray(
            motion_target_cam,
            dtype=np.float64,
        ).reshape(3)
        first_target_robot_mm = cam_mm_to_robot_mm(
            coordinate_transform_arm,
            first_target_cam_mm,
        )
        surface_robot_xyz = np.asarray(
            first_target_robot_mm,
            dtype=np.float64,
        ).reshape(3).copy()
        print("[STORAGE 0911] surface_robot_xyz =", surface_robot_xyz)
        depth_plan = build_storage_0911_depth_plan(surface_robot_xyz)
        normal_reach_target_xyz = np.asarray(
            depth_plan["reach_target_xyz_mm"],
            dtype=np.float64,
        ).reshape(3)
        # 左右補正は認識画像で完了済み。ロボット座標で重ねて加算しない。
        print(f"[GAP REACH] target Y={normal_reach_target_xyz[1]:.3f} mm, extra Y=0 mm")
        reach_target_xyz = normal_reach_target_xyz.copy()
        tilted_reach_z_offset_mm: float | None = None
        if decision.classification in {
            "triangular_left_tilted",
            "triangular_right_tilted",
        }:
            reach_target_xyz, tilted_reach_z_offset_mm = (
                build_tilted_book_high_reach_target_robot(
                    normal_reach_target_xyz,
                )
            )
            print("\n[0911 TILTED HIGH REACH]")
            print(f"classification = {decision.classification}")
            print("normal reach target XYZ [mm] =", normal_reach_target_xyz)
            print(
                "high reach Z offset = "
                f"{tilted_reach_z_offset_mm:+.2f} mm"
            )
            print("high reach target XYZ [mm] =", reach_target_xyz)
        else:
            print(
                "[STORAGE 0911] normal-height reach retained for "
                f"classification={decision.classification}"
            )
        depth_plan["classification"] = decision.classification
        depth_plan["normal_reach_target_xyz_mm"] = (
            normal_reach_target_xyz.tolist()
        )
        depth_plan["reach_target_xyz_mm"] = reach_target_xyz.tolist()
        depth_plan["tilted_high_reach_offset_mm"] = (
            tilted_reach_z_offset_mm
        )
        motion_records: list[dict[str, Any]] = [
            {"type": "depth_plan", **depth_plan},
            _spacer_virtual_tcp_status_record(decision.classification),
        ]
        motion_log_path = (
                capture_cycle_root / "storage_0911_motion_log.json"
        )
        _save_storage_0911_motion_log(motion_log_path, motion_records)
        print(f"[STORAGE 0911] motion log = {motion_log_path}")

        if on_stage_update is not None:
            on_stage_update("SHELF_RECOGNITION_DONE")

        time.sleep(RECOGNITION_TO_REACH_WAIT_SEC)
        if AUTO_RUN:
            print("[AUTO RUN] recognition accepted -> proceed to reaching")
        else:
            try:
                input(
                    "Enter: execute upright reaching / "
                    "Ctrl+D: retract and return : "
                )
            except EOFError:
                print("[INFO] Ctrl+D detected before reaching")
                print(
                    "[STORAGE SPACER] no spacer motion was started; "
                    "skip unnecessary linear retraction"
                )
                try:
                    xarm7.moveJ_to_capture_right(asynchronous=False)
                except Exception as exc:
                    print("[WARN] moveJ_to_capture_right failed:", exc)
                return False

        print(
            f"xArm7 approaches the 0911 point derived from "
            f"{recognition_source}; left-book tilt RPY is applied during approach"
        )
        # Save the original RPY before applying the image-derived Roll in reaching.
        left_tilt_original_pose = None
        left_tilt_approach_rpy_offsets = (0.0, 0.0, 0.0)

        # Derive book tilt from the selected SAM3 image (vertical = 90 deg).
        roll_offset_rad = 0.0
        roll_offset_deg = 0.0
        if decision.classification in {
            "triangular_left_tilted", "triangular_right_tilted"
        }:
            guide_angle = decision.image_guide_angle_deg
            if guide_angle is None or not np.isfinite(guide_angle):
                raise RuntimeError("書籍の傾き角度を取得できません")
            # Positive xArm Roll tilts the book left; image angle increases rightward.
            roll_offset_deg = 90.0 - float(guide_angle)
            if abs(roll_offset_deg) > MAX_REACH_ROLL_DEG:
                raise RuntimeError(
                    f"Roll補正角度が大きすぎます: {roll_offset_deg:.2f} deg"
                )
            roll_offset_rad = float(np.deg2rad(roll_offset_deg))
            print(
                f"[TILTED ARM REACH] image angle={guide_angle:.2f} deg, "
                f"roll correction={roll_offset_deg:+.2f} deg"
            )

        # 実世界の左側の書籍が傾斜
        if (
                decision.classification == "triangular_right_tilted"
                and spacer_plan.spacer_required
        ):
            left_tilt_original_pose = np.asarray(
                xarm7.get_tcp_pose(is_radian=True),
                dtype=np.float64,
            ).reshape(6).copy()

            left_tilt_approach_rpy_offsets = tuple(np.deg2rad([
                roll_offset_deg,
                LEFT_BOOK_TILTED_REACH_PITCH_DEG,
                STORAGE_PRE_INSERT_YAW_DEG,
            ]))

        # 実世界の右側の書籍が傾斜
        elif (
                decision.classification == "triangular_left_tilted"
                and spacer_plan.spacer_required
        ):
            left_tilt_approach_rpy_offsets = tuple(np.deg2rad([
                0.0,
                LEFT_BOOK_TILTED_REACH_PITCH_DEG,
                0.0,
            ]))

        print(
            "[STORAGE REACH RPY] offsets [deg] =",
            np.rad2deg(left_tilt_approach_rpy_offsets).tolist(),
        )

        # Rotation is provided via rpy_offsets_rad, never apply it twice.
        ENABLE_TILTED_ARM_REACH = False

        # SP_LINは同期APIで位置到達を確認する。AUTO_RUNでは
        # 別スレッドで実行してxArmリーチングとの並行動作を維持する。
        spacer_required = spacer_plan.spacer_required
        if spacer_required:
            try:
                _shelf_trace = _ShelfTorqueLog(xarm7.host, capture_cycle_root)
            except Exception as exc:
                print(f"[J1-J7 LOG] unavailable: {exc!r}", flush=True)
        sp_lin_completed = False

        if on_stage_update is not None:
            on_stage_update("STORAGE_INSERT_STARTED")

        with ThreadPoolExecutor(max_workers=1) as executor:
            sp_lin_future = None
            if AUTO_RUN and spacer_required:
                if spacer_command_angle_deg is None:
                    raise RuntimeError("geometry-based spacer command is missing")
                print("[PARALLEL REACH/SP_LIN] synchronous extension in background")
                sp_lin_future = executor.submit(
                    hand_worker.expand_sp_lin_right_tilted,
                    asynchronous=False,
                )

            approach_pose = move_storage_0911_absolute_approach(
                xarm7=xarm7,
                reach_target_xyz=depth_plan["reach_target_xyz_mm"],
                roll_offset_rad=roll_offset_rad,
                apply_roll=ENABLE_TILTED_ARM_REACH,
                rpy_offsets_rad=left_tilt_approach_rpy_offsets,
                records=motion_records,
                log_path=motion_log_path,
                velocity=TCP_VEL_1,
                acceleration=TCP_ACC_1,
                backoff_mm=APPROACH_BACKOFF_MM,
            )

            if sp_lin_future is not None:
                result = sp_lin_future.result()

                if result is not True and result is not hand_worker:
                    raise RuntimeError(
                        f"SP_LIN expansion not confirmed: result={result}"
                    )
                sp_lin_completed = True
                print("[SP_LIN] target position reached")

        if left_tilt_original_pose is not None:
            expected_rpy = left_tilt_original_pose[3:6] + np.asarray(left_tilt_approach_rpy_offsets)
            actual_rpy = np.asarray(approach_pose, dtype=np.float64).reshape(6)[3:6]
            rpy_error = np.rad2deg(np.arctan2(
                np.sin(actual_rpy - expected_rpy), np.cos(actual_rpy - expected_rpy)
            ))
            print("[LEFT-BOOK REACH RPY] approach errors [deg] =", rpy_error.tolist())
            if np.any(np.abs(rpy_error) > TILTED_REACH_RPY_TOLERANCE_DEG):
                raise RuntimeError("left-book reach RPY not achieved; stop before forward motion")

        # Already at the final reach point; do not make a second +X 50 mm move.
        reach_pose = approach_pose

        if AUTO_RUN:
            print("[AUTO RUN] reaching completed -> proceed to spacer")
        else:
            try:
                input(
                    "After reaching: Enter: operate spacer and insert / "
                    "Ctrl+D: return : "
                )
            except EOFError:
                print("[INFO] Ctrl+D detected after reaching")
                try:
                    xarm7.moveJ_to_capture_right(asynchronous=False)
                except Exception as exc:
                    print("[WARN] moveJ_to_capture_right failed:", exc)
                return False

        j7_result = {}
        pre_insert_original_pose = None
        restore_roll_offset_deg = 0.0
        if spacer_required:
            if spacer_command_angle_deg is None:
                raise RuntimeError("geometry-based spacer command is missing")

            if not sp_lin_completed:
                # 手動モードも同期APIで目標位置到達を確認する。
                print("[SP_LIN] synchronous expansion after reach")
                result = hand_worker.expand_sp_lin_right_tilted(
                    asynchronous=False,
                )
                if result is not True and result is not hand_worker:
                    raise RuntimeError(
                        f"SP_LIN expansion not confirmed: result={result!r}"
                    )
                sp_lin_completed = True

            # 固定時間ではなく、同期APIの正常完了を回転開始条件とする。
            print("[SP_LIN] target reached -> proceed to SP_ROT")
            if _shelf_trace is not None:
                _shelf_trace.mark("PRE_ROTATION")

            print(
                "[STORAGE SPACER] correct tilted neighbor: "
                f"side={decision.tilted_side}, "
                f"angle={spacer_command_angle_deg:.2f} deg"
            )
            if decision.classification == "triangular_left_tilted":
                print(
                    "[STORAGE SIDE MAPPING] image-left tilted boundary = "
                    "real-world right tilted book"
                )
                if spacer_command_angle_deg is None:
                    raise RuntimeError("RIGHT tilted SP_ROT angle is missing")
                # Open positive SP_ROT and move -Y simultaneously, no step sync.
                # The right-book tilt plan uses A5 210 mm * sin(boundary tilt).
                geometry = spacer_plan.triangular_geometry
                support_plan = (
                    geometry.right_tilted_support_plan
                    if geometry is not None else None
                )
                if support_plan is None:
                    raise RuntimeError("RIGHT tilted support plan missing")
                y_travel_mm = float(tilted_pre_insert_y_mm)
                pre_insert_original_pose = np.asarray(
                    xarm7.get_tcp_pose(is_radian=True), dtype=np.float64,
                ).reshape(6).copy()
                restore_roll_offset_deg = _open_with_payload(
                    during_spacer_open,
                    torque_log=_shelf_trace,
                    hand_worker=hand_worker,
                    xarm7=xarm7,
                    classification=decision.classification,
                    spacer_command_angle_deg=float(spacer_command_angle_deg),
                    tilted_pre_insert_y_mm=y_travel_mm,
                    image_guide_angle_deg=float(decision.image_guide_angle_deg),
                    pre_insert_original_pose=pre_insert_original_pose,
                    motion_records=motion_records,
                    motion_log_path=motion_log_path,
                )
                # Keep SP_ROT open for insertion, like the LEFT-book case.
                # The existing common reset runs after insertion.
            elif decision.classification == "triangular_right_tilted":
                if left_tilt_original_pose is None:
                    raise RuntimeError("left-tilted original reach pose missing")
                pre_insert_original_pose = left_tilt_original_pose.copy()
                restore_roll_offset_deg = _open_with_payload(
                    during_spacer_open,
                    torque_log=_shelf_trace,
                    hand_worker=hand_worker,
                    xarm7=xarm7,
                    classification=decision.classification,
                    spacer_command_angle_deg=float(spacer_command_angle_deg),
                    tilted_pre_insert_y_mm=float(tilted_pre_insert_y_mm),
                    image_guide_angle_deg=float(decision.image_guide_angle_deg),
                    pre_insert_original_pose=pre_insert_original_pose,
                    motion_records=motion_records,
                    motion_log_path=motion_log_path,
                    spacer_plan=spacer_plan,
                    j7_result=j7_result,
                )
                if j7_result:
                    tilted_pre_insert_y_mm = j7_result["actual_dy_mm"]
            if _shelf_trace is not None:
                _shelf_trace.mark("PRE_INSERT")
            print(
                "[STORAGE SPACER] SP_LIN stays extended during insertion; "
                "SP_ROT remains deployed during insertion"
                if spacer_rotation_reset else
                "[STORAGE SPACER] SP_LIN/SP_ROT remain deployed during insertion"
            )
        else:
            print(
                "[STORAGE SPACER] opening is sufficient: skip spacer "
                "expansion/rotation; rotate_spacer(0) is not called"
            )

        if decision.classification == "triangular_right_tilted":
            if ENABLE_XARM_LATERAL_CORRECTION:
                lateral_start_pose = np.asarray(
                    xarm7.get_tcp_pose(is_radian=True),
                    dtype=np.float64,
                ).reshape(6)
                lateral_target_pose = lateral_start_pose.copy()
                lateral_target_pose[1] += LEFT_BOOK_LATERAL_SHIFT_MM
                print("\n[LEFT-BOOK-TILTED LATERAL PUSH]")
                print("real-world direction = left")
                print(
                    "robot-base delta = "
                    f"dX=+0.00 mm, dY={LEFT_BOOK_LATERAL_SHIFT_MM:+.2f} mm, "
                    "dZ=+0.00 mm, dRoll=dPitch=dYaw=0"
                )
                print("start pose =", lateral_start_pose.tolist())
                print("target pose =", lateral_target_pose.tolist())
                lateral_ret = xarm7.moveL_y_offset(
                    y_offset=LEFT_BOOK_LATERAL_SHIFT_MM,
                    velocity=TCP_VEL_2,
                    acceleration=TCP_ACC_2,
                    asynchronous=False,
                )
                print(
                    "[LEFT-BOOK-TILTED LATERAL PUSH] MoveL ret =",
                    lateral_ret,
                )
                if lateral_ret != 0:
                    raise RuntimeError(
                        f"left-book lateral push failed: ret={lateral_ret}"
                    )
                lateral_after_pose = np.asarray(
                    xarm7.get_tcp_pose(is_radian=True),
                    dtype=np.float64,
                ).reshape(6)
                lateral_position_error_mm = (
                        lateral_after_pose[:3] - lateral_target_pose[:3]
                )
                lateral_position_error_norm_mm = float(
                    np.linalg.norm(lateral_position_error_mm)
                )
                print("after pose =", lateral_after_pose.tolist())
                print(
                    "position error [mm] = "
                    f"{lateral_position_error_mm.tolist()}, "
                    f"norm={lateral_position_error_norm_mm:.3f}"
                )
                lateral_xarm_state = xarm7.get_state()
                lateral_xarm_error = int(xarm7.arm.error_code)
                lateral_xarm_warn = int(xarm7.arm.warn_code)
                print(
                    "[LEFT-BOOK-TILTED LATERAL PUSH] xArm check: "
                    f"state={lateral_xarm_state}, "
                    f"error={lateral_xarm_error}, warn={lateral_xarm_warn}"
                )
                if (
                        lateral_xarm_state in (4, 5)
                        or lateral_xarm_error != 0
                ):
                    raise RuntimeError(
                        "xArm abnormal after left-book lateral push: "
                        f"state={lateral_xarm_state}, "
                        f"error={lateral_xarm_error}, "
                        f"warn={lateral_xarm_warn}"
                    )
            else:
                print(
                    "[STORAGE SPACER ANGLE EXPERIMENT] xArm +Y 5 mm "
                    "lateral correction disabled; start +55 mm insertion"
                )

        # 実世界の右側書籍が傾斜する場合は、SP_ROT/−Yと同時に
        # Yaw +6度を実行済み。ここで二度目のYawは絶対に加えない。
        # pre_insert_original_pose は開く直前に保存した元のYawを保持する。
        if spacer_required and decision.classification == "triangular_left_tilted":
            if pre_insert_original_pose is None:
                raise RuntimeError("RIGHT tilted original Yaw pose was not saved")
            current_yaw_pose = np.asarray(
                xarm7.get_tcp_pose(is_radian=True), dtype=np.float64,
            ).reshape(6)
            yaw_opened_deg = np.degrees(np.arctan2(
                np.sin(current_yaw_pose[5] - pre_insert_original_pose[5]),
                np.cos(current_yaw_pose[5] - pre_insert_original_pose[5]),
            ))
            expected_yaw_deg = -STORAGE_PRE_INSERT_YAW_DEG
            print("[RIGHT-TILTED PRE-INSERT] additional Yaw = 0 deg")
            print(f"[RIGHT-TILTED PRE-INSERT] already rotated Yaw = {yaw_opened_deg:+.3f} deg")
            if abs(yaw_opened_deg - expected_yaw_deg) > STORAGE_INSERT_YAW_TOLERANCE_DEG:
                raise RuntimeError(
                    "RIGHT tilted Yaw mismatch before insertion: "
                    f"actual={yaw_opened_deg:+.3f} deg, "
                    f"expected={expected_yaw_deg:+.3f} deg"
                )

        # 実世界の左側書籍が傾斜する場合
        elif spacer_required and decision.classification == "triangular_right_tilted":
            # Roll was set to base-|alpha|/2 during the parallel SP_ROT+Y MoveL.
            if pre_insert_original_pose is None:
                raise RuntimeError("left-tilted original reach pose missing")
            actual_tilted_pose = np.asarray(
                xarm7.get_tcp_pose(is_radian=True), dtype=np.float64,
            ).reshape(6)
            target_rpy = np.asarray([
                float(pre_insert_original_pose[3])
                - np.deg2rad(restore_roll_offset_deg),
                float(pre_insert_original_pose[4])
                + np.deg2rad(LEFT_BOOK_TILTED_REACH_PITCH_DEG),
                float(pre_insert_original_pose[5]),
            ], dtype=np.float64)
            if j7_result:
                # Validate against the planned pose at the measured fraction.
                # The existing first insertion interpolates to the original
                # Roll/Yaw goals while moving +X and restoring part of Y.
                _j7_verify_stopped_pose(actual_tilted_pose, j7_result["expected_pose"])
                target_rpy = np.asarray(j7_result["expected_pose"][3:], dtype=float)
            orientation_error_deg = np.rad2deg(np.arctan2(
                np.sin(actual_tilted_pose[3:6] - target_rpy),
                np.cos(actual_tilted_pose[3:6] - target_rpy),
            ))
            print("[LEFT-BOOK PRE-INSERT] partial pose" if j7_result else
                  "[LEFT-BOOK PRE-INSERT] Y+Roll+Yaw completed during SP_ROT")
            print("[LEFT-BOOK PRE-INSERT] orientation errors [deg] =", orientation_error_deg.tolist())
            if abs(orientation_error_deg[0]) > 0.3 or abs(orientation_error_deg[1]) > 0.3 or abs(
                    orientation_error_deg[2]) > STORAGE_INSERT_YAW_TOLERANCE_DEG:
                raise RuntimeError("left-tilted RPY does not match reaching target; abort insertion")
        spacer_insert_velocity = (
            TILTED_SPACER_INSERT_VELOCITY_MM_S
            if decision.classification == "triangular_right_tilted"
            else TCP_VEL_2
        )
        spacer_insert_acceleration = (
            TILTED_SPACER_INSERT_ACCELERATION_MM_S2
            if decision.classification == "triangular_right_tilted"
            else TCP_ACC_2
        )

        # Slow trial only for the first shelf insertion following left-book opening.
        # Never increase an already lower local setting. Reverse delay is unchanged.
        if spacer_required and decision.classification == "triangular_right_tilted":
            spacer_insert_velocity = min(float(spacer_insert_velocity), 15.0)
            spacer_insert_acceleration = min(float(spacer_insert_acceleration), 7.5)
            print(f"[SHELF FIRST INSERT] v={spacer_insert_velocity:.2f} mm/s "
                  f"a={spacer_insert_acceleration:.2f} mm/s^2 reverse_delay=0s", flush=True)

        # RIGHT tilt: restore only Yaw. Roll is kept unchanged throughout.
        # LEFT tilt: Roll and Yaw both reached their targets during opening,
        # so skip the formerly sequential RPY restoration entirely.
        if spacer_required and decision.classification == "triangular_left_tilted":
            restored_roll_offset_deg = restore_tilted_pre_insert_rpy(
                xarm7=xarm7,
                classification=decision.classification,
                spacer_required=spacer_required,
                image_guide_angle_deg=float(decision.image_guide_angle_deg),
                pre_insert_original_pose=pre_insert_original_pose,
                motion_records=motion_records,
                motion_log_path=motion_log_path,
            )
            if abs(restored_roll_offset_deg - restore_roll_offset_deg) > 1e-6:
                raise RuntimeError("parallel Roll offset and Yaw restore offset disagree")

        # 嶋崎改良 開始：Y復帰量を1回目挿入と最後の押し込みに配分
        # 傾斜方向の判定、元の復帰量の符号、その他の移動量は維持する。
        first_insert_y_restore_mm = 0.0
        remaining_tilted_pre_insert_y_mm = float(tilted_pre_insert_y_mm)
        if spacer_required and decision.classification == "triangular_right_tilted":
            ratio = float(LEFT_TILTED_FIRST_Y_RESTORE_RATIO)
            if not (np.isfinite(ratio) and 0.0 <= ratio <= 1.0):
                raise ValueError(f"Invalid first insertion Y restore ratio: {ratio}")
            if not np.isfinite(remaining_tilted_pre_insert_y_mm):
                raise RuntimeError("nonfinite tilted pre-insert Y offset")
            first_insert_y_restore_mm = -remaining_tilted_pre_insert_y_mm * ratio
            remaining_tilted_pre_insert_y_mm += first_insert_y_restore_mm
            print(
                "[Y RESTORE SPLIT] "
                f"ratio={ratio:.2f}, "
                f"first={first_insert_y_restore_mm:+.3f} mm, "
                f"final={-remaining_tilted_pre_insert_y_mm:+.3f} mm, "
                f"total={-float(tilted_pre_insert_y_mm):+.3f} mm"
            )
        # 嶋崎改良 終了

        if j7_result:
            assert_xarm_normal(xarm7)
            if (xarm7.get_state() != 2 or xarm7.arm.mode != 0
                    or xarm7.get_err_warn() != (0, 0)):
                raise RuntimeError("Arm not ready for insertion after J7 cutoff")
            _j7_verify_stopped_pose(xarm7.get_tcp_pose(is_radian=True),
                                    j7_result["expected_pose"])
            print("[J7 NEXT] first insertion, dY return mm =", first_insert_y_restore_mm)
        # Same dispatch event for both commands, without a timed delay on this side.
        reverse_now = spacer_required and decision.classification == "triangular_right_tilted"
        if reverse_now:
            from storage.motion import MAX_SP_ROT_OVERSHOOT_DEG
            reverse_angle = float(SPACER_RESET_OVERSHOOT_DEG)
            if not (math.isfinite(reverse_angle) and 0 < reverse_angle <= MAX_SP_ROT_OVERSHOOT_DEG):
                raise ValueError(f"Invalid reverse angle: {reverse_angle}")

        def _reverse_on_insert(*, hand_worker, insertion_command_started,
                               insertion_reverse_cancel, insertion_reverse_done,
                               insertion_reverse_errors):
            try:
                insertion_command_started.wait()
                if insertion_reverse_cancel.is_set():
                    return
                api = xarm7.arm
                if not api.connected or api.error_code or api.state in (3, 4, 5):
                    raise RuntimeError("SP_ROT reverse blocked: xArm unavailable")
                if insertion_reverse_cancel.is_set():
                    return
                if _shelf_trace is not None and _shelf_trace.origin is not None:
                    _shelf_trace.events.put((time.monotonic(), "SP_ROT_REVERSE_REQUEST"))
                if hand_worker.rotate_spacer(-reverse_angle) is False:
                    raise RuntimeError("SP_ROT reverse failed")
                print("[INSERT +0s] SP_ROT reverse complete", flush=True)
            except Exception as exc:
                insertion_reverse_errors.append(exc)
            finally:
                insertion_reverse_done.set()

        insertion_command_started = threading.Event()

        def _joint_log_insert_start():
            if _shelf_trace is not None:
                _shelf_trace.mark("FIRST_INSERT_START")
            insertion_command_started.set()

        insertion_reverse_cancel = threading.Event()
        insertion_reverse_done = threading.Event()
        insertion_reverse_errors: list[Exception] = []
        insertion_reverse_thread = None

        if spacer_required:
            insertion_reverse_thread = threading.Thread(
                target=_reverse_on_insert if reverse_now else reverse_sp_rot_one_second_after_insert,
                kwargs=dict(
                    hand_worker=hand_worker,
                    insertion_command_started=insertion_command_started,
                    insertion_reverse_cancel=insertion_reverse_cancel,
                    insertion_reverse_done=insertion_reverse_done,
                    insertion_reverse_errors=insertion_reverse_errors,
                ),
                name="storage_sp_rot_reverse_now" if reverse_now else "storage_sp_rot_reverse_after_1s",
                daemon=False,
            )
            insertion_reverse_thread.start()

        try:
            if pre_insert_original_pose is not None:
                spacer_insert_pose = execute_storage_first_insert(
                    xarm7=xarm7,
                    classification=decision.classification,
                    spacer_required=spacer_required,
                    pre_insert_original_pose=pre_insert_original_pose,
                    restore_roll_offset_deg=restore_roll_offset_deg,
                    tilted_reach_z_offset_mm=tilted_reach_z_offset_mm,
                    normal_reach_target_xyz=normal_reach_target_xyz,
                    reach_target_xyz=reach_target_xyz,
                    spacer_insert_velocity=spacer_insert_velocity,
                    spacer_insert_acceleration=spacer_insert_acceleration,
                    motion_records=motion_records,
                    motion_log_path=motion_log_path,
                    on_start=_joint_log_insert_start,
                    first_insert_y_restore_mm=first_insert_y_restore_mm,  # 嶋崎改良
                )
            else:
                if spacer_required:
                    _joint_log_insert_start()
                spacer_insert_pose = move_storage_0911_relative_x(
                    xarm7=xarm7,
                    distance_mm=INSERT_WITH_SPACER_MM,
                    label="0911 SPACER INSERT",
                    records=motion_records,
                    log_path=motion_log_path,
                    velocity=spacer_insert_velocity,
                    acceleration=spacer_insert_acceleration,
                )

            if _shelf_trace is not None:
                _shelf_trace.finish("FIRST_INSERT_DONE")
        except BaseException:
            insertion_reverse_cancel.set()
            if _shelf_trace is not None:
                _shelf_trace.finish("FIRST_INSERT_ERROR")
            insertion_command_started.set()  # release thread if insertion never began
            if insertion_reverse_thread is not None:
                insertion_reverse_thread.join()
            raise

        # 傾斜時のZ下降は上の挿入MoveLに統合済み。後続の到達位置検証との互換性を維持。
        tilted_lower_pose: np.ndarray | None = (
            spacer_insert_pose.copy()
            if decision.classification in {
                "triangular_left_tilted", "triangular_right_tilted"
            }
            else None
        )

        # Final push and release-height lowering use ONE Cartesian motion.
        # Do not issue an additional Z move after this function.
        if spacer_required:
            print("\n[STORAGE SPACER TIMING]")
            print(
                "rotation reset advance = "
                f"{SPACER_ROTATION_RESET_ADVANCE_SEC:.3f} sec"
            )
            print(
                "reset wait = "
                f"{SPACER_ROTATION_RESET_BASE_WAIT_SEC:.3f} -> "
                f"{SPACER_ROTATION_RESET_WAIT_SEC:.3f} sec"
            )
            if spacer_rotation_reset:
                raise RuntimeError(
                    "SP_ROT is already reset before parallel reset/retract/insertion"
                )
            # SP_ROT +90 -> -15 (reverse past home) -> SP_LIN BACK starts
            # -> 1s after confirmed background start, SP_ROT returns to 0.
            # The xArm final push retains its existing 2s delay after -15.
            print("\n[STORAGE SPACER OVERSHOOT -> RETRACT || FINAL PUSH]")
            print("contract_sp_lin_1 used = False")
            print(f"SP_LIN BACK timeout = {ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC:.1f} sec")
            mechanism_errors: list[Exception] = []
            mechanism_status: dict[str, bool] = {
                "rotation_overtravel": False,
                "rotation_reset": False,
                "linear_retracted": False,
                "linear_command_sent": False,
            }
            start_gate = threading.Event()
            rotation_overtravel_done = threading.Event()
            rotation_home_done = threading.Event()

            mechanism_thread = threading.Thread(
                target=reset_then_retract_during_final_push,
                kwargs=dict(
                    hand_worker=hand_worker, start_gate=start_gate,
                    insertion_reverse_done=insertion_reverse_done,
                    insertion_reverse_errors=insertion_reverse_errors,
                    insertion_reverse_cancel=insertion_reverse_cancel,
                    mechanism_status=mechanism_status,
                    mechanism_errors=mechanism_errors,
                    rotation_overtravel_done=rotation_overtravel_done,
                    rotation_home_done=rotation_home_done,
                ),
                name="storage_parallel_reset_retract",
                daemon=False,
            )
            mechanism_thread.start()
            final_push_error: BaseException | None = None
            final_tcp_pose: np.ndarray | None = None
            try:
                start_gate.set()

                # SP_ROTの逆回転が完了するまで待機
                if not rotation_overtravel_done.wait(timeout=ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC):
                    raise RuntimeError("SP_ROT -15 deg timeout")

                if mechanism_errors:
                    raise RuntimeError(f"SP_ROT reverse failed: {mechanism_errors[0]!r}")

                if not mechanism_status["rotation_overtravel"]:
                    raise RuntimeError("SP_ROT -15 deg not confirmed")

                print("[FINAL PUSH] SP_ROT -15 deg complete -> wait 2 seconds")

                if mechanism_errors:
                    raise RuntimeError(f"SP_LIN command failed: {mechanism_errors[0]!r}")

                print("[FINAL PUSH] starting combined +X / -Z move")

                final_tcp_pose = execute_storage_final_push_with_z_lowering(
                    xarm7=xarm7, classification=decision.classification,
                    spacer_required=spacer_required,
                    pre_insert_original_pose=pre_insert_original_pose,
                    motion_records=motion_records, motion_log_path=motion_log_path,
                    tilted_pre_insert_y_mm=remaining_tilted_pre_insert_y_mm,  # 嶋崎改良：未復帰分
                )
            except BaseException as exc:
                final_push_error = exc
            finally:
                # On xArm failure, wait for the already-running DXL worker to
                # finish before propagating the error; never release the book.
                if final_push_error is not None:
                    mechanism_thread.join()

            if final_push_error is not None:
                raise RuntimeError(
                    "xArm final push failed during SP_ROT reset/retraction: "
                    f"{final_push_error!r}"
                ) from final_push_error

            # SP_ROTのゼロ復帰を確認
            # SP_LINの収縮完了はZ下降後に確認する
            if not rotation_home_done.wait(
                    timeout=ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC
            ):
                raise RuntimeError("Timed out waiting for SP_ROT zero restoration")

            spacer_rotation_reset = mechanism_status["rotation_reset"]
            if mechanism_errors:
                raise RuntimeError(
                    "SP_ROT reset or SP_LIN retraction failed during final push: "
                    f"{mechanism_errors[0]!r}; xArm_result={final_push_error!r}"
                ) from mechanism_errors[0]
            if not spacer_rotation_reset:
                raise RuntimeError("SP_ROT reset failed; prohibit book release")
            print("[PARALLEL RELEASE] Final push completed; "
                  "SP_LIN retraction may still be in progress")
            if final_tcp_pose is None:
                raise RuntimeError("xArm final TCP pose missing after parallel operation")
        else:
            time.sleep(SPACER_ROTATION_RESET_BASE_WAIT_SEC)
            print(
                "[STORAGE SPACER] no-spacer classification: "
                "skip reset_rot and SP_LIN retraction"
            )
            final_tcp_pose = execute_storage_final_push_with_z_lowering(
                xarm7=xarm7, classification=decision.classification,
                spacer_required=spacer_required,
                pre_insert_original_pose=pre_insert_original_pose,
                motion_records=motion_records, motion_log_path=motion_log_path,
                tilted_pre_insert_y_mm=remaining_tilted_pre_insert_y_mm,  # 嶋崎改良：未復帰分
            )

        # SDK ret=0 is NOT enough: prior C31 runs reported very short X
        # displacement with large unintended Y/Z motion. Fail closed before
        # gripper release whenever the actual final pose misses the target.
        intended_final_xyz = np.asarray(spacer_insert_pose[:3], dtype=float).copy()
        if tilted_lower_pose is not None:
            intended_final_xyz = np.asarray(tilted_lower_pose[:3], dtype=float).copy()
        intended_final_xyz[0] += float(FINAL_BOOK_PUSH_MM)
        if spacer_required and decision.classification == "triangular_right_tilted":
            # 嶋崎改良：最後の押し込みで指令した未復帰分のみを検証
            intended_final_xyz[1] -= float(remaining_tilted_pre_insert_y_mm)
        intended_final_xyz[2] -= float(STORAGE_RELEASE_LOWER_Z_MM)
        final_xyz_error = intended_final_xyz - final_tcp_pose[:3]
        final_state = xarm7.get_state()
        final_error = int(xarm7.arm.error_code)
        print("[0911 FINAL PUSH] target XYZ =", intended_final_xyz.tolist())
        print("[0911 FINAL PUSH] actual XYZ =", final_tcp_pose[:3].tolist())
        print("[0911 FINAL PUSH] XYZ error [mm] =", final_xyz_error.tolist())
        print(f"[0911 FINAL PUSH] xArm state={final_state}, error={final_error}")
        if final_state in (4, 5) or final_error != 0:
            raise RuntimeError(
                "xArm abnormal after final push: "
                f"state={final_state}, error={final_error}"
            )
        if np.any(np.abs(final_xyz_error) > STORAGE_INSERT_XYZ_TOLERANCE_MM):
            raise RuntimeError(
                "FINAL PUSH target not reached; prohibit book release: "
                f"XYZ error [mm]={final_xyz_error.tolist()}"
            )
        actual_book_rear_x = final_tcp_pose[0] + TCP_TO_BOOK_REAR_MM
        actual_insertion_depth = actual_book_rear_x - surface_robot_xyz[0]
        print("\n[STORAGE 0911 ACTUAL DEPTH]")
        print(
            "final actual TCP XYZ = "
            f"[{final_tcp_pose[0]:.3f}, {final_tcp_pose[1]:.3f}, "
            f"{final_tcp_pose[2]:.3f}] mm"
        )
        print(f"actual book rear X = {actual_book_rear_x:.3f} mm")
        print(
            "actual insertion depth = "
            f"{actual_insertion_depth:.3f} mm"
        )
        motion_records.append(
            {
                "type": "actual_depth_summary",
                "approach_actual_tcp_pose_mm_rad": approach_pose.tolist(),
                "reach_actual_tcp_pose_mm_rad": reach_pose.tolist(),
                "spacer_insert_actual_tcp_pose_mm_rad": (
                    spacer_insert_pose.tolist()
                ),
                "tilted_lower_actual_tcp_pose_mm_rad": (
                    None
                    if tilted_lower_pose is None
                    else tilted_lower_pose.tolist()
                ),
                "final_actual_tcp_pose_mm_rad": final_tcp_pose.tolist(),
                "actual_book_rear_x_mm": float(actual_book_rear_x),
                "actual_insertion_depth_mm": float(actual_insertion_depth),
            }
        )
        _save_storage_0911_motion_log(motion_log_path, motion_records)

        # Z lowering was completed as part of the final XZ MoveL above.
        # Final-pose XYZ tolerance and xArm state were checked before release.
        print("\n[STORAGE RELEASE] final XZ combined move verified; "
              "no separate Z lowering command")

        # バックグラウンド開始要求が終了したことだけ確認する
        if spacer_required:
            mechanism_thread.join()

            if mechanism_errors:
                raise RuntimeError(
                    "SP_LIN background start failed: "
                    f"{mechanism_errors[0]!r}"
                )

            if not mechanism_status["linear_command_sent"]:
                raise RuntimeError("SP_LIN start was not confirmed")

            status = hand_worker.sp_lin_task_status()
            if status["failed"]:
                raise RuntimeError(
                    f"SP_LIN background error: {status['error']}"
                )

            print("[PARALLEL] SP_LIN may still be retracting")

        print("[STORAGE RELEASE] combined XZ final position confirmed -> opening gripper")
        # Existing worker IPC command; HandBook_Storage delegates it to partial release.
        gripper_ok = hand_worker.open_for_storage_release()
        if gripper_ok is not True:
            raise RuntimeError(
                f"gripper release failed after Z lowering: result={gripper_ok!r}"
            )
        print("[STORAGE RELEASE] gripper released")
        if on_stage_update is not None:
            on_stage_update("STORAGE_INSERT_DONE")
            on_stage_update("RETURN_HOME")

        ret = move_storage_post_release(
            xarm7=xarm7,
            retreat_x_mm=STORAGE_POST_RELEASE_RETREAT_X_MM,
            lower_z_mm=STORAGE_POST_RELEASE_LOWER_Z_MM,
            velocity=TCP_VEL_1,
            acceleration=TCP_ACC_1,
        )

        print("[DEBUG] move_storage_post_release ret =", ret)
        if ret != 0:
            raise RuntimeError(
                f"post-storage retreat failed: ret={ret}"
            )

        ret = xarm7.moveJ_to_capture_right(asynchronous=False)
        print("[DEBUG] moveJ_to_capture_right ret =", ret)
        if ret != 0:
            raise RuntimeError(
                f"capture-side return failed at cycle end: ret={ret}"
            )

        # 撮影姿勢への復帰完了後、SP_LIN収縮完了を待たずにグリッパを閉じる
        if spacer_required:
            status = hand_worker.sp_lin_task_status()
            if status["failed"]:
                raise RuntimeError(
                    f"SP_LIN background failed: {status['error']}"
                )

        print("[PARALLEL] Capture pose reached -> closing gripper")
        hand_worker.grasp()
        print("[PARALLEL] Gripper close command completed")

        # 初期姿勢復帰中もSP_LINの異常・タイムアウトを監視する。
        spacer_deadline = time.monotonic() + SP_LIN_TASK_COMPLETION_TIMEOUT_SEC

        def check_spacer_safety():
            if not spacer_required:
                return True
            status = hand_worker.sp_lin_task_status()
            if status["failed"]:
                raise RuntimeError(
                    f"SP_LIN background failed: {status['error']}"
                )
            if status["running"] is False:
                if status["completed"] is not True:
                    raise RuntimeError(
                        f"SP_LIN completion not confirmed: {status}"
                    )
                if status.get("thread_alive") is False:
                    return True
            if time.monotonic() >= spacer_deadline:
                raise TimeoutError("SP_LIN background completion timeout")
            return False

        # 統合実行時は撮影姿勢へ復帰後、収縮を待たず初期姿勢へ戻る。
        check_spacer_safety()
        if on_capture_return is not None:
            print("[PARALLEL] Start return to initial pose")
            on_capture_return(check_spacer_safety)

        # 次サイクルへ進む前には収縮完了を必ず確認する。
        if spacer_required:
            print("[SP_LIN] waiting for background completion")
            while not check_spacer_safety():
                time.sleep(SP_LIN_TASK_POLL_INTERVAL_SEC)
            print("[SP_LIN] background task completed")

        print(
            "\n"
            "==================================================\n"
            f" STORAGE CYCLE {cycle_index} COMPLETED\n"
            "=================================================="
        )
        print("[STORAGE] 1シーケンス完了")
        return True

    except BaseException:
        if _shelf_trace is not None:
            _shelf_trace.finish("CYCLE_ERROR")
        # Do not convert Ctrl+C or runtime/hardware failures into a next-cycle
        # request.  The process-level handler in main performs the established
        # emergency stop and one-time cleanup.
        raise
    finally:
        if _shelf_trace is not None:
            _shelf_trace.finish("CYCLE_END")



def store_held_book(
        *, hand_worker: Any, xarm7: Any, book_width_mm: float,
        destination_side: str, capture_root: str | Path,
        cycle_index: int = 1,
        on_capture_return=None,
        camera_session: Any = None,
        sweep_center_pose=None,
        sweep_mm: float = 70.0,
        on_stage_update=None,
        during_spacer_open=None,
) -> bool:
    """Use existing hardware; caller must confirm shelf height and capture pose.

    Use the measured book thickness for planning; other geometry remains fixed.
    Never open the gripper to re-grasp at entry.
    """
    from detection.pro_handbook.sam_py_demo.modules.realsense_persistent_session import (
        RealSensePersistentSession,
    )
    if destination_side != "right":
        raise RuntimeError("Storage motion is only validated for the right shelf")
    width = float(book_width_mm)
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("Invalid storage book width")
    root = Path(capture_root) / f"shelf_storage_{time.time_ns()}"
    root.mkdir(parents=True, exist_ok=False)
    if camera_session is None:
        camera_session = RealSensePersistentSession(width=1280, height=720, fps=IMAGE_MERGE_CAMERA_FPS)
    try:
        # Full per-trial log is captured by storage.launch.py.
        full_log = os.environ.get("BOOK_STORAGE_FULL_LOG") == "1"
        log_context = (nullcontext(None) if full_log else
                       (root / STORAGE_TERMINAL_LOG_FILENAME).open("x", encoding="utf-8", buffering=1))
        with log_context as logfile:
            with (nullcontext() if logfile is None else redirect_stdout(Tee(sys.stdout, logfile))), (nullcontext() if logfile is None else redirect_stderr(Tee(sys.stderr, logfile))):
                try:
                    return run_one_storage_cycle(
                        hand_worker=hand_worker, xarm7=xarm7,
                        cycle_index=cycle_index, capture_cycle_root=root,
                        camera_session=camera_session, already_holding_book=True,
                        book_width_mm=width,
                        on_capture_return=on_capture_return,
                        sweep_center_pose=sweep_center_pose, sweep_mm=sweep_mm,
                        on_stage_update=on_stage_update,
                        during_spacer_open=during_spacer_open,
                    )
                except BaseException:
                    traceback.print_exc()
                    raise
    except BaseException:
        try:
            hand_worker.emergency_stop_sp_lin()
        except Exception as exc:
            print(f"[DANGER] SP_LIN STOP NOT VERIFIED: {exc}")
        raise  # integrated caller handles xArm/lift emergency stop
    finally:
        if camera_session.is_started:
            camera_session.stop()


def main() -> None:
    print(f"[STORAGE TARGET 3D MODE] {STORAGE_TARGET_3D_MODE}")

    # Pure validation precedes worker/client construction so an accidentally
    # enabled but uncalibrated virtual TCP cannot even connect to hardware.
    validate_spacer_virtual_tcp_runtime_configuration()

    # Lazy imports keep pure classification importable without starting or
    # requiring any hardware connection.
    from Dynamixel_win_pro_hand_book.dynamixel_worker_client import (
        DynamixelWorkerClient,
    )
    from xarm7.control.xarm7 import XArm7
    from detection.pro_handbook.sam_py_demo.modules.realsense_persistent_session import (
        RealSensePersistentSession,
    )
    import rclpy

    hand_worker = None
    xarm7 = None
    node = None
    camera_session = None

    run_retrieval_after_cycle = False

    try:
        print("start upright storage loop")
        camera_session = RealSensePersistentSession(
            width=1280,
            height=720,
            fps=IMAGE_MERGE_CAMERA_FPS,
        )
        print("[DXL] starting Dynamixel worker")
        hand_worker = DynamixelWorkerClient()
        print("[DXL] worker initialized")

        rclpy.init()
        node = rclpy.create_node("upright_storage_node")
        xarm7 = XArm7(node=node, host=XARM_HOST)
        print(
            "[AUTO RUN] interactive confirmation = "
            f"{'disabled' if AUTO_RUN else 'enabled'}"
        )
        print(
            "[AUTO RUN] recognition GUI = "
            f"{'disabled' if AUTO_RUN else 'enabled'}"
        )

        cycle_index = 1

        while True:
            # 1冊ごとに保存先フォルダを生成
            capture_cycle_name = (
                f"cycle_{cycle_index:04d}_"
                f"{time.strftime('%Y%m%d_%H%M%S')}_"
                f"{time.time_ns()}"
            )

            capture_cycle_root = STORAGE_CAPTURE_ROOT / capture_cycle_name

            # 存在する場合は上書きせず停止
            capture_cycle_root.mkdir(
                parents=True,
                exist_ok=False,
            )

            log_path = (
                    capture_cycle_root
                    / STORAGE_TERMINAL_LOG_FILENAME
            )

            # ターミナル表示とTXT保存を同時に実行
            with open(log_path, "x", encoding="utf-8", buffering=1) as logfile:
                tee_out = Tee(sys.stdout, logfile)
                tee_err = Tee(sys.stderr, logfile)

                with redirect_stdout(tee_out), redirect_stderr(tee_err):
                    print(f"[STORAGE LOG] {log_path}")

                    try:
                        continue_running = run_one_storage_cycle(
                            hand_worker=hand_worker,
                            xarm7=xarm7,
                            cycle_index=cycle_index,
                            capture_cycle_root=capture_cycle_root,
                            camera_session=camera_session,
                        )
                    except BaseException:
                        # 失敗・Ctrl+C時の例外情報もTXTに残す
                        traceback.print_exc()
                        try:
                            camera_session.stop()
                        except Exception as stop_exc:
                            print(
                                "[WARN] persistent RealSense stop failed: ",
                                stop_exc,
                            )
                        raise

            if not continue_running:
                print(
                    "[STORAGE LOOP] user-requested normal exit after "
                    f"cycle {cycle_index}"
                )
                break
            print(
                f"[STORAGE] cycle {cycle_index} completed"
                " -> PWM homing completed; Retrieval disabled"
            )
            run_retrieval_after_cycle = True
            break

    except KeyboardInterrupt:
        print("\nCtrl+C detected")
        if hand_worker is not None:
            try:
                hand_worker.emergency_stop_sp_lin()
                print("[EMERGENCY] SP_LIN Torque Enable=0 verified")
            except Exception as stop_exc:
                print(f"[DANGER] SP_LIN STOP NOT VERIFIED: {stop_exc}")
        try:
            if xarm7 is not None:
                xarm7.emergency_stop()
        except Exception as exc:
            print("[WARN] xArm emergency_stop failed:", exc)
        print("storage sequence interrupted")

    except Exception as exc:
        print(
            "[STORAGE ABORT] "
            f"{type(exc).__name__}: {exc}"
        )
        if hand_worker is not None:
            try:
                hand_worker.emergency_stop_sp_lin()
                print("[EMERGENCY] SP_LIN Torque Enable=0 verified")
            except Exception as stop_exc:
                print(f"[DANGER] SP_LIN STOP NOT VERIFIED: {stop_exc}")
        try:
            if xarm7 is not None:
                xarm7.emergency_stop()
        except Exception as stop_exc:
            print("[WARN] xArm emergency_stop failed:", stop_exc)
        raise

    finally:
        try:
            if camera_session is not None:
                camera_session.stop()
        except Exception as exc:
            print("[WARN] persistent RealSense stop failed:", exc)
        try:
            if hand_worker is not None:
                hand_worker.close()
        except Exception as exc:
            print("[WARN] Dynamixel worker close failed:", exc)
        time.sleep(SHUTDOWN_SETTLE_WAIT_SEC)
        try:
            if xarm7 is not None:
                xarm7.disconnect()
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except Exception as exc:
            print("[WARN] cleanup failed:", exc)
        print("dynamixel worker deactivated")

    if run_retrieval_after_cycle:
        print("[STORAGE] Retrieval automatic launch disabled")
        return True

    return False


if __name__ == "__main__":
    while True:
        completed = main()

        if not completed:
            print("[STORAGE] 終了します")
            break

        try:
            input("[STORAGE] Enterで次の入庫シーケンスへ ")
        except EOFError:
            print("[STORAGE] 終了します")
            break
