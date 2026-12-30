"""Formal75-only immediate OFF grasp. Shared hand control remains untouched.

Detection/monitoring comes from current grasp; successful OFF ordering/retries
matches the Nov16 ROC snapshot. No Timer, global tuning or monkey patch.
"""
from __future__ import annotations
import time
from Dynamixel_win_pro_hand_book import HandBook_Retrieval as shared
from Dynamixel_win_pro_hand_book.HandBook_Retrieval import (
    GRIPPER_ID, GRIPPER_CLOSE, GRIPPER_FULL_OPEN, VELOCITY_THRESHOLD,
    POSITION_THRESHOLD, DXL_MONITOR_INTERVAL_SEC, _dxl_retry, _DXL_IO_LOCK,
    init_dynamixels, open_until_full,
)
from experiment_opening import open_verified
from experiment_backlash import prepare as prepare_backlash


def open_until_width(dxl, width, gravity=False, *, monitor, log_path, opening_context):
    if gravity is not False:
        raise ValueError('Formal75 requires bool gravity=False; explicit backlash policy prevents double compensation')
    config = dict(gripper_id=GRIPPER_ID, close=GRIPPER_CLOSE, full_open=GRIPPER_FULL_OPEN,
        velocity_threshold=VELOCITY_THRESHOLD, position_threshold=POSITION_THRESHOLD,
        calib_a=shared.GRIPPER_CALIB_A, calib_b=shared.GRIPPER_CALIB_B,
        theta_zero=shared.GRIPPER_THETA_0, gear_ratio=shared.GRIPPER_GR,
        rad_to_step=shared.GRIPPER_R2S, backlash=shared.GRIPPER_BL)
    backlash = prepare_backlash(config['backlash'], **opening_context)
    return open_verified(dxl, width, config=config, monitor=monitor, log_path=log_path,
        effective_backlash_counts=backlash.get('effective_backlash_counts'),
        backlash_metadata=backlash)

def grasp(
    dxl: Dynamixel,
    timeout_sec: float = 3.0,
) -> dict:
    """
    グリッパを閉じ、速度停止を検出したら把持完了とする。

    通信量削減:
    - 把持監視中は read_velocity() だけを行う
    - 50 ms間隔で監視する
    - 停止検出後に read_position() を1回だけ行う
    - PWMは読まない
    - 把持後はROC保存コードと同じ同期的なTorque OFF
    """

    if timeout_sec <= 0:
        raise ValueError(
            f"timeout_sec must be > 0: {timeout_sec}"
        )


    try:
        _dxl_retry(
            "enable_torque(grasp)",
            lambda: dxl.enable_torque(
                GRIPPER_ID
            ),
            dxl=dxl,
        )

        print("grasping object until detection")

        _dxl_retry(
            "write_position(grasp)",
            lambda: dxl.write_position(
                GRIPPER_ID,
                GRIPPER_CLOSE,
            ),
            dxl=dxl,
        )

        time.sleep(0.05)

        deadline = (
            time.monotonic()
            + float(timeout_sec)
        )

        completion_reason = ""
        last_velocity: int | None = None

        while True:
            if time.monotonic() > deadline:
                raise RuntimeError(
                    "Grasp timeout"
                )

            # 監視中の通信は速度1回だけ
            last_velocity = _dxl_retry(
                "read_velocity(grasp)",
                lambda: dxl.read_velocity(
                    GRIPPER_ID
                ),
                dxl=dxl,
                retries=1,
            )

            # print(
            #     "[GRASP DEBUG] "
            #     f"velocity={last_velocity}"
            # )

            if abs(last_velocity) < VELOCITY_THRESHOLD:
                completion_reason = "velocity_stopped"
                print("grasp detected")
                break

            time.sleep(DXL_MONITOR_INTERVAL_SEC)

        # 停止した後に最終位置を1回だけ読む
        last_position = _dxl_retry(
            "read_position(grasp_final)",
            lambda: dxl.read_position(
                GRIPPER_ID
            ),
            dxl=dxl,
            retries=1,
        )

        result = {
            "position": int(last_position),
            "velocity": int(last_velocity),
            "reason": completion_reason,
            # Diagnostic limits allow callers to distinguish a physical
            # obstruction from an actual full close.  This adds evidence only;
            # it does not alter commands, monitoring, torque, or recovery.
            "close_position": int(GRIPPER_CLOSE),
            "full_open_position": int(GRIPPER_FULL_OPEN),
            "position_threshold": int(POSITION_THRESHOLD),
            "velocity_threshold": int(VELOCITY_THRESHOLD),
        }

        print(
            "[GRASP RESULT] "
            f"position={result['position']}, "
            f"velocity={result['velocity']}, "
            f"reason={result['reason']}"
        )

        # ROC方式: OFF成功を確認してから呼出し元へ返す。
        _dxl_retry(
            "disable_torque(grasp_complete)",
            lambda: dxl.disable_torque(GRIPPER_ID),
            dxl=dxl,
            retries=1,
        )
        return result

    except BaseException:
        # 同期例外・割込み時にも可能な限りTorque OFFし、元例外を維持。
        try:
            with _DXL_IO_LOCK:
                dxl.disable_torque(GRIPPER_ID)
        except Exception as exc:
            print(f"[FORMAL GRASP ERROR] cleanup torque OFF failed: {exc}", flush=True)
        raise
