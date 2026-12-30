"""Open and close the gripper, reset SP_ROT, then home SP_LIN."""

from __future__ import annotations

import time

from . import HandBook_Retrieval as Retrieval
from . import HandBook_Storage as Storage


def main() -> None:
    if Storage.SP_ROT_ID != 2:
        raise RuntimeError(f"Unexpected SP_ROT ID: {Storage.SP_ROT_ID}")

    # Both modules use the same port object and the same in-process I/O lock.
    Storage.set_dxl_io_lock(Retrieval._DXL_IO_LOCK)
    hand_motors = None

    print("========================================")
    print("HandBook Retrieval + ROT Zero + LIN Home")
    print("========================================")

    try:
        hand_motors = Retrieval.init_dynamixels()

        print("\n[1/4] GRIPPER OPEN")
        # Worker mode propagates failures without starting the original recovery process.
        hand_motors = Retrieval.open_until_full(
            hand_motors, asynchronous=False, worker_mode=True
        )
        print("[1/4] Completed")
        time.sleep(2.0)

        print("\n[2/4] GRIPPER CLOSE")
        Retrieval.grasp(hand_motors)
        print("[2/4] Completed")

        print("\n[3/4] SP_ROT RESET TO ZERO")
        # Retrieval.init_dynamixels() sets the gripper mode only. Prepare ID 2.
        Storage._dxl_retry(
            "disable_torque(SP_ROT mode)",
            lambda: hand_motors.disable_torque(Storage.SP_ROT_ID),
            dxl=hand_motors,
        )
        Storage._dxl_retry(
            "set_mode_ex_position(SP_ROT)",
            lambda: hand_motors.set_mode_ex_position(Storage.SP_ROT_ID),
            dxl=hand_motors,
        )
        current = Storage._dxl_retry(
            "read_position(SP_ROT before reset)",
            lambda: hand_motors.read_position(Storage.SP_ROT_ID),
            dxl=hand_motors,
        )
        print(f"Config zero : {Storage.SP_ROT_0}")
        print(f"Current pos : {current}")
        print(f"Target pos  : {Storage.SP_ROT_0}")
        if Storage.reset_rot(hand_motors, asynchronous=False) is not True:
            raise RuntimeError("SP_ROT reset did not confirm arrival")
        # reset_rot logs torque-off errors, so verify its final state before SP_LIN.
        torque = Storage._dxl_retry(
            "read_torque_enable(SP_ROT after reset)",
            lambda: hand_motors.read_torque_enable(Storage.SP_ROT_ID),
            dxl=hand_motors,
            retries=1,
        )
        if int(torque) != 0:
            raise RuntimeError(f"SP_ROT torque remains enabled: {torque}")
        print("[3/4] Completed")

        print("\n[4/4] SP_LIN HOME")
        Storage.home_sp_lin_stop_test(hand_motors)
        print("[4/4] Completed")

        print("\n========================================")
        print("ALL OPERATIONS COMPLETED")
        print("========================================")
    except Exception as exc:
        print(f"[DXL FATAL] {type(exc).__name__}: {exc}")
        raise
    finally:
        if hand_motors is not None:
            Storage._safe_disable_torque(
                hand_motors, Storage.SP_ROT_ID, label="disable_torque(SP_ROT cleanup)"
            )
            try:
                with Retrieval._DXL_IO_LOCK:
                    hand_motors.disable_torque(Retrieval.SP_LIN_ID)
            except Exception as exc:
                print(f"[DXL CLEANUP] SP_LIN torque-off failed: {exc}")
        Retrieval._cleanup_dynamixel(hand_motors)


if __name__ == "__main__":
    main()
