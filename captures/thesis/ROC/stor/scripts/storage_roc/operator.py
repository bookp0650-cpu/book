"""Two-action operator flow with fail-closed timed grasp."""
from __future__ import annotations

import time
from typing import Any, Callable


AUTO_GRASP_DELAY_SEC = 5.0


def confirm_experiment_start(
    row: dict[str, str],
    *,
    read: Callable[[str], str] = input,
) -> None:
    answer = read(
        f"{row['trial_id']} {row['condition']} - Enter: experiment start / q: quit > "
    ).strip().lower()
    if answer == "q":
        raise KeyboardInterrupt("operator cancelled before experiment start")
    if answer:
        raise ValueError("experiment start accepts only Enter or q")


def open_then_timed_grasp(
    hand_worker: Any,
    row: dict[str, str],
    *,
    clearance_interlock: Callable[[], bool] | None,
    read: Callable[[str], str] = input,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Second CLI action; close after 5 s only with a validated interlock."""
    answer = read(
        f"{row['trial_id']} - Enter: open hand / q: quit > "
    ).strip().lower()
    if answer == "q":
        raise KeyboardInterrupt("operator cancelled before hand opening")
    if answer:
        raise ValueError("hand opening accepts only Enter or q")
    hand_worker.open_until_full(asynchronous=False)
    opened_at = float(monotonic())
    deadline = opened_at + AUTO_GRASP_DELAY_SEC
    while True:
        remaining = deadline - float(monotonic())
        if remaining <= 0.0:
            break
        sleep(remaining)
    if clearance_interlock is None:
        raise RuntimeError(
            "automatic timed grasp prohibited: no hand-clearance interlock"
        )
    if clearance_interlock() is not True:
        raise RuntimeError(
            "automatic timed grasp prohibited: hand clearance was not verified"
        )
    grasp_result = hand_worker.grasp()
    return {
        "open_completed_monotonic": opened_at,
        "grasp_started_monotonic": float(monotonic()),
        "auto_grasp_delay_sec": AUTO_GRASP_DELAY_SEC,
        "hand_clearance_interlock_verified": True,
        "grasp_result": grasp_result,
    }
