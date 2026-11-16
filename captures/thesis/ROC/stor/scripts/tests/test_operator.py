from __future__ import annotations

import unittest

from storage_roc.operator import AUTO_GRASP_DELAY_SEC, open_then_timed_grasp
from storage_roc.plan import generate_plan


class _Clock:
    def __init__(self) -> None:
        self.value = 10.0

    def monotonic(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.value += seconds


class _Hand:
    def __init__(self) -> None:
        self.calls = []

    def open_until_full(self, asynchronous: bool) -> None:
        self.calls.append(("open", asynchronous))

    def grasp(self) -> dict[str, str]:
        self.calls.append(("grasp",))
        return {"reason": "object_detected"}


class OperatorTests(unittest.TestCase):
    def test_five_second_grasp_requires_interlock(self) -> None:
        clock, hand = _Clock(), _Hand()
        metadata = open_then_timed_grasp(
            hand, generate_plan()[0], clearance_interlock=lambda: True,
            read=lambda _prompt: "", monotonic=clock.monotonic, sleep=clock.sleep,
        )
        self.assertEqual(hand.calls, [("open", False), ("grasp",)])
        self.assertEqual(metadata["auto_grasp_delay_sec"], 5.0)
        self.assertGreaterEqual(
            metadata["grasp_started_monotonic"] - metadata["open_completed_monotonic"],
            AUTO_GRASP_DELAY_SEC,
        )

    def test_missing_interlock_never_closes_hand(self) -> None:
        clock, hand = _Clock(), _Hand()
        with self.assertRaisesRegex(RuntimeError, "no hand-clearance interlock"):
            open_then_timed_grasp(
                hand, generate_plan()[0], clearance_interlock=None,
                read=lambda _prompt: "", monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertEqual(hand.calls, [("open", False)])
