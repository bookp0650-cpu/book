from __future__ import annotations

import contextlib
import io
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
COMMON = PROJECT_ROOT / "captures/thesis/ROC/stor/scripts/common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

import storage_roc_live as live
import storage_roc_cli as cli
import storage_roc_common as common
import storage_roc_pipeline as pipeline
from storage_roc_common import QuitRequested


def _row() -> dict[str, str]:
    book = common.load_book_master()[0]
    return {
        "trial_id": "0001",
        "target_iou_bin": "1",
        "target_iou_min": "0.30",
        "target_iou_max": "0.45",
        "target_iou_max_inclusive": "false",
        "error_type": "partial_holes",
        "selected_view": "view1",
        "selected_space_id": "2",
        **{key: str(value) for key, value in book.as_plan_fields().items()},
    }


class StorageRocOperatorUiTest(unittest.TestCase):
    def test_storage_annotation_reuses_retrieval_ui_and_source_size_mask(self) -> None:
        image = np.zeros((60, 80, 3), dtype=np.uint8)
        points = [[10, 10], [30, 8], [50, 10], [65, 25],
                  [60, 45], [40, 52], [20, 48], [8, 28]]
        with patch.object(
            pipeline.roc_experiment, "annotate_polygon_8", return_value=points,
        ) as annotate:
            returned_points, mask = pipeline._draw_polygon_ui(image, "storage GT")
        annotate.assert_called_once_with(image, title="storage GT")
        self.assertEqual(returned_points, points)
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertGreater(int(np.count_nonzero(mask)), 0)

    def test_storage_annotation_escape_is_safe_cancel(self) -> None:
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        with patch.object(
            pipeline.roc_experiment,
            "annotate_polygon_8",
            side_effect=KeyboardInterrupt("cancel"),
        ):
            with self.assertRaises(QuitRequested):
                pipeline._draw_polygon_ui(image, "cancelled storage GT")

    def test_enter_continues_and_screen_contains_required_context(self) -> None:
        output = io.StringIO()
        with (
            patch("builtins.input", return_value=""),
            contextlib.redirect_stdout(output),
        ):
            live._confirm_step(
                row=_row(),
                condition="without_held_book",
                current_step="Hardware initialization",
                next_action="Initialize test hardware",
            )
        text = output.getvalue()
        self.assertIn("Condition : without_held_book", text)
        self.assertIn("Trial     : 001 / 100", text)
        self.assertIn("IoU Bin   : Bin 1 [0.30, 0.45)", text)
        self.assertIn("Current step : Hardware initialization", text)
        self.assertIn("Next action  : Initialize test hardware", text)
        self.assertIn("Enter : Continue", text)
        self.assertIn("q     : Quit safely", text)

    def test_invalid_input_reprompts_until_empty_enter(self) -> None:
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=["continue", " "]) as reader,
            contextlib.redirect_stdout(output),
        ):
            live._confirm_step(
                row=_row(),
                condition="with_held_book",
                current_step="Trial start",
                next_action="Move to capture pose",
            )
        self.assertEqual(reader.call_count, 2)
        self.assertIn("Invalid input", output.getvalue())

    def test_q_Q_eof_and_ctrl_c_are_safe_quit_requests(self) -> None:
        responses = ("q", "Q", EOFError(), KeyboardInterrupt())
        for response in responses:
            with self.subTest(response=type(response).__name__):
                with patch("builtins.input", side_effect=[response]):
                    with self.assertRaises(QuitRequested):
                        live._confirm_step(
                            row=_row(),
                            condition="without_held_book",
                            current_step="Safe waiting point",
                            next_action="No motion yet",
                        )

    def test_initial_quit_returns_130_before_hardware_import_or_attempt(self) -> None:
        output = io.StringIO()
        fake_stdin = SimpleNamespace(isatty=lambda: True)
        with (
            patch.object(live.sys, "stdin", fake_stdin),
            patch.object(
                live, "preflight_live_dependencies", return_value=object()
            ) as preflight,
            patch("builtins.input", return_value="q"),
            contextlib.redirect_stdout(output),
        ):
            result = live.run_live_trial(
                condition="without_held_book",
                row=_row(),
                severity_config=None,
                max_attempts=1,
            )
        self.assertEqual(result, 130)
        self.assertIn("interrupted by operator", output.getvalue())
        self.assertIn("Trial 001 remains NOT_STARTED", output.getvalue())
        self.assertIn("resume with --resume", output.getvalue())
        preflight.assert_called_once_with("without_held_book")

    def test_live_dependency_preflight_resolves_for_both_conditions(self) -> None:
        resolved = [
            live.preflight_live_dependencies(condition)
            for condition in ("with_held_book", "without_held_book")
        ]
        for dependencies in resolved:
            self.assertEqual(dependencies.capture_shift_velocity_mm_s, 40.0)
            self.assertEqual(dependencies.capture_shift_acceleration_mm_s2, 40.0)
            self.assertEqual(dependencies.third_capture_velocity_mm_s, 40.0)
            self.assertEqual(dependencies.third_capture_acceleration_mm_s2, 40.0)
            self.assertTrue(callable(dependencies.DynamixelWorkerClient))
            self.assertTrue(callable(dependencies.RealSensePersistentSession))
            self.assertTrue(callable(dependencies.XArm7))
            self.assertTrue(callable(dependencies.wait_xarm_motion_done))
        self.assertEqual(resolved[0], resolved[1])

    def test_preflight_has_no_misspelled_storage_config_import(self) -> None:
        source = Path(live.__file__).read_text(encoding="utf-8")
        self.assertNotIn("CAPTURE_SHIFT_ACCELERATION_MM_S,", source)
        self.assertNotIn("CAPTURE_SHIFT_VELOCITY_MM_S * 1.5", source)

    def test_motion_authorization_has_no_extra_cli_confirmation(self) -> None:
        for condition in ("with_held_book", "without_held_book"):
            events: list[str] = []
            metadata = {**_row(), "condition": condition}
            candidate = SimpleNamespace(
                capture_tcp_pose=(1.0, 2.0, 3.0, 0.1, 0.2, 0.3)
            )

            class Hand:
                def open_until_full(self, *, asynchronous: bool) -> None:
                    self_as_test.assertFalse(asynchronous)
                    events.append("open")

                def grasp(self) -> dict[str, object]:
                    events.append("grasp")
                    return {"reason": "object_detected", "position": 123}

            self_as_test = self
            with tempfile.TemporaryDirectory() as temporary:
                metadata_path = Path(temporary) / "trial_metadata.json"
                metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

                with (
                    patch.object(live, "_confirm_step") as extra_confirm,
                    patch.object(live, "_confirm_gripper_open", side_effect=lambda **_kwargs: events.append("gripper_enter")),
                    patch.object(live.time, "monotonic", side_effect=[0.0, 0.0, 5.0, 5.0]),
                    patch.object(live.time, "sleep", side_effect=lambda value: events.append(f"sleep:{value}")),
                ):
                    modules, state = live._patch_motion_bridge(
                        condition=condition,
                        candidate=candidate,
                        metadata=metadata,
                        metadata_path=metadata_path,
                        trial_id="0001",
                        auto_grasp_safety_interlock=lambda: True,
                    )
                    try:
                        _integration, roc_live = modules
                        roc_live.confirm_pre_motion(
                            "storage",
                            calculated_storage_position={"camera_m": [0.1, 0.2, 0.3]},
                            validity={"candidate_usable": True},
                        )
                        if condition == "without_held_book":
                            roc_live.prepare_non_grasp_insertion_book(Hand())
                        self.assertTrue(metadata["robot_motion_executed"])
                        extra_confirm.assert_not_called()
                    finally:
                        live._restore_motion_bridge(modules, state)

            if condition == "with_held_book":
                self.assertEqual(events, [])
            else:
                self.assertEqual(
                    events,
                    [
                        "gripper_enter",
                        "open",
                        "sleep:5.0",
                        "grasp",
                    ],
                )

    def test_open_completion_starts_five_second_monotonic_delay(self) -> None:
        events: list[object] = []

        class Hand:
            def open_until_full(self, *, asynchronous: bool) -> None:
                self_as_test.assertFalse(asynchronous)
                events.append("open_completed")

            def grasp(self) -> dict[str, object]:
                events.append("grasp")
                return {"reason": "object_detected", "position": 42}

        self_as_test = self
        clock = iter([100.0, 100.0, 105.0, 105.0])
        with patch.object(live, "_confirm_gripper_open", side_effect=lambda **_kwargs: events.append("gripper_enter")):
            result = live._open_wait_and_grasp(
                hand_worker=Hand(),
                row=_row(),
                safety_interlock=lambda: events.append("interlock") or True,
                monotonic=lambda: next(clock),
                sleep=lambda seconds: events.append(("sleep", seconds)),
            )
        self.assertEqual(
            events,
            ["gripper_enter", "open_completed", ("sleep", 5.0), "interlock", "grasp"],
        )
        self.assertEqual(result["open_completed_monotonic"], 100.0)
        self.assertEqual(result["grasp_started_monotonic"], 105.0)

    def test_missing_hand_clearance_interlock_never_closes(self) -> None:
        events: list[str] = []

        class Hand:
            def open_until_full(self, *, asynchronous: bool) -> None:
                events.append("open")

            def grasp(self) -> dict[str, object]:
                events.append("grasp")
                return {"reason": "object_detected"}

        clock = iter([0.0, 0.0, 5.0])
        with patch.object(live, "_confirm_gripper_open"):
            with self.assertRaisesRegex(RuntimeError, "no validated hand-clearance"):
                live._open_wait_and_grasp(
                    hand_worker=Hand(), row=_row(), safety_interlock=None,
                    monotonic=lambda: next(clock), sleep=lambda _seconds: None,
                )
        self.assertEqual(events, ["open"])

    def test_live_path_uses_only_start_and_gripper_enter_confirmations(self) -> None:
        source = inspect.getsource(live.run_live_trial)
        self.assertEqual(source.count("_confirm_experiment_start("), 1)
        self.assertEqual(source.count("_open_wait_and_grasp("), 1)
        self.assertNotIn("_confirm_step(", source)
        self.assertNotIn("_confirm_book_ready(", source)

    def test_mock_with_and_without_each_use_exactly_two_cli_enters(self) -> None:
        for condition in ("with_held_book", "without_held_book"):
            events: list[str] = []

            class Hand:
                def open_until_full(self, *, asynchronous: bool) -> None:
                    events.append("open")

                def grasp(self) -> dict[str, object]:
                    events.append("grasp")
                    return {"reason": "object_detected", "position": 42}

            clock = iter([0.0, 0.0, 5.0, 5.0])
            with patch("builtins.input", side_effect=["", ""]) as reader:
                live._confirm_experiment_start(row=_row(), condition=condition)
                live._open_wait_and_grasp(
                    hand_worker=Hand(), row=_row(), safety_interlock=lambda: True,
                    monotonic=lambda: next(clock), sleep=lambda _seconds: None,
                )
            self.assertEqual(reader.call_count, 2)
            self.assertEqual(events, ["open", "grasp"])

    def test_q_is_safe_at_both_new_cli_confirmations(self) -> None:
        for confirmation in (
            lambda: live._confirm_experiment_start(
                row=_row(), condition="without_held_book",
            ),
            lambda: live._confirm_gripper_open(row=_row()),
        ):
            with patch("builtins.input", return_value="Q"):
                with self.assertRaises(QuitRequested):
                    confirmation()

    def test_magic_confirmation_phrases_are_removed(self) -> None:
        source = Path(live.__file__).read_text(encoding="utf-8")
        self.assertNotIn("ARM STORAGE ROC", source)
        self.assertNotIn("Type INSERT", source)
        self.assertNotIn("confirmation phrase did not match", source)

    def test_cli_defensively_converts_quit_to_return_code_without_traceback(self) -> None:
        output = io.StringIO()
        with (
            patch.object(cli, "resolve_trial", return_value=_row()),
            patch.object(cli, "_print_trial"),
            patch.object(live, "run_live_trial", side_effect=QuitRequested("test")),
            contextlib.redirect_stdout(output),
        ):
            result = cli.main_for(
                "without_held_book",
                [
                    "live",
                    "--trial-id",
                    "1",
                    "--confirm-hardware",
                    "--confirm-every-trial",
                ],
            )
        self.assertEqual(result, 130)
        self.assertIn("interrupted by operator", output.getvalue())
        self.assertIn("resume with --resume", output.getvalue())

    def test_status_analyze_and_resume_routing_are_unchanged(self) -> None:
        with (
            patch.object(cli, "status_summary", return_value={"planned": 100}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli.main_for("without_held_book", ["status"]), 0)
        with (
            patch.object(cli, "analyze", return_value={"auc": 0.5}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli.main_for("without_held_book", ["analyze"]), 0)

        rows = [
            {"trial_id": "0001", "completed": "true"},
            {"trial_id": "0002", "completed": "false"},
            {"trial_id": "0003", "completed": "false"},
        ]
        with (
            patch.object(common, "condition_paths", return_value={"plan": Path("unused.csv")}),
            patch.object(common, "read_csv", return_value=rows),
            patch.object(common, "validate_trial_book_fields"),
        ):
            selected = common.resolve_trial(
                "without_held_book", None, resume=True
            )
        self.assertEqual(selected["trial_id"], "0002")

    def test_interrupted_attempt_does_not_complete_plan_row(self) -> None:
        plan = [{
            "trial_id": "0001",
            "completed": "false",
            "attempt_count": "0",
            "status": "not_started",
            "scene_id": "scene001",
            "target_iou_bin": "1",
            "error_type": "partial_holes",
            "random_seed": "1",
            **{
                key: str(value)
                for key, value in common.load_book_master()[0].as_plan_fields().items()
            },
        }]
        writes: dict[str, list[dict[str, object]]] = {}
        paths = {
            "plan": Path("plan.csv"),
            "attempts": Path("attempts.csv"),
            "trials": Path("trials.csv"),
        }

        def capture_write(path, rows, _fields):
            writes[path.name] = [dict(row) for row in rows]

        with (
            patch.object(common, "ensure_layout", return_value=paths),
            patch.object(common, "read_csv", side_effect=[plan, []]),
            patch.object(common, "write_csv_atomic", side_effect=capture_write),
            patch.object(common, "append_history"),
            patch.object(common, "validate_trial_book_fields"),
        ):
            common.record_attempt(
                "without_held_book",
                {
                    "trial_id": "0001",
                    "attempt_id": "0001-a01",
                    "status": "interrupted",
                    "reason": "operator safe quit",
                    "robot_motion_executed": False,
                    **{
                        key: str(value)
                        for key, value in common.load_book_master()[0].as_plan_fields().items()
                    },
                },
            )

        updated = writes["plan.csv"][0]
        self.assertEqual(updated["completed"], "false")
        self.assertEqual(updated["status"], "pending_after_interrupted")
        self.assertEqual(writes["attempts.csv"][0]["valid_for_roc"], "false")


if __name__ == "__main__":
    unittest.main()
