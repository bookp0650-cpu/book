from __future__ import annotations

import json
import os
import signal
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from detection.pro_handbook.thesis import roc_cli
from detection.pro_handbook.thesis import roc_experiment as roc
from detection.pro_handbook.thesis import roc_live
from detection.pro_handbook.thesis import roc_retrieval_continuous as continuous


class RocRetrievalContinuousTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "ROC"
        self.plan_path = self.root / "ret/results/experiment_plan.csv"
        self.plan_path.parent.mkdir(parents=True)
        roc.write_csv_atomic(
            self.plan_path,
            roc.generate_retrieval_plan(seed=20261021),
            roc.PLAN_FIELDS,
        )
        self.root_patch = patch.object(roc, "ROC_ROOT", self.root)
        self.root_patch.start()

    def tearDown(self) -> None:
        self.root_patch.stop()
        self.temporary.cleanup()

    def _record_current(self, success: bool = True, **extra) -> str:
        trial_id = int(os.environ[roc_live.ENV_TRIAL_ID])
        row = roc.resolve_trial("retrieval", trial_id, resume=False)
        metadata = {
            **row,
            "success": success,
            "completed": True,
            "robot_motion_executed": True,
            "task_result_recorded": True,
            "trial_metadata_path": "mock",
            **extra,
        }
        roc.update_trial_records("retrieval", row, metadata)
        return row["trial_id"]

    def _run(self, **kwargs) -> int:
        defaults = {
            "resume": True,
            "max_attempts": 5000,
            "severity_config": None,
            "input_fn": lambda _prompt: "",
            "install_signal_handler": False,
        }
        defaults.update(kwargs)
        with redirect_stdout(StringIO()):
            return continuous.run_continuous_retrieval(**defaults)

    def test_resolves_all_100_trials_in_plan_order(self) -> None:
        executed: list[str] = []

        def one_trial() -> int:
            executed.append(self._record_current())
            return 0

        self.assertEqual(self._run(run_single_trial=one_trial), 0)
        self.assertEqual(executed, [f"{index:04d}" for index in range(1, 101)])
        rows = roc.read_csv(self.plan_path)
        self.assertTrue(all(row["completed"] == "true" for row in rows))
        state = json.loads(
            (self.root / "ret/results/run_state.json").read_text(encoding="utf-8")
        )
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["completed_count"], 100)

    def test_completed_trials_are_skipped_on_resume(self) -> None:
        rows = roc.read_csv(self.plan_path)
        for row in rows[:3]:
            row["completed"] = "true"
            row["success"] = "true"
        roc.write_csv_atomic(self.plan_path, rows, roc.PLAN_FIELDS)
        controller = continuous.GracefulStopController()
        executed: list[str] = []

        def one_trial() -> int:
            executed.append(self._record_current())
            controller.request_graceful_stop()
            return 0

        self.assertEqual(
            self._run(run_single_trial=one_trial, controller=controller),
            0,
        )
        self.assertEqual(executed, ["0004"])

    def test_failure_result_is_completed(self) -> None:
        captured: dict[str, object] = {}
        row = roc.resolve_trial("retrieval", 1, resume=False)

        def update(**values):
            captured.update(values)
            return {**row, **captured}

        with (
            patch.object(roc_live, "active", return_value=True),
            patch.object(roc_live, "_update_metadata", side_effect=update),
            patch.object(roc_live, "_row", return_value=row),
            patch.object(roc_live.roc, "update_trial_records") as update_records,
            patch("builtins.input", return_value="n"),
        ):
            self.assertFalse(roc_live.record_manual_success("retrieval"))

        self.assertIs(captured["success"], False)
        self.assertIs(captured["task_success"], False)
        self.assertIs(captured["completed"], True)
        self.assertIs(captured["task_result_recorded"], True)
        update_records.assert_called_once()

    def test_collision_y_and_n_are_both_completed_with_metadata(self) -> None:
        collision = {
            "collision_detected": True,
            "collision_type": "j1_current_threshold",
            "collision_stage": "insert",
            "collision_current_a": 4.215,
            "collision_threshold_a": 4.0,
            "safe_retreat_completed": True,
            "gripper_restored_after_collision": True,
        }
        row = roc.resolve_trial("retrieval", 1, resume=False)
        for answer, expected_success in (("y", True), ("n", False)):
            with self.subTest(answer=answer):
                captured: dict[str, object] = {}

                def update(**values):
                    captured.update(values)
                    return {**row, **captured}

                with (
                    patch.object(roc_live, "active", return_value=True),
                    patch.object(roc_live, "_update_metadata", side_effect=update),
                    patch.object(roc_live, "_row", return_value=row),
                    patch.object(
                        roc_live.roc,
                        "update_trial_records",
                    ) as update_records,
                    patch("builtins.input", return_value=answer),
                    redirect_stdout(StringIO()) as output,
                ):
                    result = roc_live.record_retrieval_collision_result(collision)

                self.assertIs(result, expected_success)
                self.assertIs(captured["task_success"], expected_success)
                self.assertIs(captured["completed"], True)
                self.assertIs(captured["task_result_recorded"], True)
                for key, value in collision.items():
                    self.assertEqual(captured[key], value)
                self.assertIn("ROC RETRIEVAL COLLISION RESULT", output.getvalue())
                update_records.assert_called_once()

    def test_completed_collision_trial_advances_to_next_trial(self) -> None:
        controller = continuous.GracefulStopController()
        executed: list[str] = []

        def one_trial() -> int:
            if not executed:
                executed.append(
                    self._record_current(
                        success=False,
                        collision_detected=True,
                        collision_type="j1_current_threshold",
                        collision_stage="insert",
                        collision_current_a=4.215,
                        collision_threshold_a=4.0,
                        safe_retreat_completed=True,
                        gripper_restored_after_collision=True,
                    )
                )
            else:
                executed.append(self._record_current())
                controller.request_graceful_stop()
            return 0

        self.assertEqual(
            self._run(run_single_trial=one_trial, controller=controller),
            0,
        )
        self.assertEqual(executed, ["0001", "0002"])
        rows = roc.read_csv(self.plan_path)
        self.assertEqual(rows[0]["completed"], "true")
        self.assertEqual(rows[0]["success"], "false")

    def test_q_between_trials_starts_no_trial(self) -> None:
        calls: list[str] = []
        self.assertEqual(
            self._run(
                input_fn=lambda _prompt: "q",
                run_single_trial=lambda: calls.append("trial") or 0,
            ),
            0,
        )
        self.assertEqual(calls, [])

    def test_sigint_during_trial_finishes_and_saves_current_trial(self) -> None:
        controller = continuous.GracefulStopController()
        executed: list[str] = []

        def one_trial() -> int:
            controller.handle_sigint(signal.SIGINT, None)
            executed.append(self._record_current())
            return 0

        self.assertEqual(
            self._run(run_single_trial=one_trial, controller=controller),
            0,
        )
        self.assertEqual(executed, ["0001"])
        rows = roc.read_csv(self.plan_path)
        self.assertEqual(rows[0]["completed"], "true")
        self.assertEqual(rows[1]["completed"], "false")

    def test_sigint_at_trial_boundary_starts_no_trial(self) -> None:
        controller = continuous.GracefulStopController()

        def interrupt_prompt(_prompt: str) -> str:
            controller.handle_sigint(signal.SIGINT, None)
            return ""

        calls: list[str] = []
        self.assertEqual(
            self._run(
                input_fn=interrupt_prompt,
                run_single_trial=lambda: calls.append("trial") or 0,
                controller=controller,
            ),
            0,
        )
        self.assertEqual(calls, [])

    def test_stop_file_after_trial_prevents_next_trial(self) -> None:
        stop_file = self.root / "ret/STOP_AFTER_TRIAL"
        executed: list[str] = []

        def one_trial() -> int:
            executed.append(self._record_current())
            stop_file.touch()
            return 0

        self.assertEqual(self._run(run_single_trial=one_trial), 0)
        self.assertEqual(executed, ["0001"])
        self.assertTrue(stop_file.exists())

    def test_existing_stop_file_is_not_removed(self) -> None:
        stop_file = self.root / "ret/STOP_AFTER_TRIAL"
        stop_file.parent.mkdir(parents=True, exist_ok=True)
        stop_file.touch()
        calls: list[str] = []
        self.assertEqual(
            self._run(run_single_trial=lambda: calls.append("trial") or 0),
            0,
        )
        self.assertEqual(calls, [])
        self.assertTrue(stop_file.exists())

    def test_nonzero_trial_exit_remains_incomplete(self) -> None:
        self.assertEqual(self._run(run_single_trial=lambda: 130), 1)
        rows = roc.read_csv(self.plan_path)
        self.assertEqual(rows[0]["completed"], "false")
        state = json.loads(
            (self.root / "ret/results/run_state.json").read_text(encoding="utf-8")
        )
        self.assertEqual(state["status"], "interrupted")
        self.assertEqual(state["current_trial_id"], "0001")

    def test_trial_exception_remains_incomplete(self) -> None:
        class MockTrialError(Exception):
            pass

        def fail() -> int:
            raise MockTrialError("intentional pre-motion failure")

        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = continuous.run_continuous_retrieval(
                resume=True,
                max_attempts=5000,
                severity_config=None,
                input_fn=lambda _prompt: "",
                run_single_trial=fail,
                install_signal_handler=False,
            )

        self.assertEqual(result, 1)
        self.assertEqual(roc.read_csv(self.plan_path)[0]["completed"], "false")
        self.assertIn(
            "trial ended with an exception; it remains incomplete",
            stdout.getvalue(),
        )
        traceback_output = stderr.getvalue()
        self.assertIn("Traceback (most recent call last):", traceback_output)
        self.assertIn("in fail", traceback_output)
        self.assertIn(
            "MockTrialError: intentional pre-motion failure",
            traceback_output,
        )
        state = json.loads(
            (self.root / "ret/results/run_state.json").read_text(encoding="utf-8")
        )
        self.assertEqual(state["status"], "interrupted")
        self.assertEqual(state["exception_type"], "MockTrialError")
        self.assertEqual(
            state["exception_message"],
            "intentional pre-motion failure",
        )
        self.assertEqual(
            state["error"],
            "MockTrialError: intentional pre-motion failure",
        )

    def test_motion_done_without_result_is_not_automatically_retried(self) -> None:
        row = roc.resolve_trial("retrieval", 1, resume=False)
        directory = roc.trial_dir(row)
        directory.mkdir(parents=True)
        roc.write_json_atomic(
            directory / "trial_metadata.json",
            {
                **row,
                "robot_motion_executed": True,
                "task_result_recorded": False,
                "success": "",
                "completed": False,
            },
        )
        calls: list[str] = []
        self.assertEqual(
            self._run(
                input_fn=lambda _prompt: "q",
                run_single_trial=lambda: calls.append("trial") or 0,
            ),
            0,
        )
        self.assertEqual(calls, [])
        self.assertEqual(roc.read_csv(self.plan_path)[0]["completed"], "false")

    def test_interrupted_motion_failure_can_be_recorded_as_completed(self) -> None:
        row = roc.resolve_trial("retrieval", 1, resume=False)
        directory = roc.trial_dir(row)
        directory.mkdir(parents=True)
        metadata_path = directory / "trial_metadata.json"
        roc.write_json_atomic(
            metadata_path,
            {
                **row,
                "robot_motion_executed": True,
                "task_result_recorded": False,
                "success": "",
                "completed": False,
                "trial_metadata_path": str(metadata_path),
            },
        )
        answers = iter(["f", "q"])
        self.assertEqual(
            self._run(
                input_fn=lambda _prompt: next(answers),
                run_single_trial=lambda: self.fail("must not rerun recovered trial"),
            ),
            0,
        )
        plan_row = roc.read_csv(self.plan_path)[0]
        self.assertEqual(plan_row["completed"], "true")
        self.assertEqual(plan_row["success"], "false")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertIs(metadata["task_result_recorded"], True)

    def test_single_trial_cli_still_execs_original_entrypoint(self) -> None:
        row = roc.resolve_trial("retrieval", 9, resume=False)

        class ExecCalled(Exception):
            pass

        with (
            patch.object(roc_cli.roc, "resolve_trial", return_value=row),
            patch.object(roc_cli.os, "execve", side_effect=ExecCalled) as execve,
            self.assertRaises(ExecCalled),
        ):
            roc_cli.main_for(
                "retrieval",
                ["live", "--trial-id", "9", "--confirm-hardware"],
            )
        self.assertEqual(
            Path(execve.call_args.args[1][1]).name,
            "Retrieval_integration_ROC.py",
        )

    def test_continuous_cli_uses_outer_runner_not_execve(self) -> None:
        with (
            patch.object(
                continuous,
                "run_continuous_retrieval",
                return_value=0,
            ) as runner,
            patch.object(roc_cli.os, "execve") as execve,
        ):
            result = roc_cli.main_for(
                "retrieval",
                [
                    "live",
                    "--continuous",
                    "--resume",
                    "--confirm-hardware",
                ],
            )
        self.assertEqual(result, 0)
        runner.assert_called_once()
        execve.assert_not_called()

    def test_motion_marker_is_persisted_before_result(self) -> None:
        captured: dict[str, object] = {}
        with (
            patch.object(roc_live, "active", return_value=True),
            patch.object(
                roc_live,
                "_update_metadata",
                side_effect=lambda **values: captured.update(values) or captured,
            ),
        ):
            roc_live.mark_robot_motion_started("retrieval")
        self.assertIs(captured["robot_motion_executed"], True)
        self.assertIs(captured["task_result_recorded"], False)


if __name__ == "__main__":
    unittest.main()
