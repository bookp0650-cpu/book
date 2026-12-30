from __future__ import annotations

import ast
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from storage_roc.baseline import verify_live_api_contract
from storage_roc.live import (
    LiveExecutionBlocked,
    _select_trial,
    preflight_before_hardware,
    run_live_trial,
)
from storage_roc.cli import build_parser, main as cli_main


class LiveBoundaryTests(unittest.TestCase):
    def test_actual_class_apis_exist_without_importing_hardware_modules(self) -> None:
        report = verify_live_api_contract()
        self.assertTrue(report["ok"], report)
        self.assertFalse(report["hardware_imported"])

    def test_hardware_imports_exist_only_inside_initializer(self) -> None:
        path = Path(__file__).parents[1] / "storage_roc" / "live.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        top_imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
        rendered = "\n".join(ast.unparse(node) for node in top_imports)
        for forbidden in ("rclpy", "xarm7.control.xarm7", "dynamixel_worker_client", "realsense_persistent_session"):
            self.assertNotIn(forbidden, rendered)

    def test_static_preflight_reports_current_gate_without_hardware(self) -> None:
        report = preflight_before_hardware()
        self.assertFalse(report["hardware_modules_imported"])
        self.assertFalse(report["live_ready"])
        self.assertEqual(
            report["historical_execution_gates"]["missing_successful_full_cycle"],
            "warning_only",
        )

    def test_missing_current_records_do_not_block_pre_hardware_checks(self) -> None:
        report = preflight_before_hardware(require_live_ready=True)
        self.assertTrue(report["pre_hardware_ready"])
        self.assertFalse(report["live_ready"])
        self.assertFalse(report["hardware_readiness_json_required"])
        self.assertFalse(report["sp_rot_historical_difference_is_execution_gate"])

    def test_run_passes_missing_json_paths_then_stops_on_current_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            answers = iter(["q"])
            prompts: list[str] = []

            def answer(prompt: str) -> str:
                prompts.append(prompt)
                return next(answers)

            row = {
                "trial_id": "T001",
                "condition": "with_held_book",
                "pair_order": "1",
            }
            with (
                patch("storage_roc.live._select_trial", return_value=row),
                patch(
                    "storage_roc.live._dependency_diagnostics",
                    return_value={
                        "available": {}, "missing": [], "imported": False,
                        "note": "offline mock",
                    },
                ),
                patch("storage_roc.live._initialize_live_resources") as initialize,
                self.assertRaises(KeyboardInterrupt),
            ):
                run_live_trial(
                    trial_id="1",
                    hardware_confirmed=True,
                    readiness_path=root / "missing-readiness.json",
                    calibration_path=root / "missing-calibration.json",
                    read=answer,
                )
            initialize.assert_not_called()
            self.assertFalse(any(prompt.startswith("SAFETY ") for prompt in prompts))

    def test_numeric_trial_and_single_trial_cli_contract(self) -> None:
        self.assertEqual(_select_trial("1", False)["trial_id"], "T001")
        args = build_parser().parse_args([
            "run", "--trial", "1", "--max-trials", "1", "--confirm-hardware",
        ])
        self.assertEqual(args.trial, "1")
        self.assertEqual(args.max_trials, 1)

    def test_confirm_hardware_cli_dispatch_does_not_call_input(self) -> None:
        with (
            patch("storage_roc.cli.run_live_trial") as run,
            patch("builtins.input") as mocked_input,
        ):
            result = cli_main([
                "run", "--trial", "1", "--max-trials", "1",
                "--confirm-hardware",
            ])
        self.assertEqual(result, 0)
        mocked_input.assert_not_called()
        self.assertTrue(run.call_args.kwargs["hardware_confirmed"])

    def test_motion_test_cli_dispatch_does_not_call_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            context = Path(directory) / "context.json"
            context.write_text("{}", encoding="utf-8")
            with (
                patch("storage_roc.cli.run_motion_test_stage", return_value={}),
                patch("builtins.input") as mocked_input,
            ):
                result = cli_main([
                    "motion-test", "--stage", "1", "--session", "mock",
                    "--context-file", str(context), "--confirm-hardware",
                ])
            self.assertEqual(result, 0)
            mocked_input.assert_not_called()


if __name__ == "__main__":
    unittest.main()
