from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
import unittest

from storage_roc.motion_1011_verified import Verified1011MotionPrimitives
from storage_roc.live import LiveExecutionBlocked, preflight_before_hardware
from storage_roc.safety import DXL_CONFIG_PATH, HISTORICAL_SP_ROT
from storage_roc.staged import (
    CaptureResources,
    MotionResources,
    assert_spacer_currently_ready,
    assert_xarm_currently_ready,
    run_capture_test,
    run_motion_test_stage,
)


def _entry(value: bool = True) -> dict[str, object]:
    return {"confirmed": value, "evidence": "mock physical checklist" if value else ""}


def _write_readiness(path: Path) -> None:
    path.write_text(json.dumps({
        "schema_version": 2,
        "operator": "offline-test",
        "checked_at": "2026-11-10T12:00:00+09:00",
        "emergency_stop_verified": _entry(),
        "workspace_clear": _entry(),
        "capture_path_clear": _entry(),
        "shelf_interference_checked": _entry(),
        "retreat_path_clear": _entry(),
        "spacer_state_known_safe": _entry(),
        "hand_book_fit_verified": _entry(),
        "book_spacer_fit_verified": _entry(),
    }), encoding="utf-8")


def _write_calibration(path: Path) -> None:
    config_hash = hashlib.sha256(DXL_CONFIG_PATH.read_bytes()).hexdigest()
    text = DXL_CONFIG_PATH.read_text(encoding="utf-8")
    # Current checked-in/worktree values are intentionally not equated to 468/20.
    import re
    zero = int(re.search(r"(?ms)^\s*spacer_rot:\s*\n\s*zero:\s*(-?\d+)", text).group(1))
    threshold = int(re.search(r"(?m)^\s*spacer_rot_pos:\s*(\d+)", text).group(1))
    path.write_text(json.dumps({
        "schema_version": 1,
        "calibration_id": "offline-mock-calibration",
        "checked_at": "2026-11-10T12:00:00+09:00",
        "operator": "offline-test",
        "historical_1011": HISTORICAL_SP_ROT,
        "runtime": {"zero": zero, "threshold": threshold},
        "dxl_config_sha256": config_hash,
        "mapping_verified": True,
        "approved_for_motion": True,
        "method": "offline schema test only",
        "physical_evidence": "mock only; never install as live calibration",
        "safe_position_min": zero - 1000,
        "safe_position_max": zero + 1000,
    }), encoding="utf-8")


class _RawArm:
    def __init__(self) -> None:
        self.error_code = 0
        self.warn_code = 0
        self._moving = False

    def get_is_moving(self):
        return False


class _Arm:
    def __init__(self) -> None:
        self.pose = [300.0, -400.0, -100.0, 0.0, 0.0, 0.0]
        self.arm = _RawArm()
        self.calls: list[str] = []
        self.fail_view2 = False

    def get_state(self): return 2
    def get_tcp_pose(self, *, is_radian): return list(self.pose)
    def moveJ_to_capture_right_strage(self, **_kwargs): self.calls.append("view1J"); return 0
    def moveL_z_offset(self, z_offset, **_kwargs): self.calls.append("view1Z"); self.pose[2] += z_offset; return 0
    def moveL_y_offset(self, offset, **_kwargs):
        self.calls.append("viewY")
        if self.fail_view2: return 1
        self.pose[1] += offset
        return 0
    def moveL(self, pose, **_kwargs): self.pose = list(pose); return 0
    def _moveL(self, pose, *_args): self.pose = list(pose); return 0
    def moveL_relative(self, delta, **_kwargs): self.pose = [a+b for a,b in zip(self.pose, delta)]; return 0
    def moveJ_to_capture_right(self, **_kwargs): return 0
    def disconnect(self): pass


class _Spacer:
    def __init__(self): self.calls = []
    def ping_all(self): self.calls.append("ping")
    def sp_lin_task_status(self):
        return {"running": False, "completed": False, "failed": False,
                "error": None, "result": None, "thread_alive": False}
    def close(self): pass
    def reset_rot(self, **_kwargs): self.calls.append("reset_rot"); return self


class _Ros:
    def ok(self): return False
    def shutdown(self): pass


class _Node:
    def destroy_node(self): pass


class _Camera:
    def __init__(self): self.is_started = False; self.captured = []
    def start(self): self.is_started = True
    def stop(self): self.is_started = False
    def capture(self, path, **_kwargs):
        self.captured.append(Path(path).name)
        (Path(path) / "mock_rgb.txt").write_text("mock", encoding="utf-8")
        return None


class StagedLiveTests(unittest.TestCase):
    def test_current_xarm_and_dynamixel_errors_block_before_motion(self) -> None:
        arm = _Arm()
        arm.arm.error_code = 12
        with self.assertRaisesRegex(RuntimeError, "xArm current state is abnormal"):
            assert_xarm_currently_ready(arm)

        stopped_arm = _Arm()
        stopped_arm.get_state = lambda: 4
        with self.assertRaisesRegex(RuntimeError, "state=4"):
            assert_xarm_currently_ready(stopped_arm)

        unreadable_arm = _Arm()
        unreadable_arm.get_state = lambda: (_ for _ in ()).throw(
            RuntimeError("mock xArm state unavailable")
        )
        with self.assertRaisesRegex(RuntimeError, "state unavailable"):
            assert_xarm_currently_ready(unreadable_arm)

        class FailedSpacer(_Spacer):
            def sp_lin_task_status(self):
                return {
                    "running": False, "completed": False, "failed": True,
                    "error": "mock device error", "result": None,
                    "thread_alive": False,
                }

        with self.assertRaisesRegex(RuntimeError, "active or abnormal"):
            assert_spacer_currently_ready(FailedSpacer())

        class UnreachableSpacer(_Spacer):
            def ping_all(self):
                raise RuntimeError("mock Dynamixel unavailable")

        with self.assertRaisesRegex(RuntimeError, "Dynamixel unavailable"):
            assert_spacer_currently_ready(UnreachableSpacer())

    def test_missing_records_do_not_block_preflight_despite_408_50(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            readiness = root / "readiness.json"
            calibration = root / "calibration.json"
            report = preflight_before_hardware(
                readiness_path=readiness,
                calibration_path=calibration,
                require_live_ready=True,
            )
            self.assertTrue(report["pre_hardware_ready"])
            self.assertFalse(report["live_ready"])
            self.assertFalse(report["hardware_readiness_json_required"])
            self.assertFalse(report["sp_rot_calibration_json_required"])
            self.assertEqual(report["sp_rot_runtime_config"]["zero"], 408)
            self.assertEqual(report["sp_rot_runtime_config"]["threshold"], 50)
            self.assertFalse(
                report["sp_rot_historical_difference_is_execution_gate"]
            )
            self.assertFalse(report["hardware_modules_imported"])
            self.assertEqual(
                report["historical_execution_gates"]["missing_retreat_success"],
                "warning_only",
            )

    def test_legacy_calibration_file_cannot_authorize_or_block_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            readiness = root / "readiness.json"
            calibration = root / "calibration.json"
            _write_readiness(readiness)
            _write_calibration(calibration)
            value = json.loads(calibration.read_text())
            value["dxl_config_sha256"] = "0" * 64
            calibration.write_text(json.dumps(value), encoding="utf-8")
            report = preflight_before_hardware(
                readiness_path=readiness,
                calibration_path=calibration,
                require_live_ready=True,
            )
            self.assertTrue(report["pre_hardware_ready"])
            self.assertFalse(report["live_ready"])
            self.assertFalse(
                report["safety_diagnostics"]["legacy_files"]
                ["sp_rot_calibration"]["used_for_authorization"]
            )

    def test_capture_test_uses_only_views_and_separate_test_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            readiness = root / "readiness.json"
            arm, camera = _Arm(), _Camera()
            report = run_capture_test(
                include_view3=False,
                hardware_confirmed=True,
                readiness_path=readiness,
                output_root=root / "hardware_tests",
                resource_factory=lambda: CaptureResources(_Ros(), _Node(), arm, camera),
                depth_filter=lambda value: value,
            )
            self.assertEqual(report["status"], "completed")
            self.assertFalse(report["formal_roc_result"])
            self.assertEqual(camera.captured, ["view1", "view2"])
            self.assertNotIn("spacer", " ".join(arm.calls))
            view1 = report["steps"][0]
            self.assertEqual(view1["result"]["commanded_z_offset_mm"], -45.0)
            self.assertEqual(view1["result"]["measured_z_delta_mm"], -45.0)
            self.assertEqual(view1["before"]["tcp_pose"][2], -100.0)
            self.assertEqual(view1["after"]["tcp_pose"][2], -145.0)
            self.assertEqual(report["steps"][1]["after"]["tcp_pose"][2], -145.0)
            view2 = report["steps"][1]
            self.assertEqual(view2["result"]["view1_target_dy_mm"], -70.0)
            self.assertEqual(view2["result"]["commanded_dy_mm"], -70.0)
            self.assertEqual(view2["result"]["measured_view1_dy_mm"], -70.0)
            self.assertEqual(view2["result"]["y_error_mm"], 0.0)

    def test_motion_test_executes_one_stage_and_rejects_skip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            readiness = root / "readiness.json"
            calibration = root / "calibration.json"
            arm, spacer = _Arm(), _Spacer()
            factory = lambda: MotionResources(_Ros(), _Node(), arm, spacer)
            context = {
                "classification": "direct_insert",
                "spacer_required": False,
                "reach_target_xyz_mm": [420.0, -430.0, -100.0],
                "view1_tcp_pose": [300.0, -400.0, -180.0, 0.0, 0.0, 0.0],
            }
            state = run_motion_test_stage(
                stage=1, session="S1", context=context,
                hardware_confirmed=True,
                readiness_path=readiness, calibration_path=calibration,
                output_root=root / "tests", resource_factory=factory,
            )
            self.assertEqual(state["completed_operational_stages"], [1])
            self.assertEqual(len(state["records"]), 1)
            with self.assertRaisesRegex(RuntimeError, "not the single allowed next"):
                run_motion_test_stage(
                    stage=4, session="S1", context=context,
                    hardware_confirmed=True,
                    readiness_path=readiness, calibration_path=calibration,
                    output_root=root / "tests", resource_factory=factory,
                )

    def test_motion_failure_persists_stop_and_does_not_advance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            readiness = root / "readiness.json"
            arm, spacer = _Arm(), _Spacer()
            factory = lambda: MotionResources(_Ros(), _Node(), arm, spacer)
            context = {"classification": "direct_insert", "spacer_required": False}
            run_motion_test_stage(
                stage=1, session="S2", context=context,
                hardware_confirmed=True,
                readiness_path=readiness, output_root=root / "tests",
                resource_factory=factory,
            )
            arm.fail_view2 = True
            with self.assertRaises(RuntimeError):
                run_motion_test_stage(
                    stage=2, session="S2", context=context,
                    hardware_confirmed=True,
                    readiness_path=readiness, output_root=root / "tests",
                    resource_factory=factory,
                )
            state = json.loads((root / "tests/motion-test/S2/state.json").read_text())
            self.assertEqual(state["completed_operational_stages"], [1])
            self.assertEqual(state["status"], "stopped_on_error")

    def test_current_sp_rot_values_are_used_despite_historical_difference(self) -> None:
        spacer = _Spacer()
        motion = Verified1011MotionPrimitives(
            spacer=spacer,
            sp_rot_zero_position=408,
            sp_rot_position_threshold=50,
            sp_rot_safety_confirmed=True,
            sleep=lambda _value: None,
        )
        motion.restore_controlled_test_state(
            completed_operational_stages=[5, 6],
            deployment={
                "classification": "direct_insert",
                "spacer_required": True,
                "pre_insert_original_pose": None,
                "sp_lin_target_position": -143997,
                "spacer_command_angle_deg": 30.0,
                "right_arm_travel_y_mm": None,
            },
        )
        result = motion.reset_sp_rot_1011()
        self.assertEqual(result["target_position"], 408)
        self.assertEqual(result["historical_1011_target_position"], 468)
        self.assertEqual(result["coordinate_mode"], "current_runtime_config")
        self.assertFalse(result["historical_difference_is_execution_gate"])


if __name__ == "__main__":
    unittest.main()
