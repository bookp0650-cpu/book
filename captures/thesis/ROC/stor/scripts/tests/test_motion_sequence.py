from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

from storage_roc.motion_1011_verified import Verified1011MotionPrimitives
from storage_roc.motion_sequence import MotionSequenceFailure, execute_1011_motion_sequence


class Arm:
    def __init__(self) -> None:
        self.pose = [260.0, -500.0, -120.0, -3.1, 0.0, 3.1]
        self.calls: list[str] = []
        self.arm = type("State", (), {"error_code": 0, "warn_code": 0})()
        self.fail_final = False

    def get_tcp_pose(self, *, is_radian: bool):
        self.calls.append("get_tcp_pose")
        return list(self.pose)

    def get_state(self):
        return 2

    def moveL(self, pose, **_kwargs):
        self.calls.append("moveL")
        self.pose = list(pose)
        return 0

    def _moveL(self, pose, _velocity, _acceleration, _asynchronous):
        self.calls.append("_moveL")
        self.pose = list(pose)
        return 0

    def moveL_relative(self, delta, **kwargs):
        self.calls.append("moveL_relative")
        if self.fail_final and kwargs.get("velocity") == 15.0:
            return 1
        self.pose = [a + b for a, b in zip(self.pose, delta)]
        return 0

    def moveJ_to_capture_right(self, **_kwargs):
        self.calls.append("moveJ_to_capture_right")
        return 0


class Spacer:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def expand_sp_lin(self, **_kwargs):
        self.calls.append("expand_sp_lin")
        return self

    def expand_sp_lin_right_tilted(self, **_kwargs):
        self.calls.append("expand_sp_lin_right_tilted")
        return self

    def rotate_spacer(self, _angle):
        self.calls.append("rotate_spacer")
        return self

    def reset_rot(self, **_kwargs):
        self.calls.append("reset_rot")
        return self

    def contract_sp_lin_2(self, **_kwargs):
        self.calls.append("contract_sp_lin_2")
        return {
            "retraction_confirmed": True,
            "target_position": 4003,
            "measured_position": 4005,
            "position_tolerance": 150,
            "completion_method": "1011_absolute_position",
        }


class MotionSequenceTests(unittest.TestCase):
    def test_all_spacer_stages_follow_source_call_order_and_persist(self) -> None:
        arm, spacer = Arm(), Spacer()
        motion = Verified1011MotionPrimitives(
            xarm=arm,
            spacer=spacer,
            sleep=lambda _seconds: None,
            sp_rot_zero_position=468,
            sp_rot_position_threshold=20,
            sp_rot_safety_confirmed=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion.json"
            report = execute_1011_motion_sequence(
                motion,
                reach_target_xyz_mm=[420.0, -430.0, -100.0],
                classification="triangular_right_tilted",
                spacer_required=True,
                spacer_command_angle_deg=90.0,
                right_arm_travel_y_mm=None,
                release_confirmation=lambda: True,
                log_path=path,
                prior_steps=[{
                    "name": "stage_1_view1",
                    "result": {
                        "commanded_z_offset_mm": -45.0,
                        "measured_z_delta_mm": -44.9999,
                        "before_z_move_tcp_pose": [260.0, -500.0, -45.0, 0, 0, 0],
                        "after_z_move_tcp_pose": [260.0, -500.0, -89.9999, 0, 0, 0],
                    },
                }, {
                    "name": "stage_2_view2",
                    "result": {
                        "view1_tcp_pose": [260.0, -500.0, -89.9999, 0, 0, 0],
                        "target_tcp_pose": [260.0, -570.0, -89.9999, 0, 0, 0],
                        "actual_tcp_pose": [260.0, -570.0, -89.9999, 0, 0, 0],
                        "commanded_dy_mm": -70.0,
                        "measured_view1_dy_mm": -70.0,
                        "y_error_mm": 0.0,
                    },
                }, {
                    "name": "stage_3_view3",
                    "result": {
                        "view1_tcp_pose": [260.0, -500.0, -89.9999, 0, 0, 0],
                        "target_tcp_pose": [260.0, -430.0, -89.9999, 0, 0, 0],
                        "actual_tcp_pose": [260.0, -430.0, -89.9999, 0, 0, 0],
                        "commanded_dy_mm": 140.0,
                        "measured_view1_dy_mm": 70.0,
                        "y_error_mm": 0.0,
                    },
                }],
            )
            self.assertEqual(report["status"], "completed")
            names = [item["name"] for item in report["steps"]]
            self.assertEqual(names, [
                "stage_1_view1", "stage_2_view2", "stage_3_view3",
                "stage_4_approach", "stage_6_spacer_deployment",
                "stage_5_intermediate_insert", "stage_7_sp_rot_reset",
                "stage_8_sp_lin_absolute_4003", "stage_9_final_push",
                "external_release_confirmation", "stage_10_post_release_retreat",
            ])
            persisted = json.loads(path.read_text())
            self.assertEqual(persisted["status"], "completed")
            self.assertEqual(
                persisted["steps"][0]["result"]["commanded_z_offset_mm"],
                -45.0,
            )
            self.assertIn(
                "before_z_move_tcp_pose",
                persisted["steps"][0]["result"],
            )
            self.assertEqual(
                persisted["steps"][1]["result"]["commanded_dy_mm"],
                -70.0,
            )
            self.assertEqual(
                persisted["steps"][2]["result"]["commanded_dy_mm"],
                140.0,
            )
            self.assertEqual(spacer.calls, [
                "expand_sp_lin", "rotate_spacer", "reset_rot", "contract_sp_lin_2",
            ])

    def test_final_push_failure_records_diagnostics_and_prohibits_retreat(self) -> None:
        arm = Arm()
        arm.fail_final = True
        motion = Verified1011MotionPrimitives(xarm=arm, spacer=Spacer(), sleep=lambda _s: None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion.json"
            with self.assertRaises(MotionSequenceFailure):
                execute_1011_motion_sequence(
                    motion,
                    reach_target_xyz_mm=[420.0, -430.0, -100.0],
                    classification="direct_insert",
                    spacer_required=False,
                    spacer_command_angle_deg=None,
                    right_arm_travel_y_mm=None,
                    release_confirmation=lambda: True,
                    log_path=path,
                )
            report = json.loads(path.read_text())
            self.assertEqual(report["status"], "failed")
            diagnostics = next(
                item["result"] for item in report["steps"]
                if item["name"] == "failed_command_diagnostics"
            )
            self.assertEqual(diagnostics["api_return"], 1)
            self.assertEqual(diagnostics["controller_error_after"], 0)
            self.assertEqual(diagnostics["actual_dx_mm"], 0.0)
            self.assertNotIn("moveJ_to_capture_right", arm.calls)


if __name__ == "__main__":
    unittest.main()
