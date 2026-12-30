from __future__ import annotations

import unittest

from storage_roc.motion_1011_verified import (
    APPROACH_ACCELERATION_MM_S2,
    APPROACH_VELOCITY_MM_S,
    MOTION_STEPS,
    NORMAL_STORAGE_CAPTURE_Z_OFFSET_MM,
    PAIRED_COLLECTION_CAPTURE_Z_RAISE_MM,
    SP_LIN_BACK_ABSOLUTE,
    STATUS_SOURCE_IMPLEMENTED,
    STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
    STATUS_SOURCE_UNKNOWN,
    SpacerDeployment1011,
    Unverified1011Motion,
    VIEW1_Z_OFFSET_MM,
    VIEW2_DY_MM,
    VIEW3_DY_FROM_VIEW1_MM,
    Verified1011MotionPrimitives,
    comparison_report,
    verify_evidence_integrity,
)


class MockArm:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.pose = [263.0, -550.0, -131.0, -3.12, 0.001, 3.14]
        self.arm = type("ArmState", (), {"error_code": 0, "warn_code": 0})()
        self.relative_ret = 0
        self.absolute_ret = 0
        self.apply_failed_relative_motion = False

    def moveJ_to_capture_right_strage(self, **kwargs):
        self.calls.append(("moveJ_to_capture_right_strage", kwargs))
        return 0

    def moveL_z_offset(self, **kwargs):
        self.calls.append(("moveL_z_offset", kwargs))
        self.pose[2] += float(kwargs["z_offset"])
        return 0

    def moveL_y_offset(self, offset, **kwargs):
        self.calls.append(("moveL_y_offset", (offset, kwargs)))
        self.pose[1] += float(offset)
        return 0

    def get_tcp_pose(self, *, is_radian):
        self.calls.append(("get_tcp_pose", is_radian))
        return list(self.pose)

    def moveL(self, pose, **kwargs):
        self.calls.append(("moveL", (list(pose), kwargs)))
        if self.absolute_ret == 0:
            self.pose = list(pose)
        return self.absolute_ret

    def _moveL(self, pose, velocity, acceleration, asynchronous):
        self.calls.append(("_moveL", (
            list(pose), velocity, acceleration, asynchronous,
        )))
        if self.absolute_ret == 0:
            self.pose = list(pose)
        return self.absolute_ret

    def moveL_relative(self, delta, **kwargs):
        self.calls.append(("moveL_relative", (list(delta), kwargs)))
        if self.relative_ret == 0 or self.apply_failed_relative_motion:
            self.pose = [self.pose[index] + delta[index] for index in range(6)]
        return self.relative_ret

    def moveJ_to_capture_right(self, **kwargs):
        self.calls.append(("moveJ_to_capture_right", kwargs))
        return 0

    def get_state(self):
        self.calls.append(("get_state", None))
        return 2


class MockSpacer:
    def __init__(self, result: dict[str, object] | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self.result = result or {
            "reason": "absolute_sp_lin_back_reached",
            "retraction_confirmed": True,
            "target_position": 4003,
            "measured_position": 4005,
            "position_tolerance": 150,
            "completion_method": "1011_absolute_position",
        }

    def expand_sp_lin_right_tilted(self, **kwargs):
        self.calls.append({"method": "expand_sp_lin_right_tilted", **kwargs})
        return self

    def expand_sp_lin(self, **kwargs):
        self.calls.append({"method": "expand_sp_lin", **kwargs})
        return self

    def rotate_spacer(self, angle):
        self.calls.append({"method": "rotate_spacer", "angle": angle})
        return self

    def reset_rot(self, **kwargs):
        self.calls.append({"method": "reset_rot", **kwargs})
        return self

    def contract_sp_lin_2(self, **kwargs):
        self.calls.append({"method": "contract_sp_lin_2", **kwargs})
        return dict(self.result)


class Motion1011VerifiedTests(unittest.TestCase):
    def test_fixed_evidence_hashes_and_source_status_buckets(self) -> None:
        integrity = verify_evidence_integrity()
        self.assertTrue(integrity["ok"], integrity)
        report = comparison_report()
        self.assertEqual(len(report["steps"]), 10)
        self.assertEqual(
            [
                step.number for step in MOTION_STEPS
                if step.status == STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS
            ],
            [1, 2, 3, 4, 7, 8],
        )
        self.assertEqual(report["counts"][STATUS_SOURCE_IMPLEMENTED], 4)
        self.assertEqual(report["counts"][STATUS_SOURCE_UNKNOWN], 0)

    def test_view_calls_use_paired_collection_height_and_preserve_order(self) -> None:
        arm = MockArm()
        waits: list[str] = []
        motion = Verified1011MotionPrimitives(
            xarm=arm, wait_for_xarm_motion=lambda: waits.append("wait")
        )
        view1 = motion.move_to_view1()
        view1_pose = list(arm.pose)
        view1_z = arm.pose[2]
        view2 = motion.move_to_view2(view1_tcp_pose=view1_pose)
        view2_pose = list(arm.pose)
        self.assertEqual(arm.pose[2], view1_z)
        result = motion.move_to_view3(
            view1_tcp_pose=view1_pose,
            current_tcp_pose=view2_pose,
        )
        motion_calls = [
            (name, value) for name, value in arm.calls
            if name in {
                "moveJ_to_capture_right_strage",
                "moveL_z_offset",
                "moveL_y_offset",
            }
        ]
        self.assertEqual([name for name, _ in motion_calls], [
            "moveJ_to_capture_right_strage",
            "moveL_z_offset",
            "moveL_y_offset",
            "moveL_y_offset",
        ])
        self.assertEqual(motion_calls[0][1], {
            "velocity": 1.0, "acceleration": 2.0, "asynchronous": False,
        })
        self.assertEqual(motion_calls[1][1], {
            "z_offset": -45.0,
            "velocity": 40.0,
            "acceleration": 40.0,
            "asynchronous": False,
        })
        self.assertEqual(motion_calls[2][1][0], -70.0)
        self.assertEqual(motion_calls[2][1][1], {
            "velocity": 150.0,
            "acceleration": 100.0,
            "asynchronous": True,
        })
        self.assertAlmostEqual(motion_calls[3][1][0], 140.0)
        self.assertEqual(motion_calls[3][1][1], {
            "velocity": 40.0,
            "acceleration": 40.0,
            "asynchronous": True,
        })
        self.assertEqual(NORMAL_STORAGE_CAPTURE_Z_OFFSET_MM, -80.0)
        self.assertEqual(PAIRED_COLLECTION_CAPTURE_Z_RAISE_MM, 35.0)
        self.assertEqual(VIEW1_Z_OFFSET_MM, -45.0)
        self.assertEqual(VIEW2_DY_MM, -70.0)
        self.assertEqual(VIEW3_DY_FROM_VIEW1_MM, 70.0)
        self.assertEqual(view1["commanded_z_offset_mm"], -45.0)
        self.assertEqual(view1["measured_z_delta_mm"], -45.0)
        self.assertEqual(view1["before_z_move_tcp_pose"][2], -131.0)
        self.assertEqual(view1["after_z_move_tcp_pose"][2], -176.0)
        self.assertEqual(view2["view1_target_dy_mm"], -70.0)
        self.assertEqual(view2["commanded_dy_mm"], -70.0)
        self.assertEqual(view2["measured_view1_dy_mm"], -70.0)
        self.assertEqual(view2["y_error_mm"], 0.0)
        self.assertEqual(view2["target_tcp_pose"][2], view1_z)
        self.assertEqual(view2["actual_tcp_pose"][2], view1_z)
        self.assertEqual(result["view1_target_dy_mm"], 70.0)
        self.assertEqual(result["commanded_dy_mm"], 140.0)
        self.assertEqual(result["measured_view1_dy_mm"], 70.0)
        self.assertEqual(result["y_error_mm"], 0.0)
        self.assertEqual(result["target_tcp_pose"][2], view1_z)
        self.assertEqual(result["actual_tcp_pose"][2], view1_z)
        self.assertEqual(arm.pose[2], view1_z)
        self.assertAlmostEqual(result["target_y_mm"], view1_pose[1] + 70.0)
        self.assertEqual(waits, ["wait", "wait"])

    def test_roc_capture_height_matches_collection_wrapper(self) -> None:
        from detection.pro_handbook.thesis.storage_recognition_collection import (
            COLLECTION_CAPTURE_Z_RAISE_MM,
            _collection_capture_z_offset_mm,
        )

        storage = type("Storage", (), {"STORAGE_CAPTURE_Z_OFFSET_MM": -80.0})()
        self.assertEqual(
            COLLECTION_CAPTURE_Z_RAISE_MM,
            PAIRED_COLLECTION_CAPTURE_Z_RAISE_MM,
        )
        self.assertEqual(_collection_capture_z_offset_mm(storage), VIEW1_Z_OFFSET_MM)
        from storage.config import SECOND_CAPTURE_DY_MM

        self.assertEqual(SECOND_CAPTURE_DY_MM, VIEW2_DY_MM)
        self.assertEqual(-SECOND_CAPTURE_DY_MM, VIEW3_DY_FROM_VIEW1_MM)

    def test_approach_is_restricted_to_logged_no_roll_branch(self) -> None:
        arm = MockArm()
        motion = Verified1011MotionPrimitives(xarm=arm)
        result = motion.approach_target_without_roll(
            reach_target_xyz_mm=[441.0, -403.0, -97.0]
        )
        move_l = next(value for name, value in arm.calls if name == "moveL")
        self.assertEqual(move_l[0], [391.0, -403.0, -97.0, -3.12, 0.001, 3.14])
        self.assertEqual(move_l[1], {
            "velocity": APPROACH_VELOCITY_MM_S,
            "acceleration": APPROACH_ACCELERATION_MM_S2,
            "asynchronous": False,
        })
        relative = next(value for name, value in arm.calls if name == "moveL_relative")
        self.assertEqual(relative[0], [50.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertIs(result["apply_roll"], False)

    def test_source_helper_roll_branch_matches_4as8_formula(self) -> None:
        arm = MockArm()
        result = Verified1011MotionPrimitives(xarm=arm).approach_target_source_helper(
            reach_target_xyz_mm=[441.0, -403.0, -97.0],
            roll_offset_rad=0.2,
            apply_roll=True,
        )
        self.assertIs(result["apply_roll"], True)
        self.assertEqual(result["x_offset_mm"], -8.0)
        self.assertNotEqual(result["y_offset_mm"], 0.0)
        self.assertAlmostEqual(
            result["approach_target_tcp_pose"][3],
            -3.12 + 0.2 + result["roll_calibration_rad"],
        )

    def test_1410_spacer_deployment_branches_and_order(self) -> None:
        arm = MockArm()
        spacer = MockSpacer()
        sleeps: list[float] = []
        motion = Verified1011MotionPrimitives(
            xarm=arm, spacer=spacer, sleep=sleeps.append,
        )
        context = motion.deploy_spacer_1011(
            classification="triangular_left_tilted",
            spacer_required=True,
            spacer_command_angle_deg=102.26,
            right_arm_travel_y_mm=-44.59,
        )
        self.assertEqual(context.sp_lin_target_position, -123997)
        self.assertEqual(sleeps, [14.0])
        self.assertEqual(spacer.calls[0], {
            "method": "expand_sp_lin_right_tilted", "asynchronous": True,
        })
        self.assertEqual(spacer.calls[1], {
            "method": "rotate_spacer", "angle": 102.26,
        })
        relative = [v for n, v in arm.calls if n == "moveL_relative"][-1]
        self.assertEqual(relative[0][:5], [0.0, -44.59, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(relative[0][5], 0.10471975511965977)
        self.assertEqual(relative[1], {"asynchronous": False})

        arm2, spacer2, sleeps2 = MockArm(), MockSpacer(), []
        context2 = Verified1011MotionPrimitives(
            xarm=arm2, spacer=spacer2, sleep=sleeps2.append,
        ).deploy_spacer_1011(
            classification="triangular_right_tilted",
            spacer_required=True,
            spacer_command_angle_deg=100.0,
        )
        self.assertEqual(context2.sp_lin_target_position, -143997)
        self.assertEqual(sleeps2, [14.0, 0.3])
        self.assertEqual([c["method"] for c in spacer2.calls], [
            "expand_sp_lin", "rotate_spacer",
        ])

    def test_spacer_and_insertion_failures_stop_the_sequence(self) -> None:
        class BrokenSpacer(MockSpacer):
            def rotate_spacer(self, angle):
                super().rotate_spacer(angle)
                raise RuntimeError("mock SP_ROT failure")

        with self.assertRaisesRegex(RuntimeError, "simultaneous.*failed"):
            Verified1011MotionPrimitives(
                xarm=MockArm(), spacer=BrokenSpacer(), sleep=lambda _seconds: None,
            ).deploy_spacer_1011(
                classification="triangular_left_tilted",
                spacer_required=True,
                spacer_command_angle_deg=102.0,
                right_arm_travel_y_mm=-44.0,
            )

        arm = MockArm()
        motion = Verified1011MotionPrimitives(
            xarm=arm, spacer=MockSpacer(), sleep=lambda _seconds: None,
        )
        deployment = motion.deploy_spacer_1011(
            classification="triangular_right_tilted",
            spacer_required=True,
            spacer_command_angle_deg=100.0,
        )
        arm.absolute_ret = 1
        with self.assertRaisesRegex(RuntimeError, "pre-insert Yaw"):
            motion.intermediate_insert_1011(
                classification="triangular_right_tilted",
                deployment=deployment,
            )
        with self.assertRaisesRegex(Unverified1011Motion, "intermediate insertion"):
            motion.final_push_1011(spacer_required=True)

    def test_intermediate_insert_all_1410_branches(self) -> None:
        # image-left / physical-right: Yaw +6 was applied during deployment,
        # then +55 restores the pose saved before deployment at 40/40.
        arm = MockArm()
        motion = Verified1011MotionPrimitives(
            xarm=arm, spacer=MockSpacer(), sleep=lambda _seconds: None,
        )
        before = tuple(arm.pose)
        dep = motion.deploy_spacer_1011(
            classification="triangular_left_tilted", spacer_required=True,
            spacer_command_angle_deg=102.0, right_arm_travel_y_mm=-44.0,
        )
        result = motion.intermediate_insert_1011(
            classification="triangular_left_tilted", deployment=dep,
        )
        self.assertEqual((result["velocity_mm_s"], result["acceleration_mm_s2"]), (40.0, 40.0))
        self.assertAlmostEqual(result["target_tcp_pose"][0], 318.0)
        self.assertAlmostEqual(result["target_tcp_pose"][5], before[5])

        # image-right / physical-left: pre-Yaw -6 at 10/50, then +55/Yaw
        # restoration at 15/15.
        arm2 = MockArm()
        motion2 = Verified1011MotionPrimitives(
            xarm=arm2, spacer=MockSpacer(), sleep=lambda _seconds: None,
        )
        dep2 = motion2.deploy_spacer_1011(
            classification="triangular_right_tilted", spacer_required=True,
            spacer_command_angle_deg=100.0,
        )
        result2 = motion2.intermediate_insert_1011(
            classification="triangular_right_tilted", deployment=dep2,
        )
        absolute = [v for n, v in arm2.calls if n == "_moveL"]
        self.assertEqual(absolute[0][1:], (10.0, 50.0, False))
        self.assertEqual(absolute[1][1:], (15.0, 15.0, False))
        self.assertEqual((result2["velocity_mm_s"], result2["acceleration_mm_s2"]), (15.0, 15.0))

        arm3 = MockArm()
        motion3 = Verified1011MotionPrimitives(xarm=arm3)
        dep3 = motion3.deploy_spacer_1011(
            classification="direct_insert", spacer_required=False,
        )
        result3 = motion3.intermediate_insert_1011(
            classification="direct_insert", deployment=dep3,
        )
        self.assertEqual((result3["velocity_mm_s"], result3["acceleration_mm_s2"]), (40.0, 40.0))

    def test_sp_lin_requires_evidence_bearing_absolute_4003_result(self) -> None:
        spacer = MockSpacer()
        sleeps: list[float] = []
        motion = Verified1011MotionPrimitives(
            xarm=MockArm(), spacer=spacer,
            sleep=sleeps.append,
            sp_rot_zero_position=468,
            sp_rot_position_threshold=20,
            sp_rot_safety_confirmed=True,
        )
        deployment = motion.deploy_spacer_1011(
            classification="triangular_right_tilted", spacer_required=True,
            spacer_command_angle_deg=100.0,
        )
        motion.intermediate_insert_1011(
            classification="triangular_right_tilted", deployment=deployment,
        )
        motion.reset_sp_rot_1011()
        result = motion.retract_sp_lin_absolute_4003()
        self.assertEqual(result["worker_result"]["target_position"], SP_LIN_BACK_ABSOLUTE)
        self.assertEqual(sleeps, [14.0, 0.3, 1.7])
        self.assertEqual([call["method"] for call in spacer.calls], [
            "expand_sp_lin", "rotate_spacer", "reset_rot", "contract_sp_lin_2",
        ])

        bad = MockSpacer({
            "retraction_confirmed": True,
            "target_position": 4080,
            "measured_position": 4080,
            "position_tolerance": 150,
            "completion_method": "1011_absolute_position",
        })
        with self.assertRaisesRegex(RuntimeError, "not confirmed"):
            bad_motion = Verified1011MotionPrimitives(
                xarm=MockArm(), spacer=bad,
                sleep=lambda _seconds: None,
                sp_rot_zero_position=468,
                sp_rot_position_threshold=20,
                sp_rot_safety_confirmed=True,
            )
            bad_deployment = bad_motion.deploy_spacer_1011(
                classification="triangular_right_tilted", spacer_required=True,
                spacer_command_angle_deg=100.0,
            )
            bad_motion.intermediate_insert_1011(
                classification="triangular_right_tilted",
                deployment=bad_deployment,
            )
            bad_motion.reset_sp_rot_1011()
            bad_motion.retract_sp_lin_absolute_4003()

    def test_current_sp_rot_is_blocked_until_runtime_safety_is_confirmed(self) -> None:
        spacer = MockSpacer()
        motion = Verified1011MotionPrimitives(
            spacer=spacer,
            sleep=lambda _seconds: None,
            sp_rot_zero_position=408,
            sp_rot_position_threshold=50,
        )
        with self.assertRaisesRegex(Unverified1011Motion, "safe range are unconfirmed"):
            motion.reset_sp_rot_1011()
        self.assertEqual(spacer.calls, [])

    def test_final_push_failure_and_retreat_source_order(self) -> None:
        failed_arm = MockArm()
        failed_arm.relative_ret = 1
        failed_motion = Verified1011MotionPrimitives(xarm=failed_arm)
        failed_deployment = failed_motion.deploy_spacer_1011(
            classification="direct_insert", spacer_required=False,
        )
        # The intermediate command itself must succeed before reproducing the
        # historical final-push failure.
        failed_arm.relative_ret = 0
        failed_motion.intermediate_insert_1011(
            classification="direct_insert", deployment=failed_deployment,
        )
        failed_arm.relative_ret = 1
        with self.assertRaisesRegex(RuntimeError, "ret=1.*actual_dx_mm=0.000"):
            failed_motion.final_push_1011(spacer_required=False)

        arm = MockArm()
        motion = Verified1011MotionPrimitives(xarm=arm)
        deployment = motion.deploy_spacer_1011(
            classification="direct_insert", spacer_required=False,
        )
        motion.intermediate_insert_1011(
            classification="direct_insert", deployment=deployment,
        )
        result = motion.final_push_1011(spacer_required=False)
        self.assertEqual(result["command_dx_mm"], 100.0)
        relative = [v for n, v in arm.calls if n == "moveL_relative"][-1]
        self.assertEqual(relative[1], {
            "velocity": 15.0, "acceleration": 15.0, "asynchronous": False,
        })

        arm2 = MockArm()
        retreat = Verified1011MotionPrimitives(xarm=arm2)
        deployment2 = retreat.deploy_spacer_1011(
            classification="direct_insert", spacer_required=False,
        )
        retreat.intermediate_insert_1011(
            classification="direct_insert", deployment=deployment2,
        )
        retreat.final_push_1011(spacer_required=False)
        with self.assertRaises(Unverified1011Motion):
            retreat.post_release_retreat_1011(release_confirmed=False)
        call_count_before = len(arm2.calls)
        result2 = retreat.post_release_retreat_1011(release_confirmed=True)
        names = [name for name, _ in arm2.calls[call_count_before:]]
        self.assertEqual(names, ["get_tcp_pose", "_moveL", "moveJ_to_capture_right"])
        self.assertEqual(result2["retreat_dx_mm"], -50.0)
        self.assertEqual(result2["retreat_dz_mm"], -0.0)

    def test_full_live_sequence_remains_blocked_and_hand_is_not_exposed(self) -> None:
        motion = Verified1011MotionPrimitives(xarm=MockArm(), spacer=MockSpacer())
        with self.assertRaises(Unverified1011Motion):
            motion.execute_full_storage_motion()
        for prohibited in ("open", "grasp", "close"):
            self.assertFalse(hasattr(motion, prohibited), prohibited)


if __name__ == "__main__":
    unittest.main()
