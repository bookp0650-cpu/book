from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from Retrieval_integration_ROC import (
    _mask_geometry_observation,
    _resolve_shelf_side,
    calculate_roc_grasp_target,
    connect_roc_xarm,
    move_to_roc_capture_pose,
    prepare_roc_xarm_controller,
    run_capture_and_pca_roc,
    run_gt_mask_position_diagnostics_roc,
    run_retrieval_motion,
)


class _JointLogger:
    def __init__(self, events):
        self.events = events

    def set_phase(self, phase):
        self.events.append(f"phase:{phase}")

    def stop(self, result):
        self.events.append(f"joint_log:{result}")


class _Arm:
    def __init__(self, events):
        self.events = events
        self.pose = [400.0, 0.0, 300.0, 0.0, 0.0, 0.0]
        self.last_movej_joints = None

    def get_tcp_pose(self, is_radian=True):
        return list(self.pose)

    def _moveJ(self, joints, **kwargs):
        self.last_movej_joints = list(joints)
        self.pose = [400.0, 0.0, 300.0, 0.0, 0.0, 0.0]
        self.events.append("arm:direct_p3")
        return 0

    def _moveL(self, pose, **kwargs):
        self.pose = list(pose)
        self.events.append("arm:return_capture")
        return 0

    def move_to_target_xyz_and_roll(self, **kwargs):
        self.events.append("arm:approach")
        return 0

    def moveL_to_insert_right_with_current_monitor(self, **kwargs):
        self.events.append("arm:insert_right")
        return {"ok": True}

    def start_joint_current_log(self, **kwargs):
        return _JointLogger(self.events)

    def moveL_post_grasp_right(self):
        self.events.append("arm:pull_right")
        return 0

    def moveL_to_insert_left(self):
        self.events.append("arm:insert_left")
        return 0

    def moveL_post_grasp_left(self):
        self.events.append("arm:pull_left")
        return 0


class _HandApi:
    @staticmethod
    def open_until_width(hand, width, gravity=False):
        hand.append("hand:open_width")
        return hand

    @staticmethod
    def grasp(hand):
        hand.append("hand:grasp")

    @staticmethod
    def open_until_full(hand):
        hand.append("hand:release")
        return hand


class _StartupController:
    def __init__(self, owner):
        self.owner = owner

    def motion_enable(self, enable=True):
        self.owner.events.append(f"motion_enable:{enable}")
        self.owner.motion_enabled = bool(enable)
        return 0

    def set_mode(self, mode):
        self.owner.events.append(f"set_mode:{mode}")
        return 0

    def set_state(self, state):
        self.owner.events.append(f"set_state:{state}")
        self.owner.state = int(state)
        return 0


class _StartupArm:
    def __init__(self, *, state=4, err=0, warn=0):
        self.state = state
        self.err = err
        self.warn = warn
        self.events = ["connect"]
        self.motion_enabled = False
        self.pose = [400.0, 0.0, 300.0, 0.0, 0.0, 0.0]
        self.arm = _StartupController(self)

    def get_state(self):
        self.events.append("get_state")
        return self.state

    def get_err_warn(self):
        self.events.append("get_err_warn")
        return self.err, self.warn

    def get_tcp_pose(self, is_radian=True):
        self.events.append("get_tcp_pose")
        return list(self.pose)

class RocRetrievalLiveSequenceTest(unittest.TestCase):
    def test_shelf_side_is_resolved_without_ros_trigger_state(self):
        self.assertEqual(_resolve_shelf_side("1-1-2-1"), "right")
        self.assertEqual(_resolve_shelf_side("1-2-2-1"), "left")
        with self.assertRaisesRegex(ValueError, "bookshelf_ID format"):
            _resolve_shelf_side("invalid")

    def test_roc_connection_does_not_run_shared_constructor_policy(self):
        events = []

        class Wrapper:
            def __init__(self, *_args, **_kwargs):
                raise AssertionError("shared constructor must not run")

        class MoveTcp:
            def __init__(self, node):
                events.append("move_tcp_client")

        class Api:
            def __init__(self, host, is_radian=True):
                events.append("connect")

        arm = connect_roc_xarm(
            node=object(),
            host="mock",
            wrapper_class=Wrapper,
            move_tcp_client_class=MoveTcp,
            xarm_api_class=Api,
        )
        self.assertIsInstance(arm, Wrapper)
        self.assertEqual(events, ["move_tcp_client", "connect"])

    def test_startup_state_4_prepares_controller_then_capture_without_pose_change(self):
        arm = _StartupArm(state=4, err=0, warn=0)
        result = prepare_roc_xarm_controller(
            arm,
            assert_xarm_normal_fn=lambda candidate, _where: self.assertEqual(
                candidate.get_state(), 0
            ),
            sleep_fn=lambda _seconds: None,
        )
        arm.events.append("capture")
        expected = [
            "connect",
            "motion_enable:True",
            "set_mode:0",
            "set_state:0",
            "capture",
        ]
        cursor = -1
        for event in expected:
            cursor = arm.events.index(event, cursor + 1)
        self.assertEqual(result["tcp_pose_before"], result["tcp_pose_after"])
        self.assertEqual(result["tcp_pose_delta"], [0.0] * 6)
        forbidden = {
            "clean_error", "clean_warn", "init_motion", "capture_pose_motion",
            "lift", "retrieval_stage_wait",
        }
        self.assertTrue(forbidden.isdisjoint(arm.events))

    def test_startup_error_refuses_prepare_without_clean(self):
        arm = _StartupArm(state=4, err=10, warn=0)
        with self.assertRaisesRegex(RuntimeError, "refusing automatic clear"):
            prepare_roc_xarm_controller(
                arm,
                assert_xarm_normal_fn=lambda *_args: None,
                sleep_fn=lambda _seconds: None,
            )
        self.assertNotIn("motion_enable:True", arm.events)
        self.assertNotIn("clean_error", arm.events)

    def test_startup_warning_refuses_prepare_without_clean(self):
        arm = _StartupArm(state=4, err=0, warn=12)
        with self.assertRaisesRegex(RuntimeError, "refusing automatic clear"):
            prepare_roc_xarm_controller(
                arm,
                assert_xarm_normal_fn=lambda *_args: None,
                sleep_fn=lambda _seconds: None,
            )
        self.assertNotIn("motion_enable:True", arm.events)
        self.assertNotIn("clean_warn", arm.events)

    def test_startup_api_failure_does_not_continue(self):
        arm = _StartupArm(state=4, err=0, warn=0)

        def fail_set_mode(mode):
            arm.events.append(f"set_mode:{mode}")
            return 23

        arm.arm.set_mode = fail_set_mode
        with self.assertRaisesRegex(RuntimeError, r"set_mode\(0\) failed: code=23"):
            prepare_roc_xarm_controller(
                arm,
                assert_xarm_normal_fn=lambda *_args: None,
                sleep_fn=lambda _seconds: None,
            )
        self.assertNotIn("set_state:0", arm.events)
        self.assertNotIn("capture", arm.events)

    def test_one_trial_sequence_has_no_lift_init_or_stage_wait(self):
        events = []
        arm = _Arm(events)
        hand = events
        init_to_capture_base_pose = [
            400.0, 0.0, 300.0, 0.0, 0.0, 0.0
        ]

        def recognize():
            events.extend(["capture", "gt", "artificial_mask"])
            return 0.1, np.array([0.01, 0.02, 0.4]), 18.0, Path(tempfile.gettempdir())

        def confirm(*args, **kwargs):
            events.append("confirm")

        target = calculate_roc_grasp_target(
            arm=arm,
            recognize_fn=recognize,
            transform_fn=lambda _arm, p: p + np.array([400.0, 0.0, 0.0]),
            confirm_fn=confirm,
            event_sink=events.append,
        )
        outcome = run_retrieval_motion(
            arm=arm,
            hand=hand,
            hand_api=_HandApi,
            monitor=object(),
            side="right",
            target=target,
            capture_pose=[400.0, 0.0, 220.0, 0.0, 0.0, 0.0],
            base_capture_pose=init_to_capture_base_pose,
            base_capture_joints_rad=[0.0] * 7,
            safe_motion_fn=lambda fn, _monitor, _where: fn(),
            assert_xarm_normal_fn=lambda _arm, where: events.append(
                f"assert:{where}"
            ),
            sleep_fn=lambda seconds: events.append(f"sleep:{seconds:.1f}"),
            event_sink=events.append,
        )
        self.assertFalse(outcome.collision_detected)
        self.assertEqual(arm.pose, init_to_capture_base_pose)
        self.assertEqual(arm.last_movej_joints, [0.0] * 7)
        events.append("manual_y_n")

        expected = [
            "capture",
            "gt",
            "artificial_mask",
            "calculated_grasp_position",
            "confirm",
            "approach",
            "hand:open_width",
            "sleep:1.0",
            "arm:insert_right",
            "hand:grasp",
            "pull_out",
            "arm:pull_right",
            "sleep:1.0",
            "direct_return_to_init_to_capture_p3",
            "arm:direct_p3",
            "assert:after ROC retrieval direct p3 return",
            "hand:release",
            "sleep:3.0",
            "close_for_next_trial",
            "hand:grasp",
            "manual_y_n",
        ]
        cursor = -1
        for event in expected:
            cursor = events.index(event, cursor + 1)
        forbidden = {"lift", "init_pose", "home_pose", "retrieval_stage_wait"}
        self.assertTrue(forbidden.isdisjoint(events))

    def test_current_threshold_collision_retreats_then_restores_gripper(self):
        events = []

        class CollisionArm(_Arm):
            def moveL_to_insert_right_with_current_monitor(self, **kwargs):
                self.events.append("arm:insert_right")
                self.events.append("arm:safe_retreat")
                return {
                    "ok": False,
                    "reason": "current_threshold",
                    "j1_current": -4.215,
                    "j1_current_abs": 4.215,
                    "retry_target_pose": [400.0, 20.0, 220.0, 0.0, 0.0, 0.0],
                }

        progress = []
        outcome = run_retrieval_motion(
            arm=CollisionArm(events),
            hand=events,
            hand_api=_HandApi,
            monitor=object(),
            side="right",
            target={
                "robot_point_mm": [410.0, 20.0, 220.0],
                "adjusted_roll_rad": 0.0,
                "book_width_mm": 18.0,
                "shot_dir": Path(tempfile.gettempdir()),
            },
            capture_pose=[400.0, 0.0, 220.0, 0.0, 0.0, 0.0],
            base_capture_pose=[400.0, 0.0, 300.0, 0.0, 0.0, 0.0],
            base_capture_joints_rad=[0.0] * 7,
            safe_motion_fn=lambda fn, _monitor, _where: fn(),
            assert_xarm_normal_fn=lambda _arm, where: events.append(
                f"assert:{where}"
            ),
            sleep_fn=lambda _seconds: None,
            event_sink=events.append,
            collision_progress_fn=lambda values: progress.append(dict(values)),
        )

        self.assertTrue(outcome.collision_detected)
        self.assertLess(events.index("arm:safe_retreat"), events.index("hand:grasp"))
        self.assertEqual(events.count("hand:grasp"), 1)
        self.assertNotIn("pull_out", events)
        self.assertNotIn("hand:release", events)
        self.assertNotIn("arm:direct_p3", events)
        self.assertEqual(outcome.collision_metadata["collision_current_a"], 4.215)
        self.assertEqual(outcome.collision_metadata["collision_threshold_a"], 4.0)
        self.assertIs(outcome.collision_metadata["safe_retreat_completed"], True)
        self.assertIs(
            outcome.collision_metadata["gripper_restored_after_collision"],
            True,
        )
        self.assertIs(progress[0]["gripper_restored_after_collision"], False)
        self.assertIs(progress[-1]["gripper_restored_after_collision"], True)

    def test_release_is_blocked_if_base_capture_return_is_not_reached(self):
        events = []

        class BadReturnArm(_Arm):
            def __init__(self, arm_events):
                super().__init__(arm_events)
                self.pose = [400.0, 0.0, 220.0, 0.0, 0.0, 0.0]

            def _moveJ(self, joints, **kwargs):
                self.events.append("arm:direct_p3_failed")
                return 0

        with self.assertRaisesRegex(
            RuntimeError,
            "base retrieval capture-pose return error",
        ):
            run_retrieval_motion(
                arm=BadReturnArm(events),
                hand=events,
                hand_api=_HandApi,
                monitor=object(),
                side="right",
                target={
                    "robot_point_mm": [410.0, 20.0, 220.0],
                    "adjusted_roll_rad": 0.0,
                    "book_width_mm": 18.0,
                    "shot_dir": Path(tempfile.gettempdir()),
                },
                capture_pose=[400.0, 0.0, 220.0, 0.0, 0.0, 0.0],
                base_capture_pose=[400.0, 0.0, 300.0, 0.0, 0.0, 0.0],
                base_capture_joints_rad=[0.0] * 7,
                safe_motion_fn=lambda fn, _monitor, _where: fn(),
                assert_xarm_normal_fn=lambda *_args, **_kwargs: None,
                sleep_fn=lambda _seconds: None,
                event_sink=events.append,
            )
        self.assertIn("arm:direct_p3_failed", events)
        self.assertNotIn("hand:release", events)

    def test_collision_retreat_failure_stays_exception_and_does_not_grasp(self):
        events = []

        class RetreatFailureArm(_Arm):
            def moveL_to_insert_right_with_current_monitor(self, **kwargs):
                self.events.extend(["arm:insert_right", "collision_detected"])
                raise RuntimeError("mock safe retreat failure")

        with self.assertRaisesRegex(RuntimeError, "safe retreat failure"):
            run_retrieval_motion(
                arm=RetreatFailureArm(events),
                hand=events,
                hand_api=_HandApi,
                monitor=object(),
                side="right",
                target={
                    "robot_point_mm": [410.0, 20.0, 220.0],
                    "adjusted_roll_rad": 0.0,
                    "book_width_mm": 18.0,
                    "shot_dir": Path(tempfile.gettempdir()),
                },
                capture_pose=[400.0, 0.0, 220.0, 0.0, 0.0, 0.0],
                base_capture_pose=[400.0, 0.0, 300.0, 0.0, 0.0, 0.0],
                base_capture_joints_rad=[0.0] * 7,
                safe_motion_fn=lambda fn, _monitor, _where: fn(),
                assert_xarm_normal_fn=lambda *_args, **_kwargs: None,
                sleep_fn=lambda _seconds: None,
                event_sink=events.append,
            )
        self.assertNotIn("hand:grasp", events)

    def test_collision_gripper_failure_stays_exception_and_incomplete(self):
        events = []

        class CollisionArm(_Arm):
            def moveL_to_insert_right_with_current_monitor(self, **kwargs):
                self.events.extend(["arm:insert_right", "arm:safe_retreat"])
                return {
                    "ok": False,
                    "reason": "current_threshold",
                    "j1_current_abs": 4.215,
                }

        class FailingHandApi(_HandApi):
            @staticmethod
            def grasp(hand):
                hand.append("hand:grasp_failed")
                raise RuntimeError("mock Dynamixel failure")

        progress = []
        with self.assertRaisesRegex(RuntimeError, "failed to restore gripper"):
            run_retrieval_motion(
                arm=CollisionArm(events),
                hand=events,
                hand_api=FailingHandApi,
                monitor=object(),
                side="right",
                target={
                    "robot_point_mm": [410.0, 20.0, 220.0],
                    "adjusted_roll_rad": 0.0,
                    "book_width_mm": 18.0,
                    "shot_dir": Path(tempfile.gettempdir()),
                },
                capture_pose=[400.0, 0.0, 220.0, 0.0, 0.0, 0.0],
                base_capture_pose=[400.0, 0.0, 300.0, 0.0, 0.0, 0.0],
                base_capture_joints_rad=[0.0] * 7,
                safe_motion_fn=lambda fn, _monitor, _where: fn(),
                assert_xarm_normal_fn=lambda *_args, **_kwargs: None,
                sleep_fn=lambda _seconds: None,
                event_sink=events.append,
                collision_progress_fn=lambda values: progress.append(dict(values)),
            )
        self.assertLess(
            events.index("arm:safe_retreat"),
            events.index("hand:grasp_failed"),
        )
        self.assertIs(progress[-1]["safe_retreat_completed"], True)
        self.assertIs(progress[-1]["gripper_restored_after_collision"], False)

    def test_non_collision_insert_failure_stays_exception(self):
        events = []

        class TimeoutArm(_Arm):
            def moveL_to_insert_right_with_current_monitor(self, **kwargs):
                self.events.append("arm:insert_right")
                return {"ok": False, "reason": "timeout"}

        with self.assertRaisesRegex(RuntimeError, "right insertion failed"):
            run_retrieval_motion(
                arm=TimeoutArm(events),
                hand=events,
                hand_api=_HandApi,
                monitor=object(),
                side="right",
                target={
                    "robot_point_mm": [410.0, 20.0, 220.0],
                    "adjusted_roll_rad": 0.0,
                    "book_width_mm": 18.0,
                    "shot_dir": Path(tempfile.gettempdir()),
                },
                capture_pose=[400.0, 0.0, 220.0, 0.0, 0.0, 0.0],
                base_capture_pose=[400.0, 0.0, 300.0, 0.0, 0.0, 0.0],
                base_capture_joints_rad=[0.0] * 7,
                safe_motion_fn=lambda fn, _monitor, _where: fn(),
                assert_xarm_normal_fn=lambda *_args, **_kwargs: None,
                sleep_fn=lambda _seconds: None,
                event_sink=events.append,
            )
        self.assertNotIn("hand:grasp", events)

    def test_left_motion_uses_existing_left_insert_and_pull(self):
        events = []
        arm = _Arm(events)
        run_retrieval_motion(
            arm=arm,
            hand=events,
            hand_api=_HandApi,
            monitor=object(),
            side="left",
            target={
                "robot_point_mm": [410.0, 20.0, 220.0],
                "adjusted_roll_rad": 0.0,
                "book_width_mm": 18.0,
                "shot_dir": Path(tempfile.gettempdir()),
            },
            capture_pose=[400.0, 0.0, 220.0, 0.0, 0.0, 0.0],
            base_capture_pose=[400.0, 0.0, 300.0, 0.0, 0.0, 0.0],
            base_capture_joints_rad=[0.0] * 7,
            safe_motion_fn=lambda fn, _monitor, _where: fn(),
            assert_xarm_normal_fn=lambda *_args, **_kwargs: None,
            sleep_fn=lambda _seconds: None,
            event_sink=events.append,
        )
        self.assertLess(events.index("arm:insert_left"), events.index("hand:grasp"))
        self.assertLess(events.index("hand:grasp"), events.index("arm:pull_left"))
        self.assertLess(events.index("arm:pull_left"), events.index("arm:direct_p3"))
        self.assertLess(events.index("arm:direct_p3"), events.index("hand:release"))

    def test_capture_setup_moves_to_capture_then_applies_storage_z_offset(self):
        events = []
        init_to_capture_base = [
            263.2435,
            -450.755493,
            -51.01363,
            -3.12104,
            0.001007,
            3.140004,
        ]

        class CaptureArm:
            def __init__(self):
                self.pose = [400.0, 10.0, 300.0, 0.1, 0.2, 0.3]
                self.waypoint_joints_deg = []

            def _moveJ(self, joints, **kwargs):
                joints_deg = np.degrees(np.asarray(joints)).tolist()
                self.waypoint_joints_deg.append(joints_deg)
                events.append(f"arm:init_waypoint:{len(self.waypoint_joints_deg)}")
                if np.allclose(
                    joints_deg,
                    [88.2, -55.2, 171.3, 65.1, 40.1, 11.6, 44.4],
                ):
                    self.pose = list(init_to_capture_base)
                return 0

            def _moveL(self, pose, **kwargs):
                events.append("arm:z_only_capture_pose")
                self.pose = list(pose)
                return 0

            def get_tcp_pose(self, is_radian=True):
                return list(self.pose)

        capture_arm = CaptureArm()
        result = move_to_roc_capture_pose(
            arm=capture_arm,
            monitor=object(),
            safe_motion_fn=lambda fn, _monitor, _where: fn(),
            assert_xarm_normal_fn=lambda *_args, **_kwargs: None,
            z_offset_mm=-80.0,
            input_fn=lambda _prompt: events.append("operator_enter") or "",
            event_sink=events.append,
        )
        expected = [
            "operator_enter",
            "direct_moveJ_to_init_to_capture_p3",
            "arm:init_waypoint:1",
            "apply_storage_capture_z_offset",
            "arm:z_only_capture_pose",
        ]
        cursor = -1
        for event in expected:
            cursor = events.index(event, cursor + 1)
        self.assertEqual(events.count("init_to_capture_waypoint:p0"), 0)
        self.assertEqual(events.count("init_to_capture_waypoint:p1"), 0)
        self.assertEqual(events.count("init_to_capture_waypoint:p2"), 0)
        self.assertEqual(events.count("direct_moveJ_to_init_to_capture_p3"), 1)
        self.assertEqual(events.count("arm:init_waypoint:1"), 1)
        self.assertEqual(len(capture_arm.waypoint_joints_deg), 1)
        self.assertTrue(
            np.allclose(
                capture_arm.waypoint_joints_deg[0],
                [88.2, -55.2, 171.3, 65.1, 40.1, 11.6, 44.4],
            )
        )
        base = np.asarray(result["base_capture_pose"])
        capture = np.asarray(result["capture_pose"])
        self.assertTrue(np.array_equal(base, np.asarray(init_to_capture_base)))
        self.assertEqual(capture[0], base[0])
        self.assertEqual(capture[1], base[1])
        self.assertEqual(capture[2], base[2] - 80.0)
        self.assertEqual(capture[3], base[3])
        self.assertEqual(capture[4], base[4])
        self.assertEqual(capture[5], base[5])
        self.assertEqual(
            result["base_pose_source"],
            "init_to_capture p3 direct MoveJ measured TCP",
        )
        self.assertEqual(result["z_offset_mm"], -80.0)
        self.assertEqual(
            result["z_offset_source"],
            "storage.config.STORAGE_CAPTURE_Z_OFFSET_MM",
        )

    def test_capture_path_uses_artificial_mask_directly_without_reselection(self):
        events = []
        with tempfile.TemporaryDirectory() as temporary:
            shot_dir = Path(temporary) / "shot"

            def capture(path):
                events.append("capture")
                return None, None, object(), 0.001, {}

            def prepare(path):
                events.extend(["gt", "artificial_mask"])
                return np.ones((2, 2), dtype=bool)

            def downstream(path, mask, **kwargs):
                events.extend(["selected_mask_direct", "depth_pca", "grasp_position"])
                self.assertTrue(np.asarray(mask).all())
                return {
                    "roll_rad": 0.0,
                    "point_3d": [0.01, 0.02, 0.40],
                    "pred_book_width_mm": 18.0,
                }

            result = run_capture_and_pca_roc(
                roc_live_module=object(),
                shot_dir=shot_dir,
                capture_fn=capture,
                selected_mask_fn=prepare,
                downstream_fn=downstream,
                result_context_fn=lambda _path: events.append("result_context"),
                captures_dir=temporary,
            )

        self.assertEqual(
            events,
            [
                "capture",
                "gt",
                "artificial_mask",
                "selected_mask_direct",
                "depth_pca",
                "grasp_position",
                "result_context",
            ],
        )
        self.assertEqual(result[1].tolist(), [0.01, 0.02, 0.4])

    def test_capture_diagnostics_sink_observes_without_changing_return(self):
        observed = []
        with tempfile.TemporaryDirectory() as temporary:
            result = run_capture_and_pca_roc(
                roc_live_module=object(),
                shot_dir=Path(temporary) / "shot",
                capture_fn=lambda _path: (None, None, "intr", 0.001, {}),
                selected_mask_fn=lambda _path: np.asarray(
                    [[True, False], [False, True]]
                ),
                downstream_fn=lambda _path, _mask, **_kwargs: {
                    "roll_rad": 0.2,
                    "point_3d": [0.01, 0.02, 0.40],
                    "pred_book_width_mm": 18.0,
                },
                result_context_fn=lambda _path: None,
                diagnostics_sink=lambda **values: observed.append(values),
                captures_dir=temporary,
            )
        self.assertEqual(result[0], 0.2)
        self.assertEqual(result[1].tolist(), [0.01, 0.02, 0.4])
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0]["result"]["point_3d"], [0.01, 0.02, 0.4])
        self.assertTrue(observed[0]["selected_mask"][0, 0])

    def test_gt_diagnostics_are_isolated_from_artificial_shot(self):
        with tempfile.TemporaryDirectory() as temporary:
            shot = Path(temporary) / "shot"
            shot.mkdir()
            rgb = np.zeros((3, 4, 3), dtype=np.uint8)
            depth = np.arange(12, dtype=np.uint16).reshape(3, 4)
            cv2.imwrite(str(shot / "after_init_rgb.png"), rgb)
            np.save(shot / "after_init_depth.npy", depth)
            calls = []

            def downstream(path, mask, **kwargs):
                calls.append((Path(path), np.asarray(mask).copy(), dict(kwargs)))
                return {"point_3d": [0.0, 0.0, 0.4]}

            result, gt_dir = run_gt_mask_position_diagnostics_roc(
                shot_dir=shot,
                gt_mask=np.ones((3, 4), dtype=bool),
                intr="intr",
                depth_scale=0.001,
                downstream_fn=downstream,
            )
            self.assertEqual(result["point_3d"], [0.0, 0.0, 0.4])
            self.assertEqual(gt_dir, shot / "position_diagnostics" / "gt_geometry")
            self.assertNotEqual(calls[0][0], shot)
            self.assertTrue(np.array_equal(calls[0][1], np.ones((3, 4), bool)))
            self.assertTrue(
                np.array_equal(
                    np.load(gt_dir / "after_init_depth.npy", allow_pickle=False),
                    depth,
                )
            )

    def test_mask_geometry_observation_reports_exact_target_pixel_depth(self):
        with tempfile.TemporaryDirectory() as temporary:
            shot = Path(temporary)
            raw = np.asarray([[400, 401], [402, 403]], dtype=np.uint16)
            used = np.asarray([[0, 401], [0, 0]], dtype=np.uint16)
            np.save(shot / "after_init_depth.npy", raw)
            np.save(
                shot / "refine_only_median_depth_filter_depth_masked.npy",
                used,
            )
            cv2.imwrite(
                str(shot / "selected_mask_refined.png"),
                np.asarray([[0, 255], [0, 0]], dtype=np.uint8),
            )
            (shot / "camera_params.json").write_text(
                json.dumps(
                    {
                        "fx": 100.0,
                        "fy": 100.0,
                        "ppx": 0.0,
                        "ppy": 0.0,
                        "depth_scale": 0.001,
                    }
                ),
                encoding="utf-8",
            )
            result = {
                "target_uv": [1, 0],
                "point_3d": [0.00401, 0.0, 0.401],
                "roll_rad": 0.25,
                "pixel_width": 12.5,
                "pred_book_width_mm": 20.0,
            }
            observed = _mask_geometry_observation(result, shot)
            self.assertEqual(observed["2d_grasp_u"], 1)
            self.assertEqual(observed["2d_grasp_v"], 0)
            self.assertEqual(observed["depth_raw"], 401.0)
            self.assertEqual(observed["depth_used"], 401.0)
            self.assertTrue(
                np.allclose(
                    observed["camera_minus_pixel_deprojection_mm"],
                    [0.0, 0.0, 0.0],
                )
            )

    def test_xarm_approach_diagnostics_use_exact_command_and_actual_pose(self):
        from xarm7.control.xarm7 import XArm7

        arm = object.__new__(XArm7)
        commanded = []
        diagnostics = []
        poses = iter(
            (
                [100.0, 200.0, 300.0, 0.1, 0.2, 0.3],
                [405.0, -298.0, 220.5, 0.19, 0.2, 0.3],
            )
        )
        arm.get_tcp_pose = lambda is_radian=True: list(next(poses))

        def move_l(pose, **_kwargs):
            commanded.append(list(pose))
            return 0

        arm._moveL = move_l
        result = arm.move_to_target_xyz_and_roll(
            p_robot_mm=np.asarray([410.0, -300.0, 220.0]),
            d_roll_rad=0.1,
            side="left",
            sleep_s=0.0,
            diagnostic_callback=lambda values: diagnostics.append(values),
        )
        self.assertEqual(result, 0)
        self.assertEqual(commanded, [[400.0, -300.0, 220.0, 0.2, 0.2, 0.3]])
        self.assertEqual(diagnostics[0]["commanded_tcp_pose"], commanded[0])
        self.assertEqual(
            diagnostics[0]["actual_tcp_pose_after_motion"],
            [405.0, -298.0, 220.5, 0.19, 0.2, 0.3],
        )
        self.assertTrue(
            np.allclose(
                diagnostics[0]["command_minus_actual"]["position_mm"],
                [-5.0, -2.0, -0.5],
            )
        )

    def test_roc_source_has_no_sdk_incompatible_motion_enable_getter(self):
        source = inspect.getsource(__import__("Retrieval_integration_ROC"))
        self.assertNotIn("get_motion_enable", source)
        self.assertNotIn("is_motion_enabled", source)


if __name__ == "__main__":
    unittest.main()
