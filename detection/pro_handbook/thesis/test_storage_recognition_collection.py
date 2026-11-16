from __future__ import annotations

import ast
import inspect
import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

from detection.pro_handbook.thesis import storage_recognition_collection as target


@dataclass
class FakeCandidate:
    label: str
    capture_index: int
    result: tuple | None
    capture_tcp_pose: tuple | None
    shot_dir: str | None
    recognition_error: str | None = None
    decision: object | None = None
    physical_bottleneck_mm: float | None = None
    selected_space_width_info: dict | None = None
    planning_error: str | None = None

    @property
    def usable(self) -> bool:
        return bool(
            self.result is not None
            and self.recognition_error is None
            and self.decision is not None
            and self.capture_tcp_pose is not None
            and self.physical_bottleneck_mm is not None
        )

    @property
    def failure_reason(self) -> str:
        return "usable" if self.usable else "mock unusable"


class FakeArm:
    error_code = 0
    warn_code = 0

    def __init__(self) -> None:
        self.moving_results: list[bool] = []

    def get_is_moving(self):
        if self.moving_results:
            return self.moving_results.pop(0)
        return False


class FakeXArm:
    def __init__(self) -> None:
        self.arm = FakeArm()
        self.pose = np.zeros(6, dtype=np.float64)
        self.calls: list[tuple] = []

    def moveJ_to_capture_right_strage(self, asynchronous=False):
        self.calls.append(("reference", asynchronous))
        self.pose[:] = 0.0
        return 0

    def moveL_z_offset(self, z_offset, asynchronous=False):
        self.calls.append(("z", float(z_offset), asynchronous))
        self.pose[2] += float(z_offset)
        return 0

    def moveL_y_offset(self, value, velocity, acceleration, asynchronous=True):
        self.calls.append(
            ("y", float(value), float(velocity), float(acceleration), asynchronous)
        )
        self.pose[1] += float(value)
        self.arm.moving_results[:] = [True, False]
        return 0

    def get_tcp_pose(self, is_radian=True):
        return self.pose.tolist()

    def get_state(self):
        return 0


class FakeCameraSession:
    def __init__(self, *, fail_start: bool = False) -> None:
        self.start_count = 0
        self.stop_count = 0
        self.is_started = False
        self.ever_started = False
        self.fail_start = fail_start

    def start(self):
        if self.is_started:
            raise RuntimeError("persistent RealSense session is already started")
        if self.ever_started:
            raise RuntimeError("persistent RealSense session cannot be restarted")
        self.start_count += 1
        if self.fail_start:
            raise RuntimeError("mock RealSense start failure")
        self.is_started = True
        self.ever_started = True

    def stop(self):
        self.stop_count += 1
        self.is_started = False


class FakeHand:
    def __init__(self, events: list[str] | None = None) -> None:
        self.calls: list[str] = []
        self.events = events

    def open_until_full(self, asynchronous=False):
        self.calls.append("open")
        if self.events is not None:
            self.events.append("hand:open")

    def grasp(self):
        self.calls.append("grasp")
        if self.events is not None:
            self.events.append("hand:grasp")


class FakeStorage:
    STORAGE_CAPTURE_Z_OFFSET_MM = -80.0
    STORAGE_TARGET_3D_MODE = "depth_ref"
    SECOND_CAPTURE_DY_MM = -70.0
    CAPTURE_SHIFT_VELOCITY_MM_S = 40.0
    CAPTURE_SHIFT_ACCELERATION_MM_S2 = 40.0
    THIRD_CAPTURE_VELOCITY_MM_S = 40.0
    THIRD_CAPTURE_ACCELERATION_MM_S2 = 40.0
    STORAGE_SETTLE_AFTER_GRASP_SEC = 0.0
    STORAGE_SETTLE_AFTER_MOVE_SEC = 0.0
    StorageCaptureCandidate = FakeCandidate

    def __init__(self, usable_by_view: dict[str, bool] | None = None) -> None:
        self.usable_by_view = usable_by_view or {
            "view1": True,
            "view2": True,
            "view3": True,
        }
        self.selection_logs: list[tuple] = []
        self.capture_kwargs: list[dict] = []
        self.capture_sessions: list[FakeCameraSession] = []

    @staticmethod
    def storage_geometry_run_kwargs():
        return {
            "target_3d_mode": "depth_ref",
            "crop_y_min": 120,
        }

    @staticmethod
    def _is_retryable_storage_recognition_error(_exc):
        return True

    @staticmethod
    def _latest_capture_shot_dir(view_dir):
        candidates = sorted(Path(view_dir).glob("shot_*"))
        return str(candidates[-1]) if candidates else None

    def evaluate_storage_capture_candidate(
        self, *, label, capture_index, result, capture_tcp_pose
    ):
        usable = bool(self.usable_by_view[label])
        return FakeCandidate(
            label=label,
            capture_index=capture_index,
            result=result,
            capture_tcp_pose=capture_tcp_pose,
            shot_dir=result[2]["shot_dir"],
            decision=(
                SimpleNamespace(classification="rectangular") if usable else None
            ),
            physical_bottleneck_mm=20.0 if usable else None,
            selected_space_width_info=(
                {"row_width_max_mm": 25.0} if usable else None
            ),
        )

    @staticmethod
    def log_storage_space_classification(*_args, **_kwargs):
        return None

    @staticmethod
    def log_storage_capture_candidate(*_args, **_kwargs):
        return None

    def select_best_storage_capture(self, candidates):
        usable = [candidate for candidate in candidates if candidate.usable]
        return usable[-1], "mock current selection"

    def log_two_view_selection(self, candidates, selected, reason):
        self.selection_logs.append((len(candidates), selected.label, reason))


def make_run_capture(storage: FakeStorage, events: list[str] | None = None):
    colors = {"view1": 11, "view2": 22, "view3": 33}

    def run_capture(
        *,
        out_dir,
        after_capture_callback,
        show_debug_images,
        target_3d_mode,
        camera_session,
        **recognition_kwargs,
    ):
        del show_debug_images
        storage.capture_sessions.append(camera_session)
        storage.capture_kwargs.append(dict(recognition_kwargs))
        view_id = Path(out_dir).name
        if events is not None:
            condition = (
                "without_HeldBook"
                if "without_HeldBook" in Path(out_dir).parts
                else "with_HeldBook"
            )
            events.append(f"capture:{condition}:{view_id}")
        shot_dir = Path(out_dir) / f"shot_{view_id}"
        shot_dir.mkdir(parents=True, exist_ok=False)
        rgb = np.full((4, 6, 3), colors[view_id], dtype=np.uint8)
        np.save(shot_dir / "input_rgb.npy", rgb, allow_pickle=False)
        Image.fromarray(rgb, mode="RGB").save(
            shot_dir / "final_space_overlay.png"
        )
        after_capture_callback()
        return (
            0.0,
            np.asarray([0.0, 0.0, 1.0]),
            {
                "shot_dir": str(shot_dir),
                "selected_space_id": int(view_id[-1]),
                "target_3d_mode": target_3d_mode,
                "mock_usable": storage.usable_by_view[view_id],
            },
        )

    return run_capture


def fake_correction(metadata, target_point, *, space_type):
    updated = dict(metadata)
    updated["correction_applied"] = True
    updated["space_type"] = space_type
    return np.asarray(target_point), updated


def fake_load_rgb(shot_dir: Path) -> np.ndarray:
    return np.load(Path(shot_dir) / "input_rgb.npy", allow_pickle=False)


class StorageRecognitionCollectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.patchers = [
            mock.patch.object(target, "OUTPUT_ROOT", root),
            mock.patch.object(target, "WITHOUT_ROOT", root / "without_HeldBook"),
            mock.patch.object(target, "WITH_ROOT", root / "with_HeldBook"),
            mock.patch.object(target, "CVAT_ROOT", root / "cvat"),
            mock.patch.object(
                target,
                "CVAT_OVERLAY_ROOT",
                root / "cvat" / "final_space_overlay",
            ),
        ]
        for patcher in self.patchers:
            patcher.start()

    def tearDown(self) -> None:
        for patcher in reversed(self.patchers):
            patcher.stop()
        self.temp.cleanup()

    def test_two_view_selection_and_selected_artifacts(self):
        storage = FakeStorage()
        camera = FakeCameraSession()
        xarm = FakeXArm()
        sleeps: list[float] = []
        outcome = target.run_recognition_condition(
            condition="without_HeldBook",
            scene_id=1,
            scene_dir=target.WITHOUT_ROOT / "scene_0001",
            xarm7=xarm,
            camera_session_factory=lambda: camera,
            storage=storage,
            run_capture=make_run_capture(storage),
            apply_selected_correction=fake_correction,
            load_saved_capture_rgb=fake_load_rgb,
            settle_sleep=sleeps.append,
        )

        self.assertEqual(outcome.selected_view, "view2")
        self.assertFalse(outcome.view3_used)
        self.assertEqual(camera.start_count, 1)
        self.assertEqual(camera.stop_count, 1)
        self.assertEqual(sleeps, [0.0, 0.0])
        self.assertTrue((outcome.scene_dir / "view1" / "shot_view1").is_dir())
        self.assertTrue((outcome.scene_dir / "view2" / "shot_view2").is_dir())
        self.assertFalse((outcome.scene_dir / "view3").exists())
        selected = np.asarray(Image.open(outcome.selected_rgb_path))
        self.assertTrue(np.all(selected == 22))
        aggregate = np.asarray(Image.open(target.WITHOUT_ROOT / "RGB" / "0001.png"))
        self.assertTrue(np.array_equal(aggregate, selected))
        self.assertEqual(len(storage.capture_kwargs), 2)
        self.assertTrue(
            all(item["held_book_detection_enabled"] for item in storage.capture_kwargs)
        )
        self.assertTrue(
            all(
                not item["held_book_effects_for_ransac"]
                and not item["held_book_effects_for_space_candidates"]
                for item in storage.capture_kwargs
            )
        )
        metadata = json.loads(
            (outcome.scene_dir / "scene_metadata.json").read_text(encoding="utf-8")
        )
        self.assertFalse(metadata["insertion_executed"])
        self.assertFalse(metadata["spacer_motion_executed"])
        self.assertFalse(metadata["shelf_release_executed"])
        view_definition = metadata["view_definition"]
        self.assertEqual(view_definition["base_storage_capture_z_offset_mm"], -80.0)
        self.assertEqual(view_definition["collection_z_raise_from_base_mm"], 35.0)
        self.assertEqual(view_definition["planned_capture_z_offset_mm"], -45.0)
        self.assertEqual(view_definition["commanded_capture_z_offset_mm"], -45.0)
        self.assertEqual(view_definition["measured_z_delta_after_move_mm"], -45.0)
        self.assertEqual(
            [view["capture_tcp_pose"][2] for view in metadata["views"]],
            [-45.0, -45.0],
        )
        self.assertEqual(
            metadata["selected_capture_tcp_pose"],
            metadata["coordinate_transform_capture_tcp_pose"],
        )
        self.assertTrue(metadata["capture_pose_available_for_coordinate_transform"])
        self.assertFalse(metadata["coordinate_transform_executed"])
        self.assertEqual(
            [call for call in xarm.calls if call[0] == "z"],
            [("z", -45.0, False)],
        )
        self.assertEqual(storage.STORAGE_CAPTURE_Z_OFFSET_MM, -80.0)

    def test_view3_only_when_first_two_are_unusable(self):
        storage = FakeStorage(
            {"view1": False, "view2": False, "view3": True}
        )
        xarm = FakeXArm()
        sleeps: list[float] = []
        camera = FakeCameraSession()
        outcome = target.run_recognition_condition(
            condition="with_HeldBook",
            scene_id=2,
            scene_dir=target.WITH_ROOT / "scene_0002",
            xarm7=xarm,
            camera_session_factory=lambda: camera,
            storage=storage,
            run_capture=make_run_capture(storage),
            apply_selected_correction=fake_correction,
            load_saved_capture_rgb=fake_load_rgb,
            settle_sleep=sleeps.append,
        )
        self.assertEqual(outcome.selected_view, "view3")
        self.assertTrue(outcome.view3_used)
        self.assertEqual(sleeps, [0.0, 0.0, 0.0])
        self.assertTrue((outcome.scene_dir / "view3" / "shot_view3").is_dir())
        self.assertEqual(camera.start_count, 1)
        self.assertEqual(camera.stop_count, 1)
        self.assertEqual(storage.capture_sessions, [camera, camera, camera])
        self.assertTrue(
            all(item["held_book_effects_for_ransac"] for item in storage.capture_kwargs)
        )
        metadata = json.loads(
            (outcome.scene_dir / "scene_metadata.json").read_text(encoding="utf-8")
        )
        poses = {
            view["view_id"]: view["capture_tcp_pose"]
            for view in metadata["views"]
        }
        self.assertEqual(
            [poses[name][2] for name in ("view1", "view2", "view3")],
            [-45.0, -45.0, -45.0],
        )
        self.assertEqual(
            [poses[name][1] for name in ("view1", "view2", "view3")],
            [0.0, -70.0, 70.0],
        )
        self.assertEqual(
            [call for call in xarm.calls if call[0] == "z"],
            [("z", -45.0, False)],
        )

    def test_scene_pair_switches_hand_and_publishes_matched_cvat_files(self):
        storage = FakeStorage()
        events: list[str] = []
        hand = FakeHand(events)
        prompts: list[str] = []
        camera_sessions: list[FakeCameraSession] = []

        def camera_session_factory():
            session = FakeCameraSession()
            camera_sessions.append(session)
            return session

        def input_fn(message):
            prompts.append(message)
            events.append(f"prompt:{message}")
            return ""

        without_outcome, with_outcome = target.run_scene_pair(
            scene_id=12,
            end_scene=50,
            xarm7=FakeXArm(),
            hand_worker=hand,
            camera_session_factory=camera_session_factory,
            storage=storage,
            run_capture=make_run_capture(storage, events),
            apply_selected_correction=fake_correction,
            load_saved_capture_rgb=fake_load_rgb,
            input_fn=input_fn,
            settle_sleep=lambda _seconds: None,
        )

        self.assertEqual(hand.calls, ["open", "grasp", "open"])
        self.assertEqual(len(camera_sessions), 2)
        self.assertIsNot(camera_sessions[0], camera_sessions[1])
        self.assertEqual(
            [(item.start_count, item.stop_count) for item in camera_sessions],
            [(1, 1), (1, 1)],
        )
        self.assertEqual(
            storage.capture_sessions,
            [camera_sessions[0], camera_sessions[0], camera_sessions[1], camera_sessions[1]],
        )
        self.assertEqual(len(prompts), 5)
        set_book_prompt = next(
            index
            for index, event in enumerate(events)
            if event.startswith("prompt:Set the held book")
        )
        grasp = events.index("hand:grasp")
        first_with_capture = events.index("capture:with_HeldBook:view1")
        self.assertLess(set_book_prompt, grasp)
        self.assertLess(grasp, first_with_capture)
        self.assertTrue(
            all(
                not event.startswith("capture:with_HeldBook")
                for event in events[: grasp + 1]
            )
        )
        self.assertEqual(without_outcome.scene_id, with_outcome.scene_id)
        without_metadata = json.loads(
            (without_outcome.scene_dir / "scene_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        with_metadata = json.loads(
            (with_outcome.scene_dir / "scene_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        planned_keys = (
            "reference_motion",
            "base_storage_capture_z_offset_mm",
            "collection_z_raise_from_base_mm",
            "planned_capture_z_offset_mm",
            "planned_view2_y_offset_from_view1_mm",
            "planned_view3_y_offset_from_view1_mm",
        )
        self.assertEqual(
            {key: without_metadata["view_definition"][key] for key in planned_keys},
            {key: with_metadata["view_definition"][key] for key in planned_keys},
        )
        self.assertEqual(
            [view["capture_tcp_pose"] for view in without_metadata["views"]],
            [view["capture_tcp_pose"] for view in with_metadata["views"]],
        )
        self.assertEqual(
            without_metadata["view_definition"]["planned_capture_z_offset_mm"],
            -45.0,
        )
        for name, expected in (("wo0012.png", 22), ("w0012.png", 22)):
            rgb = np.asarray(Image.open(target.CVAT_ROOT / name))
            overlay = np.asarray(Image.open(target.CVAT_OVERLAY_ROOT / name))
            self.assertTrue(np.all(rgb == expected))
            self.assertTrue(np.all(overlay == expected))

    def test_scene_pair_cannot_capture_with_before_switch_confirmation(self):
        storage = FakeStorage()
        events: list[str] = []
        hand = FakeHand(events)
        replies = iter(("", "", "q"))

        def input_fn(message):
            events.append(f"prompt:{message}")
            return next(replies)

        with self.assertRaises(target.UserRequestedStop):
            target.run_scene_pair(
                scene_id=13,
                end_scene=50,
                xarm7=FakeXArm(),
                hand_worker=hand,
                camera_session_factory=FakeCameraSession,
                storage=storage,
                run_capture=make_run_capture(storage, events),
                apply_selected_correction=fake_correction,
                load_saved_capture_rgb=fake_load_rgb,
                input_fn=input_fn,
                settle_sleep=lambda _seconds: None,
            )

        self.assertEqual(hand.calls, ["open"])
        self.assertTrue((target.CVAT_ROOT / "wo0013.png").is_file())
        self.assertFalse((target.CVAT_ROOT / "w0013.png").exists())
        self.assertFalse((target.WITH_ROOT / "scene_0013").exists())
        self.assertFalse(
            any(event.startswith("capture:with_HeldBook") for event in events)
        )

    def test_regression_without_stop_then_with_uses_fresh_nonrestartable_session(self):
        """Reproduce the live switch that failed when one session was reused."""
        legacy_shared_session = FakeCameraSession()
        legacy_shared_session.start()
        legacy_shared_session.stop()
        with self.assertRaisesRegex(
            RuntimeError,
            "persistent RealSense session cannot be restarted",
        ):
            legacy_shared_session.start()

        storage = FakeStorage()
        sessions: list[FakeCameraSession] = []

        def factory():
            session = FakeCameraSession()
            sessions.append(session)
            return session

        target.run_scene_pair(
            scene_id=1,
            end_scene=50,
            xarm7=FakeXArm(),
            hand_worker=FakeHand(),
            camera_session_factory=factory,
            storage=storage,
            run_capture=make_run_capture(storage),
            apply_selected_correction=fake_correction,
            load_saved_capture_rgb=fake_load_rgb,
            input_fn=lambda _message: "",
            settle_sleep=lambda _seconds: None,
        )

        self.assertEqual(len(sessions), 2)
        self.assertIsNot(sessions[0], sessions[1])
        self.assertEqual(
            [(session.start_count, session.stop_count) for session in sessions],
            [(1, 1), (1, 1)],
        )

    def test_with_start_failure_stops_both_sessions_without_second_recognition(self):
        storage = FakeStorage()
        sessions: list[FakeCameraSession] = []

        def factory():
            session = FakeCameraSession(fail_start=len(sessions) == 1)
            sessions.append(session)
            return session

        with self.assertRaisesRegex(RuntimeError, "mock RealSense start failure"):
            target.run_scene_pair(
                scene_id=14,
                end_scene=50,
                xarm7=FakeXArm(),
                hand_worker=FakeHand(),
                camera_session_factory=factory,
                storage=storage,
                run_capture=make_run_capture(storage),
                apply_selected_correction=fake_correction,
                load_saved_capture_rgb=fake_load_rgb,
                input_fn=lambda _message: "",
                settle_sleep=lambda _seconds: None,
            )

        self.assertEqual(len(sessions), 2)
        self.assertEqual(sessions[0].stop_count, 1)
        self.assertEqual(sessions[1].start_count, 1)
        self.assertEqual(sessions[1].stop_count, 1)
        self.assertEqual(storage.capture_sessions, [sessions[0], sessions[0]])
        self.assertTrue(target._condition_is_complete("without_HeldBook", 14))
        self.assertFalse(target._condition_is_complete("with_HeldBook", 14))

    def test_sam3_cleanup_remains_once_at_outer_collection_lifecycle(self):
        condition_source = inspect.getsource(target.run_recognition_condition)
        live_source = inspect.getsource(target._run_live)
        self.assertNotIn("_close_default_runtime", condition_source)
        self.assertEqual(live_source.count("_close_default_runtime()"), 1)

    def test_preflight_refuses_any_existing_destination(self):
        collision = target.CVAT_ROOT / "wo0003.png"
        collision.parent.mkdir(parents=True)
        collision.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            target._preflight_scene_range(3, 4)
        self.assertEqual(collision.read_bytes(), b"existing")

    def test_preflight_resume_skips_only_a_complete_condition(self):
        storage = FakeStorage()
        outcome = target.run_recognition_condition(
            condition="without_HeldBook",
            scene_id=3,
            scene_dir=target.WITHOUT_ROOT / "scene_0003",
            xarm7=FakeXArm(),
            camera_session_factory=FakeCameraSession,
            storage=storage,
            run_capture=make_run_capture(storage),
            apply_selected_correction=fake_correction,
            load_saved_capture_rgb=fake_load_rgb,
            settle_sleep=lambda _seconds: None,
        )
        target._publish_cvat_outcome(outcome)
        target._preflight_scene_range(
            3,
            3,
            "without_HeldBook",
            allow_completed=True,
        )
        with self.assertRaises(FileExistsError):
            target._preflight_scene_range(3, 3, "without_HeldBook")

    def test_resume_accepts_only_empty_incomplete_scene_directory(self):
        empty_scene = target.WITH_ROOT / "scene_0001"
        empty_scene.mkdir(parents=True)
        target._preflight_scene_range(
            1,
            1,
            "both",
            allow_completed=True,
        )

        marker = empty_scene / "partial_capture.txt"
        marker.write_text("do not overwrite", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            target._preflight_scene_range(
                1,
                1,
                "both",
                allow_completed=True,
            )
        self.assertEqual(marker.read_text(encoding="utf-8"), "do not overwrite")

    def test_resume_skips_complete_without_and_runs_with_on_new_session(self):
        storage = FakeStorage()
        without_camera = FakeCameraSession()
        without = target.run_recognition_condition(
            condition="without_HeldBook",
            scene_id=15,
            scene_dir=target.WITHOUT_ROOT / "scene_0015",
            xarm7=FakeXArm(),
            camera_session_factory=lambda: without_camera,
            storage=storage,
            run_capture=make_run_capture(storage),
            apply_selected_correction=fake_correction,
            load_saved_capture_rgb=fake_load_rgb,
            settle_sleep=lambda _seconds: None,
        )
        target._publish_cvat_outcome(without)
        self.assertTrue(target._condition_is_complete("without_HeldBook", 15))
        self.assertFalse(target._condition_is_complete("with_HeldBook", 15))

        with_camera = FakeCameraSession()
        target.run_single_scene_condition(
            condition="with_HeldBook",
            scene_id=15,
            end_scene=50,
            xarm7=FakeXArm(),
            hand_worker=FakeHand(),
            camera_session_factory=lambda: with_camera,
            storage=storage,
            run_capture=make_run_capture(storage),
            apply_selected_correction=fake_correction,
            load_saved_capture_rgb=fake_load_rgb,
            input_fn=lambda _message: "",
            settle_sleep=lambda _seconds: None,
        )

        self.assertIsNot(without_camera, with_camera)
        self.assertEqual(without_camera.start_count, 1)
        self.assertEqual(without_camera.stop_count, 1)
        self.assertEqual(with_camera.start_count, 1)
        self.assertEqual(with_camera.stop_count, 1)
        self.assertTrue(target._condition_is_complete("without_HeldBook", 15))
        self.assertTrue(target._condition_is_complete("with_HeldBook", 15))

    def test_q_is_a_normal_stop_request(self):
        with self.assertRaises(target.UserRequestedStop):
            target._prompt_or_stop("prompt", lambda _message: "q")

    def test_status_counts_saved_artifacts_without_double_counting(self):
        storage = FakeStorage()
        outcome = target.run_recognition_condition(
            condition="without_HeldBook",
            scene_id=7,
            scene_dir=target.WITHOUT_ROOT / "scene_0007",
            xarm7=FakeXArm(),
            camera_session_factory=FakeCameraSession,
            storage=storage,
            run_capture=make_run_capture(storage),
            apply_selected_correction=fake_correction,
            load_saved_capture_rgb=fake_load_rgb,
            settle_sleep=lambda _seconds: None,
        )
        target._publish_cvat_outcome(outcome)
        status = target.collection_status()
        self.assertEqual(status.without_completed_scene_ids, (7,))
        self.assertEqual(status.with_completed_scene_ids, ())
        self.assertEqual(status.without_capture_count, 2)
        self.assertEqual(status.without_selected_rgb_count, 1)
        self.assertEqual(status.completed_pair_count, 0)

    def test_resume_restores_only_missing_publications_without_overwrite(self):
        storage = FakeStorage()
        outcome = target.run_recognition_condition(
            condition="without_HeldBook",
            scene_id=8,
            scene_dir=target.WITHOUT_ROOT / "scene_0008",
            xarm7=FakeXArm(),
            camera_session_factory=FakeCameraSession,
            storage=storage,
            run_capture=make_run_capture(storage),
            apply_selected_correction=fake_correction,
            load_saved_capture_rgb=fake_load_rgb,
            settle_sleep=lambda _seconds: None,
        )
        self.assertFalse(target._condition_is_complete("without_HeldBook", 8))

        self.assertTrue(
            target._reconcile_completed_condition_outputs(
                "without_HeldBook", 8
            )
        )
        cvat_rgb = target.CVAT_ROOT / "wo0008.png"
        cvat_overlay = target.CVAT_OVERLAY_ROOT / "wo0008.png"
        rgb_before = cvat_rgb.read_bytes()
        overlay_before = cvat_overlay.read_bytes()
        self.assertEqual(rgb_before, outcome.selected_rgb_path.read_bytes())
        self.assertEqual(overlay_before, outcome.selected_overlay_path.read_bytes())

        self.assertTrue(
            target._reconcile_completed_condition_outputs(
                "without_HeldBook", 8
            )
        )
        self.assertEqual(cvat_rgb.read_bytes(), rgb_before)
        self.assertEqual(cvat_overlay.read_bytes(), overlay_before)

        cvat_rgb.write_bytes(b"conflict")
        with self.assertRaises(FileExistsError):
            target._reconcile_completed_condition_outputs(
                "without_HeldBook", 8
            )

    def test_aggregate_legacy_selected_source_is_pixel_exact_and_idempotent(self):
        source_root = Path(self.temp.name) / "legacy"
        shot_dir = source_root / "4" / "view2" / "shot"
        shot_dir.mkdir(parents=True)
        rgb = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        np.save(shot_dir / "input_rgb.npy", rgb, allow_pickle=False)
        (source_root / "4" / "scene_metadata.json").write_text(
            json.dumps(
                {
                    "scene_id": 4,
                    "selected_view": "view2",
                    "views": [
                        {
                            "view_id": "view2",
                            "rgb_path": "4/view2/shot/input_rgb.npy",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        incomplete = source_root / "5"
        incomplete.mkdir()
        (incomplete / "scene_metadata.json").write_text(
            json.dumps({"scene_id": 5, "selected_view": None}),
            encoding="utf-8",
        )

        first = target.aggregate_selected_rgb(
            condition="with_HeldBook", source_root=source_root
        )
        second = target.aggregate_selected_rgb(
            condition="with_HeldBook", source_root=source_root
        )
        saved = np.asarray(Image.open(target.WITH_ROOT / "RGB" / "0004.png"))
        self.assertTrue(np.array_equal(saved, rgb))
        self.assertEqual(first, {"saved": 1, "already_identical": 0, "skipped_incomplete": 1})
        self.assertEqual(second, {"saved": 0, "already_identical": 1, "skipped_incomplete": 1})

    def test_without_policy_keeps_method_e_detection_but_blocks_downstream_effects(self):
        from detection.pro_handbook.sam_py_demo import Storage_SAM3

        fake_instances = SimpleNamespace()
        fake_result = SimpleNamespace(
            timings_ms={},
            held_book_occlusion_metadata={},
            selected_space_id=1,
        )
        detection = [{"instance_index": 0, "is_held_book": True}]
        summary = {
            "method": "E_empirical_region_mad",
            "status": "detected",
            "reason": "method_e_outlier_selected",
            "selected_instance_index": 0,
            "candidate_instance_indices": [0],
        }
        blocked: list[set[int]] = []
        occlusion_policies: list[str] = []

        def fake_recognize(
            *_args,
            blocked_book_spine_indices,
            held_book_occlusion_policy,
        ):
            blocked.append(set(blocked_book_spine_indices))
            occlusion_policies.append(held_book_occlusion_policy)
            return fake_result

        with (
            mock.patch.object(
                Storage_SAM3,
                "detect_held_book_spines",
                return_value=(detection, summary),
            ),
            mock.patch.object(
                Storage_SAM3.storage_recognition,
                "recognize_storage_space",
                side_effect=fake_recognize,
            ),
        ):
            _result, _spines, _ends, metadata = Storage_SAM3.recognize_storage_space(
                np.zeros((2, 3, 3), dtype=np.uint8),
                spine_instances=fake_instances,
                end_instances=fake_instances,
                held_book_effects_for_space_candidates=False,
                held_book_effects_for_ransac=False,
            )

        policy = metadata["held_book_application_policy"]
        self.assertEqual(policy["detected_held_book_spine_indices"], [0])
        self.assertEqual(policy["space_candidate_blocked_spine_indices"], [])
        self.assertEqual(policy["ransac_excluded_spine_indices"], [])
        self.assertFalse(policy["ransac_point_exclusion_enabled"])
        self.assertEqual(blocked, [set()])
        self.assertEqual(
            occlusion_policies,
            [Storage_SAM3.storage_recognition.DEFAULT_HELD_BOOK_OCCLUSION_POLICY],
        )

    def test_module_contains_no_insertion_or_release_calls(self):
        tree = ast.parse(Path(target.__file__).read_text(encoding="utf-8"))
        called_names = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)
            elif isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
        forbidden = {
            "execute_storage_first_insert",
            "execute_storage_final_push_with_z_lowering",
            "move_storage_0911_absolute_approach",
            "move_storage_post_release",
            "open_for_storage_release",
            "open_tilted_spacer_y_roll_parallel",
            "reverse_sp_rot_one_second_after_insert",
            "moveL_to_storage_insert_z",
        }
        self.assertTrue(forbidden.isdisjoint(called_names))


if __name__ == "__main__":
    unittest.main()
