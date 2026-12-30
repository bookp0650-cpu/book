from __future__ import annotations

import ast
import hashlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import Storage_by_Detection0911 as storage_0911
import Storage_integration_ROC as storage_roc
from detection.pro_handbook.thesis import roc_live
from detection.pro_handbook.thesis import roc_cli
from detection.pro_handbook.thesis import roc_storage_geometry
from detection.pro_handbook.thesis import roc_storage_spine
from detection.pro_handbook.thesis import roc_sam3_spine_service
from xarm7.control.xarm7 import TCP_ACC_1, TCP_ACC_2, TCP_VEL_1, TCP_VEL_2


class _MockHand:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def open_until_full(self, *, asynchronous: bool) -> None:
        assert asynchronous is False
        self.events.append("open")

    def grasp(self) -> None:
        self.events.append("grasp")


class _MockArm:
    def __init__(self, events: list[str], *, actual_delta_z: float = -80.0) -> None:
        self.events = events
        self.pose = np.asarray([400.0, 20.0, 300.0, 0.1, 0.2, 0.3])
        self.actual_delta_z = actual_delta_z
        self.arm = self
        self.error_code = 0
        self.warn_code = 0
        self.offset_calls: list[float] = []

    def moveJ_to_capture_right_strage(self, *, asynchronous: bool) -> int:
        assert asynchronous is False
        self.events.append("capture_pose")
        return 0

    def get_tcp_pose(self, *, is_radian: bool) -> list[float]:
        assert is_radian is True
        return self.pose.tolist()

    def moveL_z_offset(self, *, z_offset: float, asynchronous: bool) -> int:
        assert asynchronous is False
        self.events.append("z_offset")
        self.offset_calls.append(float(z_offset))
        self.pose[2] += self.actual_delta_z
        return 0

    def get_state(self) -> int:
        return 2


class RocStorageCaptureFlowTest(unittest.TestCase):
    def _input(self, events: list[str]):
        def read(_prompt: str) -> str:
            events.append("user_enter")
            return ""

        return read

    def test_held_book_order_offset_once_and_post_offset_pose(self) -> None:
        events: list[str] = []
        hand = _MockHand(events)
        arm = _MockArm(events)

        pose = storage_roc.prepare_roc_storage_capture_pose(
            hand_worker=hand,
            xarm7=arm,
            condition="with_held_book",
            input_fn=self._input(events),
        )

        self.assertEqual(
            events,
            ["open", "user_enter", "grasp", "capture_pose", "z_offset"],
        )
        self.assertEqual(arm.offset_calls, [-80.0])
        self.assertEqual(pose, (400.0, 20.0, 220.0, 0.1, 0.2, 0.3))

    def test_without_held_book_captures_before_post_recognition_grasp(self) -> None:
        events: list[str] = []
        hand = _MockHand(events)
        arm = _MockArm(events)

        pose = storage_roc.prepare_roc_storage_capture_pose(
            hand_worker=hand,
            xarm7=arm,
            condition="without_held_book",
            input_fn=self._input(events),
        )

        self.assertEqual(events, ["user_enter", "capture_pose", "z_offset"])
        self.assertNotIn("open", events)
        self.assertNotIn("grasp", events)
        self.assertEqual(arm.offset_calls, [-80.0])
        self.assertEqual(pose[2], 220.0)

    def test_bad_actual_z_delta_aborts_before_capture(self) -> None:
        events: list[str] = []
        arm = _MockArm(events, actual_delta_z=-70.0)
        with self.assertRaisesRegex(RuntimeError, "outside tolerance"):
            storage_roc.prepare_roc_storage_capture_pose(
                hand_worker=_MockHand(events),
                xarm7=arm,
                condition="without_held_book",
                input_fn=self._input(events),
            )

    def test_cycle_source_is_single_view_without_selection_or_mask_correction(self) -> None:
        source = inspect.getsource(storage_roc.run_one_storage_cycle)
        tree = ast.parse(source)
        calls = []
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            if isinstance(node, ast.Call):
                function = node.func
                if isinstance(function, ast.Name):
                    calls.append(function.id)
                elif isinstance(function, ast.Attribute):
                    calls.append(function.attr)

        self.assertEqual(calls.count("capture_and_build_roc_storage_view1"), 1)
        self.assertEqual(calls.count("prepare_non_grasp_insertion_book"), 1)
        self.assertNotIn("select_best_storage_capture", calls)
        self.assertNotIn("apply_selected_triangular_space_mask_correction", calls)
        self.assertNotIn("run_from_rgbd", calls)
        self.assertNotIn("recognize_storage_space", calls)
        self.assertNotIn("SECOND_CAPTURE_DY_MM", names)
        self.assertNotIn("capture_tcp_pose_2", names)
        self.assertNotIn("capture_tcp_pose_3", names)
        self.assertLess(
            source.index("capture_and_build_roc_storage_view1"),
            source.index("prepare_non_grasp_insertion_book"),
        )

    def test_view1_mock_captures_once_then_gt_artificial_then_target(self) -> None:
        events: list[str] = []
        rgb_bgr = np.zeros((4, 5, 3), dtype=np.uint8)
        depth = np.ones((4, 5), dtype=np.uint16)
        artificial = np.ones((4, 5), dtype=bool)
        intr = object()
        expected_result = (0.0, np.asarray([0.1, 0.2, 0.3]), {"ok": True})
        candidate = SimpleNamespace(result=expected_result)

        class Camera:
            is_started = True
            width = 1280
            height = 720
            fps = 6

            def capture(self, *_args, **_kwargs):
                events.append("capture")
                return rgb_bgr, depth, intr, 0.001, {}

        class RocLive:
            @staticmethod
            def prepare_storage_single_view_artificial_mask(rgb, raw_depth):
                events.append("gt_artificial")
                np.testing.assert_array_equal(rgb, rgb_bgr)
                np.testing.assert_array_equal(raw_depth, depth)
                return artificial, Path("trial")

            @staticmethod
            def storage_condition():
                return "without_held_book"

            @staticmethod
            def storage_book_width_mm():
                return 14.8

            @staticmethod
            def record_storage_single_view_geometry(**_kwargs):
                events.append("record")

        class RocSpine:
            @staticmethod
            def infer_non_held_spine_plane(*_args, **kwargs):
                events.append("spine")
                self.assertFalse(kwargs["held_book_present"])
                return {"plane": [0.0, 0.0, 1.0, -0.35]}

        class RocGeometry:
            depth_filter_like_viewer = object()

            @staticmethod
            def calculate_from_artificial_mask(*args, **kwargs):
                events.append("target")
                np.testing.assert_array_equal(args[4], artificial)
                return expected_result

            @staticmethod
            def evaluate_candidate(**kwargs):
                events.append("evaluate")
                self.assertEqual(kwargs["label"], "View1")
                return candidate

        with tempfile.TemporaryDirectory() as temporary:
            result = storage_roc.capture_and_build_roc_storage_view1(
                camera_session=Camera(),
                shot_dir=Path(temporary) / "view1",
                capture_tcp_pose=(1.0, 2.0, 3.0, 0.0, 0.0, 0.0),
                roc_live_module=RocLive,
                roc_geometry_module=RocGeometry,
                roc_spine_module=RocSpine,
                timing_sink={},
            )

        self.assertIs(result, candidate)
        self.assertEqual(
            events,
            ["capture", "gt_artificial", "spine", "target", "evaluate", "record"],
        )

    def test_artificial_mask_geometry_and_planning_need_no_natural_mask(self) -> None:
        height, width = 720, 1280
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        depth = np.full((height, width), 350, dtype=np.uint16)
        artificial = np.zeros((height, width), dtype=bool)
        artificial[100:550, 400:750] = True
        intr = SimpleNamespace(
            width=width,
            height=height,
            fx=900.0,
            fy=900.0,
            ppx=640.0,
            ppy=360.0,
            model="none",
            coeffs=[0.0] * 5,
        )

        with tempfile.TemporaryDirectory() as temporary:
            timing: dict[str, float] = {}
            spine_plane = {
                "plane": np.asarray([0.0, 0.0, 1.0, -0.35]),
                "ransac_source": "non_held_book_spine_masks",
                "ransac_point_count": 100,
                "ransac_inlier_count": 100,
                "book_spine_mask_count": 3,
                "held_book_detection": [],
                "held_book_spine_indices": [],
                "held_book_exclusion_enabled": False,
                "sam3_inference_metadata": {"model_role": "book_spine"},
            }
            result = roc_storage_geometry.calculate_from_artificial_mask(
                rgb,
                depth,
                intr,
                0.001,
                artificial,
                spine_plane_result=spine_plane,
                shot_dir=Path(temporary),
                timing_sink=timing,
            )
            candidate = roc_storage_geometry.evaluate_candidate(
                label="View1",
                capture_index=1,
                result=result,
                capture_tcp_pose=(1.0, 2.0, 3.0, 0.0, 0.0, 0.0),
                book_width_mm=14.8,
            )

        self.assertTrue(candidate.usable, candidate.failure_reason)
        self.assertEqual(result[2]["segmentation_source"], "artificial_mask")
        self.assertEqual(result[2]["sam3_status"], "book_spine_only")
        np.testing.assert_array_equal(result[2]["selected_space_mask"], artificial)
        self.assertEqual(result[2]["target_pixel_source"], "artificial_mask")
        self.assertEqual(result[2]["target_depth_source"], "ransac_plane")
        self.assertEqual(result[2]["depth_ref_method"], "not_used_in_roc")
        self.assertEqual(result[2]["physical_width_source"], "artificial_mask_plus_ransac_plane")
        self.assertAlmostEqual(float(result[1][2]), 0.35, places=7)
        self.assertEqual(timing["ocr_count"], 0)

    def test_spine_plane_mock_runs_one_spine_inference_and_no_end(self) -> None:
        height, width = 720, 1280
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        depth = np.full((height, width), 350, dtype=np.uint16)
        masks = np.zeros((2, height, width), dtype=bool)
        masks[0, 120:400, 100:300] = True
        masks[1, 120:400, 900:1100] = True
        instances = roc_storage_spine.SpineInstances(
            masks=masks,
            boxes_xyxy=np.asarray([[100, 120, 299, 399], [900, 120, 1099, 399]]),
            scores=np.asarray([0.9, 0.8], dtype=np.float32),
            instance_ids=np.asarray([1, 2], dtype=np.int32),
        )
        intr = SimpleNamespace(
            fx=900.0,
            fy=900.0,
            ppx=640.0,
            ppy=360.0,
            coeffs=[0.0] * 5,
        )
        calls: list[str] = []

        class Session:
            endpoint = "mock://spine-only"
            started_during_session = False
            used_preexisting_ready_service = True

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def infer_once(_rgb, endpoint):
            calls.append("book_spine")
            self.assertEqual(endpoint, "mock://spine-only")
            return instances, {
                "model_role": "book_spine",
                "book_spine_inference_count": 1,
                "book_end_inference_count": 0,
            }

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(roc_storage_spine, "RocSpineServiceSession", Session),
            patch.object(roc_storage_spine, "_infer_once", side_effect=infer_once),
        ):
            timing: dict[str, float] = {}
            plane_result = roc_storage_spine.infer_non_held_spine_plane(
                rgb,
                depth,
                intr,
                0.001,
                held_book_present=False,
                shot_dir=Path(temporary),
                timing_sink=timing,
            )

        self.assertEqual(calls, ["book_spine"])
        self.assertEqual(timing["sam3_book_spine_inference_count"], 1)
        self.assertEqual(timing["sam3_book_end_inference_count"], 0)
        self.assertEqual(timing["ocr_count"], 0)
        self.assertEqual(plane_result["ransac_source"], "non_held_book_spine_masks")
        self.assertEqual(plane_result["book_end_mask_count"], 0)
        self.assertAlmostEqual(abs(float(plane_result["plane"][2])), 1.0, places=5)

    def test_held_book_is_excluded_only_from_plane_source(self) -> None:
        height, width = 100, 100
        masks = np.zeros((2, height, width), dtype=bool)
        masks[0, 0:80, 54:62] = True
        masks[1, 10:70, 5:20] = True
        instances = roc_storage_spine.SpineInstances(
            masks=masks,
            boxes_xyxy=np.zeros((2, 4), dtype=np.float32),
            scores=np.asarray([0.95, 0.8], dtype=np.float32),
            instance_ids=np.asarray([1, 2], dtype=np.int32),
        )
        detections = roc_storage_spine.detect_held_book_spines(instances)
        held = {
            int(item["instance_index"])
            for item in detections
            if item.get("is_held_book")
        }
        self.assertEqual(held, {0})
        intr = SimpleNamespace(
            fx=100.0, fy=100.0, ppx=50.0, ppy=50.0, coeffs=[0.0] * 5
        )
        points, pixels, stats = roc_storage_spine.collect_non_held_spine_points(
            np.full((height, width), 350, dtype=np.uint16),
            intr,
            0.001,
            instances,
            held,
            crop_y_min=0,
            crop_y_max=100,
            stride=1,
        )
        self.assertGreater(len(points), 0)
        self.assertTrue(np.all(pixels[:, 0] < 20))
        self.assertEqual(stats["held_book_spine_indices"], [0])

    def test_spine_only_service_does_not_call_end_model_or_storage_endpoint(self) -> None:
        source = inspect.getsource(roc_sam3_spine_service)
        tree = ast.parse(source)
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("load_model", called)
        self.assertNotIn("load_storage_models", called)
        self.assertNotIn("infer_storage_to_npz", called)
        self.assertNotIn("_load_book_end_model", called)
        self.assertNotIn("/infer-storage", source)

    def test_trial_metadata_records_required_roc_provenance(self) -> None:
        captured: dict[str, object] = {}

        def update(**kwargs):
            captured.update(kwargs)
            return captured

        with patch.object(roc_live, "_update_metadata", side_effect=update):
            roc_live.record_storage_single_view_geometry(
                directory=Path("trial"),
                shot_dir=Path("shot"),
                capture_tcp_pose=(1.0, 2.0, 3.0, 0.0, 0.0, 0.0),
                geometry_metadata={
                    "sam3_service_started_by_trial": True,
                    "held_book_spine_indices": [2],
                    "artificial_target_height_check": "passed",
                },
            )

        self.assertEqual(captured["segmentation_source"], "artificial_mask")
        self.assertEqual(captured["iou_definition"], "gt_vs_artificial")
        self.assertEqual(
            captured["depth_plane_source"],
            "sam3_non_held_book_spine_masks",
        )
        self.assertIs(captured["sam3_book_spine_inference"], True)
        self.assertIs(captured["sam3_book_end_inference"], False)
        self.assertIs(captured["ocr_executed"], False)
        self.assertEqual(captured["target_pixel_source"], "artificial_mask")
        self.assertEqual(captured["target_depth_source"], "ransac_plane")

    def test_actual_iou_is_recomputed_from_gt_and_artificial_only(self) -> None:
        gt = np.zeros((8, 8), dtype=bool)
        gt[1:7, 1:7] = True
        artificial = gt.copy()
        artificial[1:3, 1:3] = False
        generated = SimpleNamespace(
            mask=artificial,
            iou=-1.0,
            parameters={},
            attempts=1,
        )
        row = {
            "trial_id": "0001",
            "task": "storage",
            "storage_condition": "with_held_book",
            "error_type": "partial_holes",
            "target_iou_bin": "1",
            "random_seed": "1",
        }
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "trial"

            def save_artifacts(output_directory, *_args):
                Path(output_directory).mkdir(parents=True, exist_ok=False)
                return {}

            with (
                patch.object(roc_live, "_row", return_value=row),
                patch.object(roc_live.roc, "trial_dir", return_value=directory),
                patch.object(roc_live.roc, "annotate_polygon_8", return_value=[]),
                patch.object(roc_live.roc, "polygon_mask", return_value=gt),
                patch.object(roc_live.roc, "generate_for_bin", return_value=generated),
                patch.object(
                    roc_live.roc,
                    "save_mask_artifacts",
                    side_effect=save_artifacts,
                ),
                patch.object(roc_live, "_severity", return_value=None),
                patch.dict(roc_live.os.environ, {}, clear=False),
            ):
                returned, _, returned_directory = roc_live._prepare(
                    "storage",
                    np.zeros((8, 8, 3), dtype=np.uint8),
                    np.ones((8, 8), dtype=np.uint16),
                )
            metadata = json.loads(
                (directory / "trial_metadata.json").read_text(encoding="utf-8")
            )

        np.testing.assert_array_equal(returned, artificial)
        self.assertEqual(returned_directory, directory)
        self.assertEqual(metadata["actual_iou"], roc_live.roc.mask_iou(gt, artificial))
        self.assertEqual(
            metadata["actual_iou_definition"],
            "iou(gt_mask, artificial_mask)",
        )

    def test_roc_entry_reuses_0911_motion_without_normal_recognizer(self) -> None:
        source = inspect.getsource(storage_roc)
        tree = ast.parse(source)
        imported_modules: set[str] = set()
        called_names: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    called_names.append(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    called_names.append(node.func.attr)

        self.assertIn("Storage_by_Detection0911", imported_modules)
        self.assertNotIn("Strage_by_Detection1006", imported_modules)
        self.assertFalse(any("Storage_SAM3" in name for name in imported_modules))
        self.assertFalse(any("ocr" in name.lower() for name in imported_modules))
        self.assertNotIn("run_from_rgbd", called_names)
        self.assertNotIn("recognize_storage_space", called_names)
        self.assertIn("moveL_to_post_storage", called_names)
        self.assertEqual(called_names.count("capture"), 1)

    def test_0911_motion_primitives_and_constants_are_directly_reused(self) -> None:
        self.assertIs(
            storage_roc.move_storage_0911_absolute_approach,
            storage_0911.move_storage_0911_absolute_approach,
        )
        self.assertIs(
            storage_roc.move_storage_0911_relative_x,
            storage_0911.move_storage_0911_relative_x,
        )
        self.assertIs(
            storage_roc.move_storage_0911_tilted_lower,
            storage_0911.move_storage_0911_tilted_lower,
        )
        self.assertEqual(storage_roc.APPROACH_BACKOFF_MM, storage_0911.APPROACH_BACKOFF_MM)
        self.assertEqual(storage_roc.INSERT_WITH_SPACER_MM, storage_0911.INSERT_WITH_SPACER_MM)
        self.assertEqual(storage_roc.FINAL_BOOK_PUSH_MM, storage_0911.FINAL_BOOK_PUSH_MM)
        source = inspect.getsource(storage_roc.run_one_storage_cycle)
        self.assertEqual(source.count("spacer_command_angle_deg ="), 1)
        self.assertNotIn("SP_ROT arcsin", source)
        self.assertNotIn("TILTED SP_ROT ARCSIN", source)

    def test_ungrasp_freezes_target_before_book_setup(self) -> None:
        source = inspect.getsource(storage_roc.run_one_storage_cycle)
        target_index = source.index("capture_and_build_roc_storage_view1")
        setup_index = source.index("prepare_non_grasp_insertion_book")
        motion_index = source.index("move_storage_0911_absolute_approach")
        self.assertLess(target_index, setup_index)
        self.assertLess(setup_index, motion_index)
        after_setup = source[setup_index:motion_index]
        self.assertNotIn("capture_and_build_roc_storage_view1", after_setup)
        self.assertNotIn("infer_non_held_spine_plane", after_setup)
        self.assertNotIn("calculate_from_artificial_mask", after_setup)
        self.assertNotIn("evaluate_candidate", after_setup)

    def test_0911_release_retreat_and_result_order(self) -> None:
        source = inspect.getsource(storage_roc.run_one_storage_cycle)
        release_index = source.rindex("open_for_storage_release")
        post_release_index = source.index("moveL_to_post_storage", release_index)
        capture_return_index = source.index("moveJ_to_capture_right", post_release_index)
        result_index = source.index("record_manual_success", capture_return_index)
        self.assertLess(release_index, post_release_index)
        self.assertLess(post_release_index, capture_return_index)
        self.assertLess(capture_return_index, result_index)
        self.assertNotIn("move_storage_post_release", source)

    def test_motion_body_matches_current_0911_after_confirmation_boundary(self) -> None:
        project_root = Path(__file__).resolve().parents[3]
        normal_source = (project_root / "Storage_by_Detection0911.py").read_text(
            encoding="utf-8"
        )
        roc_source = inspect.getsource(storage_roc)
        motion_start = '        print(\n            f"xArm7 approaches'
        normal_end = (
            '        print(\n'
            '            "\\n"\n'
            '            "==================================================\\n"\n'
            '            f" STORAGE CYCLE {cycle_index} COMPLETED\\n"'
        )
        roc_end = '        print("[ROC STORAGE] 1シーケンス完了")'
        normal_motion = normal_source[
            normal_source.index(motion_start):normal_source.index(normal_end)
        ]
        roc_motion = roc_source[
            roc_source.index(motion_start):roc_source.index(roc_end)
        ]
        self.assertEqual(roc_motion, normal_motion)

    def test_with_and_without_use_the_0911_direct_insert_command_trace(self) -> None:
        candidate = SimpleNamespace(
            result=(
                0.0,
                np.asarray([0.1, 0.2, 0.3]),
                {
                    "guide_edge_length_mm": 0.0,
                    "pair_indices": [0, 1],
                    "line_p0": [0, 0],
                    "line_p1": [0, 1],
                    "guide_side": "none",
                    "first_target_px_selected": [10, 20],
                    "target_depth_source": "ransac_plane",
                    "target_3d_mode": "plane",
                },
            ),
            decision=SimpleNamespace(
                classification="direct_insert",
                image_guide_angle_deg=None,
                xarm_d_roll_rad=0.0,
                tilted_side=None,
            ),
            spacer_plan=SimpleNamespace(
                feasible=True,
                spacer_required=False,
                decision="direct_insert",
                reason="opening sufficient",
                spacer_angle_magnitude_deg=None,
                spacer_command_angle_deg=None,
                triangular_geometry=None,
            ),
            capture_tcp_pose=(400.0, 20.0, 220.0, 0.1, 0.2, 0.3),
            rectangular_bottleneck_info=None,
            selected_space_width_info=None,
            diagnostic_current_opening_mm=None,
            usable=True,
            planning_error=None,
            failure_reason=None,
        )

        def run(condition: str) -> list[tuple]:
            events: list[tuple] = []

            class Arm:
                def get_tcp_pose(self, *, is_radian: bool):
                    if is_radian is not True:
                        raise AssertionError("capture TCP must use radians")
                    return [410.0, 25.0, 225.0, 0.4, 0.5, 0.6]

                def moveL_to_post_storage(self, **kwargs):
                    events.append(("post_storage", kwargs))
                    return 0

                def moveJ_to_capture_right(self, **kwargs):
                    events.append(("capture_return", kwargs))
                    return 0

            class Hand:
                def open_for_storage_release(self):
                    events.append(("release",))
                    return True

            def capture_pose(**_kwargs):
                events.append(("capture_setup", condition))
                return candidate.capture_tcp_pose

            def capture_candidate(**_kwargs):
                events.append(("candidate", condition))
                return candidate

            def transform(frozen_arm, point_mm):
                events.append((
                    "transform",
                    tuple(np.asarray(point_mm, dtype=float)),
                    tuple(frozen_arm.get_tcp_pose(is_radian=True)),
                ))
                return np.asarray([100.0, 200.0, 300.0])

            def absolute(**kwargs):
                events.append((
                    "absolute",
                    tuple(kwargs["reach_target_xyz"]),
                    kwargs["velocity"],
                    kwargs["acceleration"],
                ))
                return np.asarray([50.0, 200.0, 300.0, 0.1, 0.2, 0.3])

            relative_count = 0
            def relative(**kwargs):
                nonlocal relative_count
                relative_count += 1
                events.append((
                    "relative_x",
                    kwargs["label"],
                    kwargs["distance_mm"],
                    kwargs["velocity"],
                    kwargs["acceleration"],
                ))
                return np.asarray([
                    50.0 + 50.0 * relative_count,
                    200.0,
                    300.0,
                    0.1,
                    0.2,
                    0.3,
                ])

            def prepare_book(_hand):
                events.append(("prepare_without_book",))

            with (
                tempfile.TemporaryDirectory() as temporary,
                patch.object(storage_roc, "AUTO_RUN", True),
                patch.object(storage_roc, "validate_storage_0911_depth_constants"),
                patch.object(storage_roc, "validate_spacer_virtual_tcp_runtime_configuration"),
                patch.object(storage_roc, "prepare_roc_storage_capture_pose", side_effect=capture_pose),
                patch.object(storage_roc, "capture_and_build_roc_storage_view1", side_effect=capture_candidate),
                patch.object(storage_roc, "log_storage_spacer_plan"),
                patch.object(storage_roc, "cam_mm_to_robot_mm", side_effect=transform),
                patch.object(storage_roc, "build_storage_0911_depth_plan", return_value={
                    "surface_robot_xyz_mm": [100.0, 200.0, 300.0],
                    "reach_target_xyz_mm": [50.0, 200.0, 300.0],
                }),
                patch.object(storage_roc, "apply_tilted_reach_y_correction", side_effect=lambda xyz, _kind: xyz),
                patch.object(storage_roc, "_spacer_virtual_tcp_status_record", return_value={"type": "virtual_tcp"}),
                patch.object(storage_roc, "_save_storage_0911_motion_log"),
                patch.object(storage_roc, "move_storage_0911_absolute_approach", side_effect=absolute),
                patch.object(storage_roc, "move_storage_0911_relative_x", side_effect=relative),
                patch.object(storage_roc.time, "sleep", side_effect=lambda value: events.append(("sleep", value))),
                patch.object(roc_live, "storage_condition", return_value=condition),
                patch.object(roc_live, "confirm_pre_motion", side_effect=lambda *_args, **_kwargs: events.append(("confirmed",))),
                patch.object(roc_live, "prepare_non_grasp_insertion_book", side_effect=prepare_book),
                patch.object(roc_live, "record_manual_success", side_effect=lambda _task: events.append(("result",))),
            ):
                returned = storage_roc.run_one_storage_cycle(
                    hand_worker=Hand(),
                    xarm7=Arm(),
                    cycle_index=1,
                    capture_cycle_root=Path(temporary),
                    camera_session=object(),
                )
            self.assertFalse(returned)
            return events

        for condition in ("with_held_book", "without_held_book"):
            events = run(condition)
            names = [event[0] for event in events]
            self.assertIn((
                "transform",
                (100.0, 200.0, 300.0),
                candidate.capture_tcp_pose,
            ), events)
            motion_start = names.index("absolute")
            self.assertEqual(
                names[motion_start:],
                [
                    "absolute",
                    "relative_x",
                    "relative_x",
                    "sleep",
                    "relative_x",
                    "sleep",
                    "release",
                    "post_storage",
                    "capture_return",
                    "result",
                ],
            )
            self.assertEqual(
                events[motion_start],
                ("absolute", (50.0, 200.0, 300.0), TCP_VEL_1, TCP_ACC_1),
            )
            relative = [event for event in events if event[0] == "relative_x"]
            self.assertEqual(
                relative,
                [
                    ("relative_x", "0911 REACH FORWARD", storage_0911.APPROACH_BACKOFF_MM, TCP_VEL_1, TCP_ACC_1),
                    ("relative_x", "0911 SPACER INSERT", storage_0911.INSERT_WITH_SPACER_MM, TCP_VEL_2, TCP_ACC_2),
                    ("relative_x", "0911 FINAL PUSH", storage_0911.FINAL_BOOK_PUSH_MM, 15, 15),
                ],
            )
            waits = [event[1] for event in events if event[0] == "sleep"]
            self.assertEqual(
                waits,
                [
                    5.0,
                    storage_0911.SPACER_ROTATION_RESET_BASE_WAIT_SEC,
                    0.5,
                ],
            )
            self.assertIn((
                "post_storage",
                {
                    "velocity": TCP_VEL_1,
                    "acceleration": TCP_ACC_1,
                    "asynchronous": False,
                },
            ), events)
            self.assertIn(("capture_return", {"asynchronous": False}), events)
            self.assertEqual(names.count("prepare_without_book"), int(condition == "without_held_book"))
            if condition == "without_held_book":
                self.assertLess(names.index("prepare_without_book"), names.index("absolute"))

    def test_real_xarm_api_implements_0911_post_storage_retreat(self) -> None:
        from xarm7.control.xarm7 import (
            PLACE_BOOK_DZ,
            STORAGE_INSERT,
            XArm7,
        )

        self.assertTrue(callable(getattr(XArm7, "get_tcp_pose", None)))
        self.assertTrue(callable(getattr(XArm7, "moveJ_to_capture_right", None)))
        self.assertTrue(callable(getattr(XArm7, "moveL_to_post_storage", None)))
        for module in (storage_0911, storage_roc):
            source = inspect.getsource(module.run_one_storage_cycle)
            self.assertIn("moveL_to_post_storage", source)

        arm = object.__new__(XArm7)
        calls: list[tuple] = []
        arm._get_tcp_pose = lambda **_kwargs: [500.0, 20.0, 300.0, 0.1, 0.2, 0.3]
        arm._moveL = lambda pose, velocity, acceleration, asynchronous: (
            calls.append((pose, velocity, acceleration, asynchronous)) or 0
        )
        self.assertEqual(arm.moveL_to_post_storage(), 0)
        self.assertEqual(
            calls[0][0],
            [500.0 - STORAGE_INSERT, 20.0, 300.0 - PLACE_BOOK_DZ, 0.1, 0.2, 0.3],
        )

    def test_all_direct_cycle_xarm_calls_exist_on_live_class(self) -> None:
        from xarm7.control.xarm7 import XArm7

        for module in (storage_0911, storage_roc):
            tree = ast.parse(inspect.getsource(module.run_one_storage_cycle))
            direct_calls = {
                node.func.attr
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "xarm7"
            }
            missing = sorted(
                name for name in direct_calls
                if not callable(getattr(XArm7, name, None))
            )
            self.assertEqual(missing, [], f"{module.__name__}: {missing}")

    def test_unconfirmed_high_pwm_retraction_fails_closed(self) -> None:
        from storage.motion import require_sp_lin_retraction_confirmed

        logged_result = {
            "position": 7027,
            "velocity": 484,
            "pwm": 777,
            "pwm_avg": 747.7,
            "reason": "high_pwm_detected",
            "retraction_confirmed": False,
            "relative_target_reached": True,
        }
        with self.assertRaisesRegex(RuntimeError, "final book push"):
            require_sp_lin_retraction_confirmed(logged_result)
        for module in (storage_0911, storage_roc):
            source = inspect.getsource(module.run_one_storage_cycle)
            contract = source.index("contract_sp_lin_2(")
            check = source.index("require_sp_lin_retraction_confirmed", contract)
            final_push = source.index('label="0911 FINAL PUSH"', check)
            release = source.index("open_for_storage_release", final_push)
            self.assertLess(contract, check)
            self.assertLess(check, final_push)
            self.assertLess(final_push, release)

    def test_1011_sp_lin_retraction_uses_absolute_target_and_position_proof(self) -> None:
        from Dynamixel_win_pro_hand_book import HandBook_Storage as storage_hand
        from storage.motion import require_sp_lin_retraction_confirmed

        events: list[tuple] = []

        class FakeDynamixel:
            def __init__(self) -> None:
                self.positions = iter((-123996, storage_hand.SP_LIN_BACK))

            def enable_torque(self, axis: int) -> None:
                events.append(("enable_torque", axis))

            def read_position(self, axis: int) -> int:
                value = next(self.positions)
                events.append(("read_position", axis, value))
                return value

            def write_position(self, axis: int, target: int) -> None:
                events.append(("write_position", axis, target))

            def disable_torque(self, axis: int) -> None:
                events.append(("disable_torque", axis))

        storage_hand.SP_LIN_ABORT_EVENT.clear()
        with patch.object(storage_hand.time, "sleep", return_value=None):
            result = storage_hand.contract_sp_lin_2(
                FakeDynamixel(), asynchronous=False, timeout_sec=20.0,
            )

        self.assertEqual(
            events,
            [
                ("enable_torque", storage_hand.SP_LIN_ID),
                ("read_position", storage_hand.SP_LIN_ID, -123996),
                ("write_position", storage_hand.SP_LIN_ID, storage_hand.SP_LIN_BACK),
                ("read_position", storage_hand.SP_LIN_ID, storage_hand.SP_LIN_BACK),
                ("disable_torque", storage_hand.SP_LIN_ID),
            ],
        )
        self.assertEqual(storage_hand.SP_LIN_BACK, 4003)
        self.assertEqual(result["completion_method"], "1011_absolute_position")
        self.assertIs(result["retraction_confirmed"], True)
        self.assertEqual(require_sp_lin_retraction_confirmed(result), result)

    def test_1011_retraction_rejects_inconsistent_position_proof(self) -> None:
        from storage.motion import require_sp_lin_retraction_confirmed

        result = {
            "reason": "absolute_sp_lin_back_reached",
            "retraction_confirmed": True,
            "target_position": 4003,
            "measured_position": 5000,
            "position_error": 997,
            "position_tolerance": 150,
            "completion_method": "1011_absolute_position",
        }
        with self.assertRaisesRegex(RuntimeError, "position evidence"):
            require_sp_lin_retraction_confirmed(result)

    def test_1011_retraction_communication_failure_requests_torque_off(self) -> None:
        from Dynamixel_win_pro_hand_book import HandBook_Storage as storage_hand

        events: list[tuple] = []

        class FailingDynamixel:
            def enable_torque(self, axis: int) -> None:
                events.append(("enable_torque", axis))

            def read_position(self, axis: int) -> int:
                events.append(("read_position", axis))
                raise RuntimeError("COMM ERROR")

            def reopen_port(self, *, wait_sec: float) -> None:
                events.append(("reopen_port", wait_sec))

            def disable_torque(self, axis: int) -> None:
                events.append(("disable_torque", axis))

        storage_hand.SP_LIN_ABORT_EVENT.clear()
        with (
            patch.object(storage_hand.time, "sleep", return_value=None),
            self.assertRaisesRegex(RuntimeError, "failed after"),
        ):
            storage_hand.contract_sp_lin_2(
                FailingDynamixel(), asynchronous=False, timeout_sec=20.0,
            )
        self.assertIn(("disable_torque", storage_hand.SP_LIN_ID), events)
        self.assertFalse(any(event[0] == "write_position" for event in events))

    def test_worker_client_preserves_retraction_confirmation_result(self) -> None:
        from Dynamixel_win_pro_hand_book.dynamixel_worker_client import (
            DynamixelWorkerClient,
        )

        logged_result = {
            "position": 7027,
            "velocity": 484,
            "pwm": 777,
            "pwm_avg": 747.7,
            "reason": "high_pwm_detected",
            "retraction_confirmed": False,
        }
        client = object.__new__(DynamixelWorkerClient)
        with patch.object(
            client, "_call_with_restart", return_value=logged_result,
        ):
            returned = client.contract_sp_lin_2(
                asynchronous=False, timeout_sec=20.0,
            )
        self.assertEqual(returned, logged_result)
        self.assertIs(returned["retraction_confirmed"], False)

    def test_non_grasp_setup_does_not_capture_or_recalculate(self) -> None:
        events: list[str] = []
        hand = _MockHand(events)

        with (
            patch.object(roc_live, "storage_non_grasp_active", return_value=True),
            patch.object(roc_live, "_update_metadata", return_value={}),
        ):
            roc_live.prepare_non_grasp_insertion_book(
                hand,
                input_fn=self._input(events),
            )

        self.assertEqual(
            events,
            ["open", "user_enter", "grasp"],
        )

    def test_runtime_failure_issues_both_emergency_stops_before_cleanup(self) -> None:
        from Dynamixel_win_pro_hand_book import dynamixel_worker_client
        from detection.pro_handbook.sam_py_demo.modules import (
            realsense_persistent_session,
        )
        from xarm7.control import xarm7 as xarm_module
        import rclpy

        events: list[str] = []

        class Camera:
            def __init__(self, **_kwargs):
                pass

            def start(self):
                events.append("camera_start")

            def stop(self):
                events.append("camera_stop")

        class Hand:
            def emergency_stop_sp_lin(self):
                events.append("sp_lin_emergency_stop")

            def close(self):
                events.append("hand_close")

        class Arm:
            def emergency_stop(self):
                events.append("xarm_emergency_stop")

            def disconnect(self):
                events.append("xarm_disconnect")

        class Node:
            def destroy_node(self):
                events.append("node_destroy")

        def fail_cycle(**_kwargs):
            events.append("cycle_failure")
            raise RuntimeError("mock motion failure")

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(storage_roc, "STORAGE_CAPTURE_ROOT", Path(temporary)),
            patch.object(storage_roc, "validate_spacer_virtual_tcp_runtime_configuration"),
            patch.object(storage_roc, "run_one_storage_cycle", side_effect=fail_cycle),
            patch.object(storage_roc.time, "sleep"),
            patch.object(realsense_persistent_session, "RealSensePersistentSession", Camera),
            patch.object(dynamixel_worker_client, "DynamixelWorkerClient", Hand),
            patch.object(xarm_module, "XArm7", side_effect=lambda **_kwargs: Arm()),
            patch.object(rclpy, "init"),
            patch.object(rclpy, "create_node", return_value=Node()),
            patch.object(rclpy, "ok", return_value=True),
            patch.object(rclpy, "shutdown", side_effect=lambda: events.append("ros_shutdown")),
            self.assertRaisesRegex(RuntimeError, "mock motion failure"),
        ):
            storage_roc.main()

        self.assertLess(events.index("cycle_failure"), events.index("sp_lin_emergency_stop"))
        self.assertLess(events.index("sp_lin_emergency_stop"), events.index("hand_close"))
        self.assertLess(events.index("cycle_failure"), events.index("xarm_emergency_stop"))
        self.assertLess(events.index("xarm_emergency_stop"), events.index("xarm_disconnect"))

    def test_storage_live_cli_execs_only_the_roc_entrypoint(self) -> None:
        severity = (
            Path(__file__).resolve().parents[3]
            / "captures/thesis/ROC/severity_config_common.json"
        )
        row = {
            "trial_id": 51,
            "book_id": "01",
            "storage_condition": "without_held_book",
        }

        class ExecCalled(Exception):
            pass

        with (
            patch.object(roc_cli.roc, "resolve_trial", return_value=row),
            patch.object(roc_cli.os, "execve", side_effect=ExecCalled) as execve,
            self.assertRaises(ExecCalled),
        ):
            roc_cli.main_for(
                "storage",
                [
                    "live",
                    "--trial-id",
                    "51",
                    "--severity-config",
                    str(severity),
                    "--confirm-hardware",
                ],
            )

        executable, argv, environment = execve.call_args.args
        self.assertEqual(executable, roc_cli.sys.executable)
        self.assertEqual(Path(argv[1]).name, "Storage_integration_ROC.py")
        self.assertEqual(environment["BOOK_ROC_TASK"], "storage")
        self.assertEqual(environment["BOOK_ROC_TRIAL_ID"], "51")
        self.assertEqual(
            Path(environment["BOOK_ROC_SEVERITY_CONFIG"]),
            severity,
        )

    def test_common_severity_sha256_is_unchanged(self) -> None:
        severity = (
            Path(__file__).resolve().parents[3]
            / "captures/thesis/ROC/severity_config_common.json"
        )
        digest = hashlib.sha256(severity.read_bytes()).hexdigest()
        self.assertEqual(
            digest,
            "f922b83d7966b7bacf8959fc2610a0f6619ba67ed89282e22986715c512d8064",
        )


if __name__ == "__main__":
    unittest.main()
