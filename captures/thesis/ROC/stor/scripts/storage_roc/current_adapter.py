"""Thin adapter from current storage recognition to recovered 1011 motion.

No RealSense, ROS, xArm, Dynamixel, or live SAM3 object is constructed while
this module is imported.  Live objects are injected by :mod:`storage_roc.live`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from .motion_1011_verified import Verified1011MotionPrimitives
from .motion_sequence import execute_1011_motion_sequence
from .pipeline import ArtificialGeometry, FrozenSelection, ViewCandidate


@dataclass
class _ViewState:
    native_candidate: Any
    rgb_bgr: np.ndarray
    rgb: np.ndarray
    depth_u16: np.ndarray
    intrinsics: Any
    depth_scale: float
    recognition: Any
    spine_instances: Any
    end_instances: Any
    inference_metadata: dict[str, Any]
    capture_tcp_pose: tuple[float, ...]
    shot_dir: Path


class _FrozenTcpArm:
    def __init__(self, arm: Any, pose: Sequence[float]) -> None:
        self._arm = arm
        self._pose = np.asarray(pose, dtype=np.float64).reshape(6).copy()

    def get_tcp_pose(self, is_radian: bool = True) -> list[float]:
        pose = self._pose.copy()
        if not is_radian:
            pose[3:] = np.degrees(pose[3:])
        return pose.tolist()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._arm, name)


class CurrentRecognition1011Adapter:
    """Shared With/Without recognition path and 1011 post-target motion."""

    def __init__(
        self,
        *,
        xarm: Any,
        spacer: Any,
        camera_session: Any,
        motion: Verified1011MotionPrimitives,
        trial_directory: Path,
        release_confirmation: Callable[[], bool],
        condition_setup: Callable[[dict[str, str]], None],
        sp_rot_range_confirmation: Callable[[float], dict[str, Any]],
        sam3_runtime: Any | None = None,
    ) -> None:
        self.xarm = xarm
        self.spacer = spacer
        self.camera_session = camera_session
        self.motion = motion
        self.trial_directory = Path(trial_directory)
        self.release_confirmation = release_confirmation
        self.condition_setup = condition_setup
        self.sp_rot_range_confirmation = sp_rot_range_confirmation
        self.sam3_runtime = sam3_runtime
        self._views: dict[str, _ViewState] = {}
        self._view1_pose: tuple[float, ...] | None = None
        self._selected_native: Any | None = None
        self._artificial_native: Any | None = None
        self._capture_motion_steps: list[dict[str, Any]] = []

    def prepare_capture(self, row: dict[str, str]) -> None:
        self.condition_setup(row)
        self._capture_motion_steps.append({
            "name": "stage_1_view1",
            "result": self.motion.move_to_view1(),
        })
        self._view1_pose = tuple(
            float(value) for value in self.xarm.get_tcp_pose(is_radian=True)
        )
        if not self.camera_session.is_started:
            self.camera_session.start()

    @staticmethod
    def _without_ransac_false_positive_policy(
        inference_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Keep Method E evidence but clear its unvalidated RANSAC exclusion."""
        cleaned = dict(inference_metadata)
        detection = dict(cleaned.get("held_book_detection", {}))
        raw_indices = list(detection.get("held_book_spine_indices", []))
        detection["held_book_spine_indices"] = []
        cleaned["held_book_detection"] = detection
        policy = dict(cleaned.get("held_book_application_policy", {}))
        policy["ransac_point_exclusion_enabled"] = False
        policy["detected_held_book_spine_indices"] = raw_indices
        policy["validated_ransac_excluded_indices"] = []
        cleaned["held_book_application_policy"] = policy
        cleaned["roc_without_method_e_false_positive_policy"] = {
            "raw_detected_indices": raw_indices,
            "ransac_excluded_indices": [],
            "gt_or_artificial_mask_modified": False,
        }
        return cleaned

    def _move_before_view(self, view_id: str) -> None:
        if view_id == "view1":
            return
        if view_id == "view2":
            if self._view1_pose is None:
                raise RuntimeError("view1 TCP pose is unavailable")
            self._capture_motion_steps.append({
                "name": "stage_2_view2",
                "result": self.motion.move_to_view2(
                    view1_tcp_pose=self._view1_pose,
                ),
            })
            return
        if view_id == "view3":
            if self._view1_pose is None:
                raise RuntimeError("view1 TCP pose is unavailable")
            self._capture_motion_steps.append({
                "name": "stage_3_view3",
                "result": self.motion.move_to_view3(
                    view1_tcp_pose=self._view1_pose,
                    current_tcp_pose=self.xarm.get_tcp_pose(is_radian=True),
                ),
            })
            return
        raise ValueError(f"unknown view ID: {view_id}")

    def capture_and_recognize(
        self, view_id: str, row: dict[str, str]
    ) -> ViewCandidate:
        self._move_before_view(view_id)
        # Current recognition imports are intentionally delayed until this live
        # phase; status/analyze/tests never load RealSense or the SAM3 service.
        from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
            HeldBookDetectionConfig,
            recognize_storage_space,
            run_from_rgbd,
        )
        from detection.pro_handbook.sam_py_demo.Storage_rev import (
            depth_filter_like_viewer,
        )
        from storage.config import storage_geometry_run_kwargs
        from storage.planner import evaluate_storage_capture_candidate
        from storage.models import StorageCaptureCandidate

        capture_dir = self.trial_directory / "captures" / view_id
        capture_dir.mkdir(parents=True, exist_ok=False)
        rgb_bgr, depth_u16, intr, depth_scale, capture_metadata = (
            self.camera_session.capture(
                capture_dir,
                depth_filter=depth_filter_like_viewer,
                save_capture_artifacts=True,
            )
        )
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        recognition_dir = capture_dir / "recognition"
        recognition, spines, ends, inference = recognize_storage_space(
            rgb,
            depth_u16=depth_u16,
            intr=intr,
            depth_scale=float(depth_scale),
            runtime=self.sam3_runtime,
            output_dir=recognition_dir,
            held_book_config=HeldBookDetectionConfig(enabled=True),
            held_book_effects_for_space_candidates=(
                row["condition"] == "with_held_book"
            ),
            allow_missing_selected_space=True,
            recognition_profile="E_noD",
            roi_boundary_mode="front_edge_parallel_v2",
        )
        raw_inference = dict(inference)
        if row["condition"] == "without_held_book":
            inference = self._without_ransac_false_positive_policy(inference)
        geometry_dir = capture_dir / "normal_geometry"
        pose = tuple(float(value) for value in self.xarm.get_tcp_pose(is_radian=True))
        try:
            result = run_from_rgbd(
                rgb,
                depth_u16,
                intr,
                float(depth_scale),
                shot_dir=geometry_dir,
                spine_instances=spines,
                end_instances=ends,
                precomputed_recognition=recognition,
                precomputed_inference_metadata=inference,
                roi_boundary_mode="front_edge_parallel_v2",
                held_book_config=HeldBookDetectionConfig(enabled=True),
                held_book_effects_for_space_candidates=(
                    row["condition"] == "with_held_book"
                ),
                **storage_geometry_run_kwargs(),
            )
            native = evaluate_storage_capture_candidate(
                label=view_id,
                capture_index=int(view_id[-1]),
                result=result,
                capture_tcp_pose=pose,
                book_width_mm=float(row["book_width_mm"]),
            )
        except RuntimeError as exc:
            native = StorageCaptureCandidate(
                label=view_id,
                capture_index=int(view_id[-1]),
                capture_tcp_pose=pose,
                shot_dir=str(geometry_dir),
                recognition_error=str(exc),
            )
        summary = raw_inference.get("held_book_detection", {})
        detected = tuple(int(value) for value in summary.get("held_book_spine_indices", []))
        state = _ViewState(
            native_candidate=native,
            rgb_bgr=np.asarray(rgb_bgr, dtype=np.uint8).copy(),
            rgb=np.asarray(rgb, dtype=np.uint8).copy(),
            depth_u16=np.asarray(depth_u16, dtype=np.uint16).copy(),
            intrinsics=intr,
            depth_scale=float(depth_scale),
            recognition=recognition,
            spine_instances=spines,
            end_instances=ends,
            inference_metadata=inference,
            capture_tcp_pose=pose,
            shot_dir=geometry_dir,
        )
        self._views[view_id] = state
        return ViewCandidate(
            view_id=view_id,
            pose_id=f"1011_capture_{view_id}",
            rgb_bgr=state.rgb_bgr,
            normal_candidate_id=(
                None if native.decision is None
                else str(native.decision.selected_space_id)
            ),
            usable=bool(native.usable),
            method_e_executed=True,
            method_e_detected_indices=detected,
            method_e_validated_for_exclusion=(
                row["condition"] == "with_held_book"
            ),
            metadata={
                "shot_dir": str(geometry_dir),
                "capture_metadata": capture_metadata,
                "method_e_raw_detected_indices": list(detected),
                "method_e_ransac_excluded_indices": (
                    list(detected)
                    if row["condition"] == "with_held_book" else []
                ),
                "sam3_executed": True,
            },
        )

    def select_normal_candidate(
        self, candidates: Sequence[ViewCandidate], row: dict[str, str]
    ) -> FrozenSelection:
        from storage.planner import select_best_storage_capture

        native = [self._views[item.view_id].native_candidate for item in candidates]
        selected, _reason = select_best_storage_capture(native)
        self._selected_native = selected
        self.camera_session.stop()
        selected_id = selected.decision.selected_space_id
        return FrozenSelection(
            view_id=str(selected.label),
            pose_id=f"1011_capture_{selected.label}",
            normal_candidate_id=str(selected_id),
        )

    def recalculate_from_artificial_mask(
        self,
        selected: FrozenSelection,
        candidate: ViewCandidate,
        mask: np.ndarray,
        method_e: Any,
        row: dict[str, str],
    ) -> ArtificialGeometry:
        from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
            HeldBookDetectionConfig,
            run_from_rgbd,
        )
        from storage.config import storage_geometry_run_kwargs
        from storage.planner import evaluate_storage_capture_candidate
        from xarm7.control.robot_base_coordinate import cam_mm_to_robot_mm

        state = self._views[selected.view_id]
        artificial_dir = self.trial_directory / "artificial_geometry"
        result = run_from_rgbd(
            state.rgb,
            state.depth_u16,
            state.intrinsics,
            state.depth_scale,
            shot_dir=artificial_dir,
            spine_instances=state.spine_instances,
            end_instances=state.end_instances,
            precomputed_recognition=state.recognition,
            precomputed_inference_metadata=state.inference_metadata,
            roi_boundary_mode="front_edge_parallel_v2",
            held_book_config=HeldBookDetectionConfig(enabled=True),
            held_book_effects_for_space_candidates=(
                row["condition"] == "with_held_book"
            ),
            selected_space_mask_override=np.asarray(mask, dtype=bool),
            selected_space_mask_override_source="roc_artificial_mask",
            selected_space_mask_override_expected_space_id=int(
                selected.normal_candidate_id
            ),
            **storage_geometry_run_kwargs(),
        )
        artificial = evaluate_storage_capture_candidate(
            label=selected.view_id,
            capture_index=int(selected.view_id[-1]),
            result=result,
            capture_tcp_pose=state.capture_tcp_pose,
            book_width_mm=float(row["book_width_mm"]),
        )
        self._artificial_native = artificial
        if not artificial.usable or artificial.decision is None or artificial.spacer_plan is None:
            return ArtificialGeometry(
                usable=False,
                target_position=None,
                target_orientation=None,
                metadata={
                    "failure_reason": artificial.failure_reason,
                    "view_reselected_after_artificial_error": False,
                    "candidate_reselected_after_artificial_error": False,
                    "gt_mask_modified_by_method_e": False,
                    "artificial_mask_modified_by_method_e": False,
                },
            )
        angle_rad, target_cam_m, res = result
        target_robot = cam_mm_to_robot_mm(
            _FrozenTcpArm(self.xarm, state.capture_tcp_pose),
            1000.0 * np.asarray(target_cam_m, dtype=np.float64).reshape(3),
        )
        plan = artificial.spacer_plan
        right_travel = None
        if (
            plan.triangular_geometry is not None
            and plan.triangular_geometry.right_tilted_support_plan is not None
        ):
            right_travel = -abs(
                float(plan.triangular_geometry.right_tilted_support_plan.arm_right_total_mm)
            )
        return ArtificialGeometry(
            usable=True,
            target_position=np.asarray(target_robot, dtype=float).reshape(3).tolist(),
            target_orientation={"angle_rad": float(angle_rad)},
            metadata={
                "classification": artificial.decision.classification,
                "spacer_required": bool(plan.spacer_required),
                "spacer_command_angle_deg": plan.spacer_command_angle_deg,
                "right_arm_travel_y_mm": right_travel,
                "artificial_geometry_shot_dir": str(artificial_dir),
                "artificial_mask_used_for_geometry_path": str(
                    artificial_dir / "artificial_mask_used_for_geometry.png"
                ),
                "selected_space_id": res.get("selected_space_id"),
                "selected_space_mask_override": res.get(
                    "sam3_inference_metadata", {}
                ).get("selected_space_mask_override", {}),
                "method_e_ransac_exclusion": list(method_e.ransac_excluded_indices),
                "view_reselected_after_artificial_error": False,
                "candidate_reselected_after_artificial_error": False,
                "gt_mask_modified_by_method_e": False,
                "artificial_mask_modified_by_method_e": False,
                "current_recognition_target_recalculation": True,
            },
        )

    def prepare_book_for_insertion_after_without_capture(
        self, row: dict[str, str]
    ) -> None:
        # Hand actuation is out of scope.  The condition callback may pause for
        # operator placement, but this adapter never closes the hand.
        self.condition_setup({**row, "phase": "post_without_capture_book_ready"})

    def execute_1011_storage_motion(
        self,
        selected: FrozenSelection,
        geometry: ArtificialGeometry,
        row: dict[str, str],
    ) -> dict[str, Any]:
        metadata = geometry.metadata
        if bool(metadata["spacer_required"]):
            angle = metadata.get("spacer_command_angle_deg")
            if angle is None:
                raise RuntimeError("spacer-required motion has no SP_ROT command angle")
            confirmation = self.sp_rot_range_confirmation(float(angle))
            self._capture_motion_steps.append({
                "name": "runtime_sp_rot_command_range_confirmation",
                "result": confirmation,
            })
        return execute_1011_motion_sequence(
            self.motion,
            reach_target_xyz_mm=list(geometry.target_position),
            classification=str(metadata["classification"]),
            spacer_required=bool(metadata["spacer_required"]),
            spacer_command_angle_deg=metadata.get("spacer_command_angle_deg"),
            right_arm_travel_y_mm=metadata.get("right_arm_travel_y_mm"),
            release_confirmation=self.release_confirmation,
            log_path=self.trial_directory / "motion_1011.json",
            prior_steps=self._capture_motion_steps,
        )
