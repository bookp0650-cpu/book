#!/usr/bin/env python3
"""Collect paired storage-recognition scenes without ever inserting a book.

One scene consists of the current storage-recognition flow twice against the
same shelf arrangement:

1. without a held book
2. with a held book

The module deliberately stops immediately after current view selection and
the selected triangular-space mask correction.  It does not call the storage
insertion, spacer, approach, release, or post-insertion helpers.

Live mode initializes RealSense, ROS, xArm, Dynamixel, and SAM3.  ``--dry-run``
does none of those things and writes no files.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = PROJECT_ROOT / "captures" / "thesis" / "stor"
WITHOUT_ROOT = OUTPUT_ROOT / "without_HeldBook"
WITH_ROOT = OUTPUT_ROOT / "with_HeldBook"
CVAT_ROOT = OUTPUT_ROOT / "cvat"
CVAT_OVERLAY_ROOT = CVAT_ROOT / "final_space_overlay"
CURRENT_STORAGE_MODULE = "Strage_by_Detection1006"
DEFAULT_START_SCENE = 1
DEFAULT_END_SCENE = 50
MIN_SCENE = 1
MAX_SCENE = 9999
# This collection is intentionally 35 mm above the current normal-storage
# capture height.  Keep the shared storage/ROC offset unchanged.
COLLECTION_CAPTURE_Z_RAISE_MM = 35.0


class UserRequestedStop(Exception):
    """Normal, prompt-driven stop requested with q/quit."""


@dataclass
class ViewRecord:
    view_id: str
    capture_index: int
    view_dir: Path
    capture_tcp_pose: tuple[float, ...] | None = None
    result: tuple[float, np.ndarray, dict[str, Any]] | None = None
    candidate: Any = None
    shot_dir: Path | None = None
    recognition_error: str = ""


@dataclass(frozen=True)
class CaptureHeightRecord:
    base_storage_z_offset_mm: float
    collection_z_raise_mm: float
    commanded_z_offset_mm: float
    reference_tcp_pose: tuple[float, ...]
    post_move_tcp_pose: tuple[float, ...]

    @property
    def measured_z_delta_mm(self) -> float:
        return float(self.post_move_tcp_pose[2] - self.reference_tcp_pose[2])


@dataclass(frozen=True)
class ConditionOutcome:
    condition: str
    scene_id: int
    scene_dir: Path
    selected_view: str
    selected_shot_dir: Path
    selected_rgb_path: Path
    selected_overlay_path: Path
    selection_reason: str
    view3_used: bool


@dataclass(frozen=True)
class CollectionStatus:
    without_completed_scene_ids: tuple[int, ...]
    with_completed_scene_ids: tuple[int, ...]
    without_capture_count: int
    with_capture_count: int
    without_selected_rgb_count: int
    with_selected_rgb_count: int

    @property
    def completed_pair_count(self) -> int:
        return len(
            set(self.without_completed_scene_ids)
            & set(self.with_completed_scene_ids)
        )


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            _json_safe(value),
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        handle.write("\n")


def _save_rgb_png_new(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(
                handle, format="PNG"
            )
    except BaseException:
        if path.exists() and path.stat().st_size == 0:
            path.unlink()
        raise


def _copy_file_new(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with source.open("rb") as read_handle, destination.open("xb") as write_handle:
            shutil.copyfileobj(read_handle, write_handle)
    except BaseException:
        if destination.exists() and destination.stat().st_size == 0:
            destination.unlink()
        raise
    shutil.copystat(source, destination)


def _scene_dir(root: Path, scene_id: int) -> Path:
    return root / f"scene_{scene_id:04d}"


def _root_for_condition(condition: str) -> Path:
    if condition == "without_HeldBook":
        return WITHOUT_ROOT
    if condition == "with_HeldBook":
        return WITH_ROOT
    raise ValueError(f"unknown condition: {condition}")


def _rgb_dir(condition: str) -> Path:
    return _root_for_condition(condition) / "RGB"


def _rgb_path(condition: str, scene_id: int) -> Path:
    return _rgb_dir(condition) / f"{scene_id:04d}.png"


def _condition_cvat_name(condition: str, scene_id: int) -> str:
    prefix = "wo" if condition == "without_HeldBook" else "w"
    return f"{prefix}{scene_id:04d}.png"


def _planned_paths(scene_id: int, condition: str = "both") -> list[Path]:
    conditions = (
        ("without_HeldBook", "with_HeldBook")
        if condition == "both"
        else (condition,)
    )
    paths: list[Path] = []
    for item in conditions:
        name = _condition_cvat_name(item, scene_id)
        paths.extend(
            [
                _scene_dir(_root_for_condition(item), scene_id),
                _rgb_path(item, scene_id),
                CVAT_ROOT / name,
                CVAT_OVERLAY_ROOT / name,
            ]
        )
    return paths


def _read_scene_metadata(condition: str, scene_id: int) -> dict[str, Any] | None:
    path = _scene_dir(_root_for_condition(condition), scene_id) / "scene_metadata.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict):
        return None
    try:
        metadata_scene_id = int(value.get("scene_id", -1))
    except (TypeError, ValueError):
        return None
    if metadata_scene_id != scene_id:
        return None
    if value.get("condition") != condition or not value.get("selected_view"):
        return None
    return value


def _condition_is_complete(condition: str, scene_id: int) -> bool:
    if not _condition_core_is_complete(condition, scene_id):
        return False
    scene_dir = _scene_dir(_root_for_condition(condition), scene_id)
    name = _condition_cvat_name(condition, scene_id)
    return bool(
        _files_identical(scene_dir / "selected_rgb.png", CVAT_ROOT / name)
        and _files_identical(
            scene_dir / "selected_final_space_overlay.png",
            CVAT_OVERLAY_ROOT / name,
        )
    )


def _condition_core_is_complete(condition: str, scene_id: int) -> bool:
    """Return whether capture/selection artifacts exist before CVAT publishing."""
    scene_dir = _scene_dir(_root_for_condition(condition), scene_id)
    metadata = _read_scene_metadata(condition, scene_id)
    if metadata is None:
        return False
    selected_view = metadata.get("selected_view")
    selected_shot_dir = metadata.get("selected_shot_dir")
    if selected_view not in {"view1", "view2", "view3"}:
        return False
    if not isinstance(selected_shot_dir, str) or not selected_shot_dir:
        return False
    relative_shot_dir = Path(selected_shot_dir)
    if relative_shot_dir.is_absolute():
        return False
    shot_dir = scene_dir / relative_shot_dir
    try:
        shot_dir.resolve().relative_to(scene_dir.resolve())
        captured_rgb = np.load(
            shot_dir / "input_rgb.npy",
            allow_pickle=False,
        )
    except (OSError, ValueError):
        return False
    try:
        return bool(
            shot_dir.is_dir()
            and (shot_dir / "input_rgb.npy").is_file()
            and (shot_dir / "final_space_overlay.png").is_file()
            and (scene_dir / "selected_rgb.png").is_file()
            and (scene_dir / "selected_final_space_overlay.png").is_file()
            and _rgb_path(condition, scene_id).is_file()
            and _pixels_equal_png(
                scene_dir / "selected_rgb.png",
                captured_rgb,
            )
            and _files_identical(
                scene_dir / "selected_rgb.png",
                _rgb_path(condition, scene_id),
            )
            and _files_identical(
                shot_dir / "final_space_overlay.png",
                scene_dir / "selected_final_space_overlay.png",
            )
        )
    except (OSError, ValueError):
        return False


def _files_identical(first: Path, second: Path) -> bool:
    if not first.is_file() or not second.is_file():
        return False
    if first.stat().st_size != second.stat().st_size:
        return False
    with first.open("rb") as first_handle, second.open("rb") as second_handle:
        while True:
            first_chunk = first_handle.read(1024 * 1024)
            second_chunk = second_handle.read(1024 * 1024)
            if first_chunk != second_chunk:
                return False
            if not first_chunk:
                return True


def _reconcile_completed_condition_outputs(condition: str, scene_id: int) -> bool:
    """Publish missing CVAT copies without overwriting any existing file."""
    if not _condition_core_is_complete(condition, scene_id):
        return False
    scene_dir = _scene_dir(_root_for_condition(condition), scene_id)
    name = _condition_cvat_name(condition, scene_id)
    pairs = (
        (scene_dir / "selected_rgb.png", CVAT_ROOT / name),
        (
            scene_dir / "selected_final_space_overlay.png",
            CVAT_OVERLAY_ROOT / name,
        ),
    )
    for source, destination in pairs:
        if destination.exists():
            if not _files_identical(source, destination):
                raise FileExistsError(
                    "Refusing to overwrite conflicting completed output: "
                    f"{destination}"
                )
            continue
        _copy_file_new(source, destination)
        print(f"[RESUME] restored missing published copy: {destination}")
    return _condition_is_complete(condition, scene_id)


def _preflight_scene_range(
    start_scene: int,
    end_scene: int,
    condition: str = "both",
    *,
    allow_completed: bool = False,
) -> None:
    collisions = [
        path
        for scene_id in range(start_scene, end_scene + 1)
        for item in (
            ("without_HeldBook", "with_HeldBook")
            if condition == "both"
            else (condition,)
        )
        if not (allow_completed and _condition_is_complete(item, scene_id))
        for path in _planned_paths(scene_id, item)
        if path.exists()
        and not (
            path == _scene_dir(_root_for_condition(item), scene_id)
            and path.is_dir()
            and not any(path.iterdir())
        )
    ]
    if collisions:
        preview = "\n".join(f"  - {path}" for path in collisions[:20])
        suffix = "\n  ..." if len(collisions) > 20 else ""
        raise FileExistsError(
            "Refusing to overwrite existing collection data:\n"
            f"{preview}{suffix}\n"
            "Choose the next unused --start-scene or archive the partial scene "
            "manually after inspection."
        )


def _scene_ids(root: Path) -> list[int]:
    values: list[int] = []
    for path in root.glob("scene_[0-9][0-9][0-9][0-9]"):
        try:
            values.append(int(path.name.removeprefix("scene_")))
        except ValueError:
            continue
    return sorted(set(values))


def _completed_scene_ids(condition: str) -> tuple[int, ...]:
    root = _root_for_condition(condition)
    return tuple(
        scene_id
        for scene_id in _scene_ids(root)
        if _condition_is_complete(condition, scene_id)
    )


def _capture_count(condition: str) -> int:
    root = _root_for_condition(condition)
    shot_dirs: set[Path] = set()
    for scene_id in _scene_ids(root):
        scene_dir = _scene_dir(root, scene_id)
        for name in ("input_rgb.npy", "input.png"):
            shot_dirs.update(path.parent for path in scene_dir.glob(f"view*/**/{name}"))
    return len(shot_dirs)


def collection_status() -> CollectionStatus:
    return CollectionStatus(
        without_completed_scene_ids=_completed_scene_ids("without_HeldBook"),
        with_completed_scene_ids=_completed_scene_ids("with_HeldBook"),
        without_capture_count=_capture_count("without_HeldBook"),
        with_capture_count=_capture_count("with_HeldBook"),
        without_selected_rgb_count=len(
            list(_rgb_dir("without_HeldBook").glob("[0-9][0-9][0-9][0-9].png"))
        ),
        with_selected_rgb_count=len(
            list(_rgb_dir("with_HeldBook").glob("[0-9][0-9][0-9][0-9].png"))
        ),
    )


def _print_collection_status(
    *,
    current_scene_id: int | None = None,
    current_condition: str | None = None,
    selected_view: str | None = None,
    save_path: Path | None = None,
) -> None:
    status = collection_status()
    print("=" * 52)
    print("STORAGE RECOGNITION COLLECTION STATUS")
    print(f"With completed scenes: {len(status.with_completed_scene_ids)}")
    print(f"Without completed scenes: {len(status.without_completed_scene_ids)}")
    print(f"With captured images: {status.with_capture_count}")
    print(f"Without captured images: {status.without_capture_count}")
    print(f"With selected RGB images: {status.with_selected_rgb_count}")
    print(f"Without selected RGB images: {status.without_selected_rgb_count}")
    print(f"Completed pairs: {status.completed_pair_count}")
    if current_scene_id is not None:
        print(f"Current scene ID: {current_scene_id:04d}")
    if current_condition is not None:
        print(f"Current condition: {current_condition}")
    if selected_view is not None:
        print(f"Selected view: {selected_view}")
    if save_path is not None:
        print(f"Saved selected RGB: {save_path}")
    print("=" * 52)


def _load_rgb_path(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        rgb = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB")).copy()
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError(
            f"expected RGB uint8 HxWx3 at {path}, "
            f"got {array.shape} {array.dtype}"
        )
    return array


def _pixels_equal_png(path: Path, rgb: np.ndarray) -> bool:
    if not path.is_file():
        return False
    return bool(np.array_equal(_load_rgb_path(path), np.asarray(rgb)))


def _legacy_scene_metadata_paths(source_root: Path) -> list[Path]:
    paths = list(
        source_root.glob("scene_[0-9][0-9][0-9][0-9]/scene_metadata.json")
    )
    paths.extend(source_root.glob("[0-9]*/scene_metadata.json"))
    return sorted(set(paths))


def _metadata_scene_id(metadata_path: Path, metadata: dict[str, Any]) -> int | None:
    try:
        scene_id = int(metadata["scene_id"])
    except (KeyError, TypeError, ValueError):
        return None
    return scene_id if MIN_SCENE <= scene_id <= MAX_SCENE else None


def _resolve_selected_source(
    source_root: Path,
    metadata_path: Path,
    metadata: dict[str, Any],
) -> Path | None:
    selected_view = metadata.get("selected_view")
    if not selected_view:
        return None
    selected_shot = metadata.get("selected_shot_dir")
    candidates: list[Path] = []
    if selected_shot:
        shot_dir = metadata_path.parent / str(selected_shot)
        candidates.extend((shot_dir / "input_rgb.npy", shot_dir / "input.png"))
    for view in metadata.get("views", []):
        if not isinstance(view, dict) or view.get("view_id") != selected_view:
            continue
        for key in ("rgb_path", "source_image_path"):
            if view.get(key):
                candidates.append(source_root / str(view[key]))
        if view.get("shot_dir"):
            shot = source_root / str(view["shot_dir"])
            candidates.extend((shot / "input_rgb.npy", shot / "input.png"))
    candidates.extend(
        path
        for name in ("input_rgb.npy", "input.png")
        for path in metadata_path.parent.glob(f"{selected_view}/**/{name}")
    )
    return next((path for path in candidates if path.is_file()), None)


def aggregate_selected_rgb(
    *,
    condition: str,
    source_root: Path | None = None,
) -> dict[str, int]:
    root = Path(source_root) if source_root is not None else _root_for_condition(condition)
    counts = {"saved": 0, "already_identical": 0, "skipped_incomplete": 0}
    for metadata_path in _legacy_scene_metadata_paths(root):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            counts["skipped_incomplete"] += 1
            continue
        if not isinstance(metadata, dict):
            counts["skipped_incomplete"] += 1
            continue
        scene_id = _metadata_scene_id(metadata_path, metadata)
        source = _resolve_selected_source(root, metadata_path, metadata)
        if scene_id is None or source is None:
            counts["skipped_incomplete"] += 1
            continue
        rgb = _load_rgb_path(source)
        destination = _rgb_path(condition, scene_id)
        if destination.exists():
            if not _pixels_equal_png(destination, rgb):
                raise FileExistsError(
                    f"refusing to overwrite non-identical selected RGB: {destination}"
                )
            counts["already_identical"] += 1
            continue
        _save_rgb_png_new(destination, rgb)
        if not _pixels_equal_png(destination, rgb):
            raise RuntimeError(f"saved PNG pixel mismatch: {destination}")
        counts["saved"] += 1
    return counts


def _print_condition_header(scene_id: int, end_scene: int, condition: str) -> None:
    label = (
        "WITHOUT HELD BOOK"
        if condition == "without_HeldBook"
        else "WITH HELD BOOK"
    )
    print("=" * 40)
    print("STORAGE RECOGNITION DATA COLLECTION")
    print(f"Scene: {scene_id} / {end_scene}")
    print(f"Condition: {label}")
    print("=" * 40)


def _print_scene_completed(scene_id: int, end_scene: int) -> None:
    print(f"Scene {scene_id} / {end_scene} completed.")
    print(f"Remaining requested scene IDs: {max(0, end_scene - scene_id)}")


def _prompt_or_stop(message: str, input_fn: Callable[[str], str] = input) -> None:
    answer = input_fn(message).strip().lower()
    if answer in {"q", "quit"}:
        raise UserRequestedStop


def _wait_xarm_motion_done(xarm7: Any, timeout: float = 10.0) -> None:
    start_time = time.monotonic()
    moving_detected = False
    while True:
        result = xarm7.arm.get_is_moving()
        if isinstance(result, bool):
            moving = result
        elif isinstance(result, (tuple, list)) and len(result) >= 2:
            if int(result[0]) != 0:
                raise RuntimeError(f"get_is_moving failed: {result}")
            moving = bool(result[1])
        else:
            raise RuntimeError(f"unexpected get_is_moving result: {result}")
        moving_detected |= moving
        if moving_detected and not moving:
            return
        elapsed = time.monotonic() - start_time
        if elapsed >= 1.0 and not moving_detected and not moving:
            return
        if elapsed >= timeout:
            raise RuntimeError(f"xArm motion timeout: {elapsed:.1f} sec")
        time.sleep(0.02)


def _assert_xarm_ready(xarm7: Any, label: str) -> None:
    state = xarm7.get_state()
    error = int(xarm7.arm.error_code)
    warning = int(xarm7.arm.warn_code)
    print(f"[COLLECTION] {label}: state={state}, error={error}, warn={warning}")
    if state in (4, 5) or error != 0:
        raise RuntimeError(
            f"xArm abnormal {label}: state={state}, error={error}, warn={warning}"
        )


def _restore_reference_pose(xarm7: Any) -> None:
    """Return to the established storage capture joint reference."""
    ret = xarm7.moveJ_to_capture_right_strage(asynchronous=False)
    print("[COLLECTION] return to storage reference ret =", ret)
    if ret != 0:
        raise RuntimeError(f"return to storage reference failed: ret={ret}")
    _assert_xarm_ready(xarm7, "at storage reference")


def _collection_capture_z_offset_mm(storage: Any) -> float:
    base_offset = float(storage.STORAGE_CAPTURE_Z_OFFSET_MM)
    z_offset = base_offset + COLLECTION_CAPTURE_Z_RAISE_MM
    if not math.isfinite(base_offset) or not math.isfinite(z_offset):
        raise RuntimeError(
            "storage collection capture Z offsets must be finite: "
            f"base={base_offset}, collection={z_offset}"
        )
    return z_offset


def _move_to_view1_pose(xarm7: Any, storage: Any) -> CaptureHeightRecord:
    _restore_reference_pose(xarm7)
    reference_tcp_pose = _pose_tuple(xarm7)
    base_offset = float(storage.STORAGE_CAPTURE_Z_OFFSET_MM)
    z_offset = _collection_capture_z_offset_mm(storage)
    ret = xarm7.moveL_z_offset(z_offset=z_offset, asynchronous=False)
    print(
        "[COLLECTION] storage-recognition experiment capture Z offset="
        f"{z_offset:+.2f} mm "
        f"(normal {base_offset:+.2f} mm + raise "
        f"{COLLECTION_CAPTURE_Z_RAISE_MM:+.2f} mm) ret={ret}"
    )
    if ret != 0:
        raise RuntimeError(f"storage capture Z offset failed: ret={ret}")
    _assert_xarm_ready(xarm7, "before view1 capture")
    post_move_tcp_pose = _pose_tuple(xarm7)
    record = CaptureHeightRecord(
        base_storage_z_offset_mm=base_offset,
        collection_z_raise_mm=COLLECTION_CAPTURE_Z_RAISE_MM,
        commanded_z_offset_mm=z_offset,
        reference_tcp_pose=reference_tcp_pose,
        post_move_tcp_pose=post_move_tcp_pose,
    )
    print(
        "[COLLECTION] measured TCP Z delta from reference="
        f"{record.measured_z_delta_mm:+.3f} mm"
    )
    return record


def _pose_tuple(xarm7: Any) -> tuple[float, ...]:
    return tuple(
        np.asarray(xarm7.get_tcp_pose(is_radian=True), dtype=np.float64)
        .reshape(6)
        .tolist()
    )


def _shot_dir_from_result(
    state: ViewRecord,
    storage: Any,
) -> Path | None:
    if state.result is not None:
        value = state.result[2].get("shot_dir")
        if value:
            return Path(str(value))
    recovered = storage._latest_capture_shot_dir(state.view_dir)
    return Path(recovered) if recovered else None


def _capture_view(
    state: ViewRecord,
    *,
    storage: Any,
    run_capture: Callable[..., Any],
    camera_session: Any,
    recognition_kwargs: dict[str, Any],
    after_capture_action: Callable[[], None] | None = None,
) -> None:
    callback_reached = False

    def after_capture() -> None:
        nonlocal callback_reached
        callback_reached = True
        if after_capture_action is not None:
            after_capture_action()

    try:
        state.result = run_capture(
            out_dir=state.view_dir,
            after_capture_callback=after_capture,
            show_debug_images=False,
            target_3d_mode=storage.STORAGE_TARGET_3D_MODE,
            camera_session=camera_session,
            **recognition_kwargs,
        )
    except RuntimeError as exc:
        if not storage._is_retryable_storage_recognition_error(exc):
            raise
        state.recognition_error = str(exc)
        print(f"[COLLECTION] {state.view_id} recognition failure: {exc}")
    if not callback_reached:
        raise RuntimeError(f"{state.view_id} capture callback was not reached")
    state.shot_dir = _shot_dir_from_result(state, storage)


def _evaluate_view(state: ViewRecord, storage: Any) -> None:
    if state.result is None:
        state.candidate = storage.StorageCaptureCandidate(
            label=state.view_id,
            capture_index=state.capture_index,
            capture_tcp_pose=state.capture_tcp_pose,
            shot_dir=str(state.shot_dir) if state.shot_dir else None,
            recognition_error=(
                state.recognition_error or "recognition result is missing"
            ),
        )
    else:
        state.candidate = storage.evaluate_storage_capture_candidate(
            label=state.view_id,
            capture_index=state.capture_index,
            result=state.result,
            capture_tcp_pose=state.capture_tcp_pose,
        )
    if state.candidate.decision is not None:
        storage.log_storage_space_classification(
            state.candidate.decision, f"{state.view_id} capture"
        )
    storage.log_storage_capture_candidate(
        state.candidate,
        continue_to_second_capture=(state.capture_index == 1),
    )


def _candidate_metadata(candidate: Any) -> dict[str, Any]:
    decision = getattr(candidate, "decision", None)
    width_info = getattr(candidate, "selected_space_width_info", None)
    return {
        "label": getattr(candidate, "label", None),
        "capture_index": getattr(candidate, "capture_index", None),
        "usable": bool(getattr(candidate, "usable", False)),
        "failure_reason": getattr(candidate, "failure_reason", None),
        "classification": getattr(decision, "classification", None),
        "physical_bottleneck_mm": getattr(
            candidate, "physical_bottleneck_mm", None
        ),
        "selected_space_width_info": width_info,
    }


def _save_selected_outputs(
    *,
    condition: str,
    scene_id: int,
    scene_dir: Path,
    selected_state: ViewRecord,
    selected: Any,
    selected_metadata: dict[str, Any],
    selection_reason: str,
    states: list[ViewRecord],
    capture_height: CaptureHeightRecord,
    storage: Any,
    load_saved_capture_rgb: Callable[[Path], np.ndarray],
) -> ConditionOutcome:
    if selected_state.shot_dir is None:
        raise RuntimeError("selected view shot directory is missing")
    overlay_source = selected_state.shot_dir / "final_space_overlay.png"
    if not overlay_source.is_file():
        raise FileNotFoundError(overlay_source)

    selected_rgb_path = scene_dir / "selected_rgb.png"
    aggregate_rgb_path = _rgb_path(condition, scene_id)
    selected_overlay_path = scene_dir / "selected_final_space_overlay.png"
    selected_rgb = load_saved_capture_rgb(selected_state.shot_dir)
    _save_rgb_png_new(selected_rgb_path, selected_rgb)
    _save_rgb_png_new(aggregate_rgb_path, selected_rgb)
    if not _pixels_equal_png(aggregate_rgb_path, selected_rgb):
        raise RuntimeError(f"saved PNG pixel mismatch: {aggregate_rgb_path}")
    _copy_file_new(overlay_source, selected_overlay_path)

    metadata_path = scene_dir / "scene_metadata.json"
    _write_json_new(
        metadata_path,
        {
            "scene_id": scene_id,
            "condition": condition,
            "storage_source_module": CURRENT_STORAGE_MODULE,
            "storage_target_3d_mode": selected_metadata.get("target_3d_mode"),
            "selected_view": selected_state.view_id,
            "selected_space_id": selected_metadata.get("selected_space_id"),
            "selection_reason": selection_reason,
            "selected_capture_tcp_pose": selected_state.capture_tcp_pose,
            "coordinate_transform_capture_tcp_pose": (
                selected_state.capture_tcp_pose
            ),
            "coordinate_transform_tcp_pose_source": (
                "selected_view_capture_time_tcp_pose"
            ),
            "capture_pose_available_for_coordinate_transform": True,
            "coordinate_transform_executed": False,
            "selected_shot_dir": str(
                selected_state.shot_dir.relative_to(scene_dir)
            ),
            "selected_rgb": selected_rgb_path.name,
            "aggregate_rgb": str(aggregate_rgb_path.relative_to(scene_dir.parent)),
            "selected_final_space_overlay": selected_overlay_path.name,
            "view3_used": len(states) == 3,
            "view_definition": {
                "reference_motion": "moveJ_to_capture_right_strage",
                "base_storage_capture_z_offset_mm": (
                    capture_height.base_storage_z_offset_mm
                ),
                "collection_z_raise_from_base_mm": (
                    capture_height.collection_z_raise_mm
                ),
                "planned_capture_z_offset_mm": (
                    capture_height.commanded_z_offset_mm
                ),
                "commanded_capture_z_offset_mm": (
                    capture_height.commanded_z_offset_mm
                ),
                "reference_tcp_pose": capture_height.reference_tcp_pose,
                "post_z_move_tcp_pose": capture_height.post_move_tcp_pose,
                "measured_z_delta_after_move_mm": (
                    capture_height.measured_z_delta_mm
                ),
                "planned_view2_y_offset_from_view1_mm": float(
                    storage.SECOND_CAPTURE_DY_MM
                ),
                "planned_view3_y_offset_from_view1_mm": float(
                    -storage.SECOND_CAPTURE_DY_MM
                ),
                "view1_tcp_z_mm": float(
                    states[0].capture_tcp_pose[2]
                    if states[0].capture_tcp_pose is not None
                    else 0.0
                ),
                "view1_y_offset_from_reference_mm": 0.0,
                "view2_y_offset_from_view1_mm": (
                    float(states[1].capture_tcp_pose[1])
                    - float(states[0].capture_tcp_pose[1])
                    if len(states) >= 2
                    and states[0].capture_tcp_pose is not None
                    and states[1].capture_tcp_pose is not None
                    else None
                ),
                "view3_is_symmetric_about_view1": len(states) == 3,
                "same_code_path_for_both_conditions": True,
                "physical_camera_pose_guarantee": (
                    "TCP pose is recorded for comparison; physical camera pose "
                    "is not independently measured"
                ),
            },
            "held_book_application_policy": selected_metadata.get(
                "held_book_application_policy",
                {},
            ),
            "views": [
                {
                    "view_id": state.view_id,
                    "capture_index": state.capture_index,
                    "capture_tcp_pose": state.capture_tcp_pose,
                    "shot_dir": (
                        str(state.shot_dir.relative_to(scene_dir))
                        if state.shot_dir is not None
                        else None
                    ),
                    "recognition_error": state.recognition_error,
                    "candidate": _candidate_metadata(state.candidate),
                }
                for state in states
            ],
            "insertion_executed": False,
            "spacer_motion_executed": False,
            "shelf_release_executed": False,
            "created_at": _now_iso(),
        },
    )
    return ConditionOutcome(
        condition=condition,
        scene_id=scene_id,
        scene_dir=scene_dir,
        selected_view=selected_state.view_id,
        selected_shot_dir=selected_state.shot_dir,
        selected_rgb_path=selected_rgb_path,
        selected_overlay_path=selected_overlay_path,
        selection_reason=selection_reason,
        view3_used=len(states) == 3,
    )


def run_recognition_condition(
    *,
    condition: str,
    scene_id: int,
    scene_dir: Path,
    xarm7: Any,
    camera_session_factory: Callable[[], Any],
    storage: Any,
    run_capture: Callable[..., Any],
    apply_selected_correction: Callable[..., Any],
    load_saved_capture_rgb: Callable[[Path], np.ndarray],
    settle_sleep: Callable[[float], None] = time.sleep,
) -> ConditionOutcome:
    """Own one new camera session for one condition, then stop it."""
    if condition not in {"without_HeldBook", "with_HeldBook"}:
        raise ValueError(f"unknown condition: {condition}")
    if scene_dir.exists():
        if not scene_dir.is_dir() or any(scene_dir.iterdir()):
            raise FileExistsError(
                "refusing to overwrite non-empty condition scene: "
                f"{scene_dir}"
            )
    else:
        scene_dir.mkdir(parents=True, exist_ok=False)
    states: list[ViewRecord] = []
    selected = None
    selection_reason = ""
    held_book_effects_enabled = condition == "with_HeldBook"
    recognition_kwargs = dict(storage.storage_geometry_run_kwargs())
    recognition_kwargs["recognition_profile"] = "E_noD"
    recognition_kwargs.pop("target_3d_mode", None)
    recognition_kwargs.update(
        {
            # Method E is executed for both conditions.  In the experimentally
            # known Without condition its result remains diagnostic only, so a
            # false positive cannot remove a shelf book from RANSAC or block a
            # storage-space candidate.
            "held_book_detection_enabled": True,
            "held_book_effects_for_space_candidates": held_book_effects_enabled,
            "held_book_effects_for_ransac": held_book_effects_enabled,
        }
    )

    capture_height = _move_to_view1_pose(xarm7, storage)
    camera_session = camera_session_factory()
    if camera_session is None:
        raise RuntimeError("camera_session_factory returned None")
    try:
        camera_session.start()
        view1 = ViewRecord("view1", 1, scene_dir / "view1")
        states.append(view1)
        settle_sleep(float(storage.STORAGE_SETTLE_AFTER_GRASP_SEC))

        def move_to_view2() -> None:
            view1.capture_tcp_pose = _pose_tuple(xarm7)
            ret = xarm7.moveL_y_offset(
                storage.SECOND_CAPTURE_DY_MM,
                velocity=storage.CAPTURE_SHIFT_VELOCITY_MM_S * 1.5,
                acceleration=storage.CAPTURE_SHIFT_ACCELERATION_MM_S2 * 1.5,
                asynchronous=True,
            )
            if ret != 0:
                raise RuntimeError(f"move to view2 capture pose failed: ret={ret}")

        _capture_view(
            view1,
            storage=storage,
            run_capture=run_capture,
            camera_session=camera_session,
            recognition_kwargs=recognition_kwargs,
            after_capture_action=move_to_view2,
        )
        if view1.capture_tcp_pose is None:
            raise RuntimeError("view1 capture TCP pose is missing")
        _wait_xarm_motion_done(xarm7)
        _assert_xarm_ready(xarm7, "before view2 capture")
        settle_sleep(float(storage.STORAGE_SETTLE_AFTER_MOVE_SEC))

        view2 = ViewRecord("view2", 2, scene_dir / "view2")
        states.append(view2)
        view2.capture_tcp_pose = _pose_tuple(xarm7)
        _capture_view(
            view2,
            storage=storage,
            run_capture=run_capture,
            camera_session=camera_session,
            recognition_kwargs=recognition_kwargs,
        )

        if (
            view1.shot_dir is not None
            and view2.shot_dir is not None
            and view1.shot_dir.resolve() == view2.shot_dir.resolve()
        ):
            raise RuntimeError("view1/view2 resolved to the same shot directory")

        _evaluate_view(view1, storage)
        _evaluate_view(view2, storage)
        candidates = [view1.candidate, view2.candidate]
        if any(candidate.usable for candidate in candidates):
            selected, selection_reason = storage.select_best_storage_capture(
                candidates
            )
            storage.log_two_view_selection(
                candidates, selected, selection_reason
            )
        else:
            first_pose = np.asarray(
                view1.capture_tcp_pose, dtype=np.float64
            ).reshape(6)
            current_pose = np.asarray(
                xarm7.get_tcp_pose(is_radian=True), dtype=np.float64
            ).reshape(6)
            third_target_y = float(first_pose[1]) - storage.SECOND_CAPTURE_DY_MM
            third_dy = third_target_y - float(current_pose[1])
            print(
                "[COLLECTION] view1/view2 unusable; "
                f"capturing symmetric view3 with dY={third_dy:.3f} mm"
            )
            ret = xarm7.moveL_y_offset(
                third_dy,
                velocity=storage.THIRD_CAPTURE_VELOCITY_MM_S,
                acceleration=storage.THIRD_CAPTURE_ACCELERATION_MM_S2,
                asynchronous=True,
            )
            if ret != 0:
                raise RuntimeError(f"move to view3 capture pose failed: ret={ret}")
            _wait_xarm_motion_done(xarm7)
            _assert_xarm_ready(xarm7, "before view3 capture")
            settle_sleep(float(storage.STORAGE_SETTLE_AFTER_MOVE_SEC))

            view3 = ViewRecord("view3", 3, scene_dir / "view3")
            states.append(view3)
            view3.capture_tcp_pose = _pose_tuple(xarm7)
            _capture_view(
                view3,
                storage=storage,
                run_capture=run_capture,
                camera_session=camera_session,
                recognition_kwargs=recognition_kwargs,
            )
            _evaluate_view(view3, storage)
            candidates.append(view3.candidate)
            if not view3.candidate.usable:
                details = "; ".join(
                    f"{candidate.label}={candidate.failure_reason}"
                    for candidate in candidates
                )
                raise RuntimeError(f"all three storage views unusable: {details}")
            selected = view3.candidate
            selection_reason = "view1 and view2 unusable; view3 usable"
            storage.log_two_view_selection(
                candidates, selected, selection_reason
            )
    finally:
        camera_session.stop()

    if selected is None or selected.result is None or selected.decision is None:
        raise RuntimeError("selected storage candidate is incomplete")
    _, first_target_cam, selected_metadata = selected.result
    _corrected_target, corrected_metadata = apply_selected_correction(
        selected_metadata,
        first_target_cam,
        space_type=selected.decision.classification,
    )
    selected_state = next(state for state in states if state.candidate is selected)
    return _save_selected_outputs(
        condition=condition,
        scene_id=scene_id,
        scene_dir=scene_dir,
        selected_state=selected_state,
        selected=selected,
        selected_metadata=corrected_metadata,
        selection_reason=selection_reason,
        states=states,
        capture_height=capture_height,
        storage=storage,
        load_saved_capture_rgb=load_saved_capture_rgb,
    )


def _publish_cvat_outcome(outcome: ConditionOutcome) -> None:
    name = _condition_cvat_name(outcome.condition, outcome.scene_id)
    _copy_file_new(outcome.selected_rgb_path, CVAT_ROOT / name)
    _copy_file_new(
        outcome.selected_overlay_path,
        CVAT_OVERLAY_ROOT / name,
    )


def _publish_cvat_pair(
    without_outcome: ConditionOutcome,
    with_outcome: ConditionOutcome,
) -> None:
    for outcome in (without_outcome, with_outcome):
        _publish_cvat_outcome(outcome)


def run_scene_pair(
    *,
    scene_id: int,
    end_scene: int,
    xarm7: Any,
    hand_worker: Any,
    camera_session_factory: Callable[[], Any],
    storage: Any,
    run_capture: Callable[..., Any],
    apply_selected_correction: Callable[..., Any],
    load_saved_capture_rgb: Callable[[Path], np.ndarray],
    input_fn: Callable[[str], str] = input,
    hand_already_open: bool = False,
    settle_sleep: Callable[[float], None] = time.sleep,
) -> tuple[ConditionOutcome, ConditionOutcome]:
    """Collect one paired scene with explicit, stationary hand prompts."""
    _restore_reference_pose(xarm7)
    if not hand_already_open:
        _prompt_or_stop(
            "Support/remove any held book if present, then press Enter to open "
            "the hand (q to stop): ",
            input_fn,
        )
        hand_worker.open_until_full(asynchronous=False)
    _prompt_or_stop(
        f"Prepare shelf arrangement for scene {scene_id}; confirm NO held book, "
        "then press Enter (q to stop): ",
        input_fn,
    )

    _print_condition_header(scene_id, end_scene, "without_HeldBook")
    without_outcome = run_recognition_condition(
        condition="without_HeldBook",
        scene_id=scene_id,
        scene_dir=_scene_dir(WITHOUT_ROOT, scene_id),
        xarm7=xarm7,
        camera_session_factory=camera_session_factory,
        storage=storage,
        run_capture=run_capture,
        apply_selected_correction=apply_selected_correction,
        load_saved_capture_rgb=load_saved_capture_rgb,
        settle_sleep=settle_sleep,
    )
    _publish_cvat_outcome(without_outcome)

    _restore_reference_pose(xarm7)
    _prompt_or_stop(
        "Set the held book in the open hand, then press Enter to grasp "
        "(q to stop): ",
        input_fn,
    )
    hand_worker.grasp()

    _print_condition_header(scene_id, end_scene, "with_HeldBook")
    with_outcome = run_recognition_condition(
        condition="with_HeldBook",
        scene_id=scene_id,
        scene_dir=_scene_dir(WITH_ROOT, scene_id),
        xarm7=xarm7,
        camera_session_factory=camera_session_factory,
        storage=storage,
        run_capture=run_capture,
        apply_selected_correction=apply_selected_correction,
        load_saved_capture_rgb=load_saved_capture_rgb,
        settle_sleep=settle_sleep,
    )

    _restore_reference_pose(xarm7)
    # Publish each completed condition immediately.  This makes a stop between
    # conditions resumable without recapturing or double-counting Without.
    _publish_cvat_outcome(with_outcome)
    _prompt_or_stop(
        "Support the held book, then press Enter to open the hand "
        "(q keeps it grasped and stops): ",
        input_fn,
    )
    hand_worker.open_until_full(asynchronous=False)
    _prompt_or_stop(
        "Remove the book and press Enter when removal is complete "
        "(q to stop): ",
        input_fn,
    )
    return without_outcome, with_outcome


def run_single_scene_condition(
    *,
    condition: str,
    scene_id: int,
    end_scene: int,
    xarm7: Any,
    hand_worker: Any,
    camera_session_factory: Callable[[], Any],
    storage: Any,
    run_capture: Callable[..., Any],
    apply_selected_correction: Callable[..., Any],
    load_saved_capture_rgb: Callable[[Path], np.ndarray],
    input_fn: Callable[[str], str] = input,
    settle_sleep: Callable[[float], None] = time.sleep,
) -> ConditionOutcome:
    """Collect one condition while keeping recognition/selection shared."""
    _restore_reference_pose(xarm7)
    _prompt_or_stop(
        "Support/remove any held book if present, then press Enter to open "
        "the hand (q to stop): ",
        input_fn,
    )
    hand_worker.open_until_full(asynchronous=False)
    if condition == "without_HeldBook":
        _prompt_or_stop(
            f"Prepare shelf arrangement for scene {scene_id}; confirm NO held "
            "book, then press Enter (q to stop): ",
            input_fn,
        )
    elif condition == "with_HeldBook":
        _prompt_or_stop(
            "Set the held book in the open hand, then press Enter to grasp "
            "(q to stop): ",
            input_fn,
        )
        hand_worker.grasp()
    else:
        raise ValueError(f"unknown condition: {condition}")

    _print_condition_header(scene_id, end_scene, condition)
    outcome = run_recognition_condition(
        condition=condition,
        scene_id=scene_id,
        scene_dir=_scene_dir(_root_for_condition(condition), scene_id),
        xarm7=xarm7,
        camera_session_factory=camera_session_factory,
        storage=storage,
        run_capture=run_capture,
        apply_selected_correction=apply_selected_correction,
        load_saved_capture_rgb=load_saved_capture_rgb,
        settle_sleep=settle_sleep,
    )
    _publish_cvat_outcome(outcome)
    if condition == "with_HeldBook":
        _restore_reference_pose(xarm7)
        _prompt_or_stop(
            "Support the held book, then press Enter to open the hand "
            "(q keeps it grasped and stops): ",
            input_fn,
        )
        hand_worker.open_until_full(asynchronous=False)
        _prompt_or_stop(
            "Remove the book and press Enter when removal is complete "
            "(q to stop): ",
            input_fn,
        )
    return outcome


def _dry_run(args: argparse.Namespace) -> int:
    source = PROJECT_ROOT / f"{CURRENT_STORAGE_MODULE}.py"
    recognition = (
        PROJECT_ROOT / "detection/pro_handbook/sam_py_demo/Storage_SAM3.py"
    )
    if not source.is_file() or not recognition.is_file():
        raise FileNotFoundError(
            f"current storage sources missing: {source}, {recognition}"
        )
    _preflight_scene_range(
        args.start_scene,
        args.end_scene,
        args.condition,
        allow_completed=True,
    )
    print("Dry run only; no hardware, camera, model, or output was initialized.")
    print(f"Scenes: {args.start_scene}..{args.end_scene}")
    print("Condition:", args.condition)
    print("Storage module:", CURRENT_STORAGE_MODULE)
    print("Without-held-book root:", WITHOUT_ROOT)
    print("With-held-book root:", WITH_ROOT)
    print("CVAT root:", CVAT_ROOT)
    print("Insertion/spacer/shelf-release motion: DISABLED BY DESIGN")
    return 0


def _run_live(args: argparse.Namespace) -> int:
    if not args.confirm_hardware:
        raise RuntimeError(
            "live acquisition requires --confirm-hardware; use --dry-run first"
        )
    requested_conditions = (
        ("without_HeldBook", "with_HeldBook")
        if args.condition == "both"
        else (args.condition,)
    )
    for scene_id in range(args.start_scene, args.end_scene + 1):
        for condition in requested_conditions:
            _reconcile_completed_condition_outputs(condition, scene_id)
    _preflight_scene_range(
        args.start_scene,
        args.end_scene,
        args.condition,
        allow_completed=True,
    )

    storage = importlib.import_module(CURRENT_STORAGE_MODULE)
    storage.validate_storage_0911_depth_constants()
    storage.validate_spacer_virtual_tcp_runtime_configuration()

    from Dynamixel_win_pro_hand_book.dynamixel_worker_client import (
        DynamixelWorkerClient,
    )
    from detection.pro_handbook.sam_py_demo import Storage_SAM3
    from detection.pro_handbook.sam_py_demo.modules.realsense_persistent_session import (
        RealSensePersistentSession,
    )
    from xarm7.control.xarm7 import XArm7
    import rclpy

    hand_worker = None
    xarm7 = None
    node = None
    try:
        def camera_session_factory() -> Any:
            return RealSensePersistentSession(width=1280, height=720, fps=6)

        hand_worker = DynamixelWorkerClient()
        rclpy.init()
        node = rclpy.create_node("storage_recognition_collection")
        xarm7 = XArm7(node=node, host=args.xarm_host)

        print("[SAFETY] Recognition collection only.")
        print(
            "[SAFETY] Book insertion, spacer motion, and shelf release are disabled."
        )
        for scene_id in range(args.start_scene, args.end_scene + 1):
            missing = [
                condition
                for condition in requested_conditions
                if not _condition_is_complete(condition, scene_id)
            ]
            if not missing:
                print(f"[RESUME] scene {scene_id:04d}: already complete; skipping")
                _print_collection_status(current_scene_id=scene_id)
                continue
            try:
                outcomes: list[ConditionOutcome] = []
                if args.condition == "both" and len(missing) == 2:
                    outcomes.extend(
                        run_scene_pair(
                            scene_id=scene_id,
                            end_scene=args.end_scene,
                            xarm7=xarm7,
                            hand_worker=hand_worker,
                            camera_session_factory=camera_session_factory,
                            storage=storage,
                            run_capture=(
                                Storage_SAM3.run_capture_and_pca_depth_space
                            ),
                            apply_selected_correction=(
                                Storage_SAM3.apply_selected_triangular_space_mask_correction
                            ),
                            load_saved_capture_rgb=(
                                Storage_SAM3.load_saved_capture_rgb
                            ),
                        )
                    )
                else:
                    for condition in missing:
                        outcomes.append(
                            run_single_scene_condition(
                                condition=condition,
                                scene_id=scene_id,
                                end_scene=args.end_scene,
                                xarm7=xarm7,
                                hand_worker=hand_worker,
                                camera_session_factory=camera_session_factory,
                                storage=storage,
                                run_capture=(
                                    Storage_SAM3.run_capture_and_pca_depth_space
                                ),
                                apply_selected_correction=(
                                    Storage_SAM3.apply_selected_triangular_space_mask_correction
                                ),
                                load_saved_capture_rgb=(
                                    Storage_SAM3.load_saved_capture_rgb
                                ),
                            )
                        )
            except UserRequestedStop:
                print(
                    "Collection stopped by user. Existing completed/partial "
                    "scene data was retained without overwrite."
                )
                _print_collection_status(current_scene_id=scene_id)
                return 0
            for outcome in outcomes:
                _print_collection_status(
                    current_scene_id=scene_id,
                    current_condition=outcome.condition,
                    selected_view=outcome.selected_view,
                    save_path=_rgb_path(outcome.condition, scene_id),
                )
            _print_scene_completed(scene_id, args.end_scene)
        return 0
    except KeyboardInterrupt:
        print("\nCollection interrupted; saved data was retained.")
        if xarm7 is not None:
            try:
                xarm7.emergency_stop()
            except Exception as exc:
                print("[WARN] xArm emergency_stop failed:", exc)
        return 130
    except Exception:
        traceback.print_exc()
        if xarm7 is not None:
            try:
                xarm7.emergency_stop()
            except Exception as exc:
                print("[WARN] xArm emergency_stop failed:", exc)
        raise
    finally:
        # The default SAM3 runtime is shared across every condition/scene and
        # is stopped only once at process-level collection cleanup.  A service
        # that was already running before this process is left running by
        # stop_if_owned().
        try:
            Storage_SAM3._close_default_runtime()
        except Exception as exc:
            print("[WARN] owned SAM3 service cleanup failed:", exc)
        if hand_worker is not None:
            try:
                hand_worker.close()
            except Exception as exc:
                print("[WARN] Dynamixel worker close failed:", exc)
        try:
            if xarm7 is not None:
                xarm7.disconnect()
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except Exception as exc:
            print("[WARN] cleanup failed:", exc)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Collect paired current storage-recognition scenes without "
            "performing insertion."
        )
    )
    parser.add_argument("--start-scene", type=int, default=DEFAULT_START_SCENE)
    parser.add_argument("--end-scene", type=int, default=DEFAULT_END_SCENE)
    parser.add_argument(
        "--condition",
        choices=("both", "without_HeldBook", "with_HeldBook"),
        default="both",
        help="collect both conditions or one condition with the shared flow",
    )
    parser.add_argument("--xarm-host", default="192.168.2.197")
    parser.add_argument(
        "--confirm-hardware",
        action="store_true",
        help="required acknowledgement for live hardware acquisition",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate paths/range only; do not initialize hardware or write files",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="read saved artifacts and print counts; initialize no hardware",
    )
    parser.add_argument(
        "--aggregate-rgb",
        action="store_true",
        help="copy selected source RGBs into condition/RGB without overwrite",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        help="optional legacy scene root for --aggregate-rgb",
    )
    return parser


def _validate_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    if not MIN_SCENE <= args.start_scene <= MAX_SCENE:
        parser.error(
            f"--start-scene must be between {MIN_SCENE} and {MAX_SCENE}"
        )
    if not MIN_SCENE <= args.end_scene <= MAX_SCENE:
        parser.error(
            f"--end-scene must be between {MIN_SCENE} and {MAX_SCENE}"
        )
    if args.start_scene > args.end_scene:
        parser.error("--start-scene must be <= --end-scene")
    offline_modes = sum(
        bool(value) for value in (args.dry_run, args.status, args.aggregate_rgb)
    )
    if offline_modes > 1:
        parser.error(
            "--dry-run, --status, and --aggregate-rgb are mutually exclusive"
        )
    if offline_modes and args.confirm_hardware:
        parser.error("offline modes and --confirm-hardware are mutually exclusive")
    if args.aggregate_rgb and args.condition == "both":
        parser.error("--aggregate-rgb requires one explicit --condition")
    if args.source_root is not None and not args.aggregate_rgb:
        parser.error("--source-root is valid only with --aggregate-rgb")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    if args.status:
        _print_collection_status()
        return 0
    if args.aggregate_rgb:
        counts = aggregate_selected_rgb(
            condition=args.condition,
            source_root=args.source_root,
        )
        print(
            "RGB aggregation complete: "
            f"saved={counts['saved']}, "
            f"already_identical={counts['already_identical']}, "
            f"skipped_incomplete={counts['skipped_incomplete']}"
        )
        _print_collection_status()
        return 0
    if args.dry_run:
        return _dry_run(args)
    return _run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
