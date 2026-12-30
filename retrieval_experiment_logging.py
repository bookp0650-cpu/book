"""Hardware-free logging and archival for capture-loop retrieval experiments.

The CLI is used only for fatal-exit archival and never imports robot/camera code.
"""
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import threading
import uuid


MANIP_100TEST_DIR = Path(__file__).resolve().parent / "captures" / "thesis" / "manip_100test"
CORRECTION_RESULT_FIELDS = [
    "timestamp", "book_title", "attempt", "error_px", "commanded_delta_y_mm",
    "tcp_y_before_mm", "tcp_y_after_mm", "actual_delta_y_mm",
    "abs_actual_delta_y_mm", "tracking_time_s", "correction_calculation_time_s",
    "tracking_to_correction_time_s", "correction_motion_time_s",
    "correction_status", "retrieval_status", "failure_reason", "capture_path",
]


def _write_experiment_json(path, value):
    """Best effort only: a logging error must never enter the motion/retry path."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                        allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    except Exception as exc:
        print(f"[EXPERIMENT LOG ERROR] {path}: {type(exc).__name__}: {exc}")


class _RetrievalAttemptLog:
    """One recognition/insert attempt; contains no robot motion or retry logic."""

    def __init__(self, book_title, attempt, captures_dir):
        now = datetime.now().astimezone()
        self.attempt_id = f"{now:%Y%m%d_%H%M%S_%f}_A{attempt:02d}_{uuid.uuid4().hex}"
        # Pass this path to recognition so exceptions cannot hide partial captures.
        self.shot_dir = Path(captures_dir) / f"{self.attempt_id}_live_sam3_refined_sam2_width"
        self.row = dict.fromkeys(CORRECTION_RESULT_FIELDS)
        self.row.update(timestamp=now.isoformat(timespec="microseconds"),
                        book_title=book_title, attempt=attempt,
                        correction_status="not_reached", retrieval_status="in_progress")
        self.correction = {}
        self.tracker = None
        self.finished = False
        self.motion_called = False
        self.motion_completed = False

    def fail(self, status, reason):
        if self.row["retrieval_status"] in ("in_progress", "success"):
            self.row["retrieval_status"] = status
        previous = self.row["failure_reason"]
        self.row["failure_reason"] = f"{previous}; {reason}" if previous else str(reason)

    def before_pose(self, pose):
        self.correction["pose_before_mm_rad"] = pose
        self.row["tcp_y_before_mm"] = None if pose is None else float(pose[1])

    def after_pose(self, pose):
        self.correction["pose_after_mm_rad"] = pose.tolist()
        self.row["tcp_y_after_mm"] = float(pose[1])
        before = self.row["tcp_y_before_mm"]
        if before is not None:
            actual = float(pose[1]) - before
            self.row["actual_delta_y_mm"] = actual
            self.row["abs_actual_delta_y_mm"] = abs(actual)

    def save_correction(self):
        self.correction.update({key: self.row[key] for key in (
            "error_px", "commanded_delta_y_mm", "tcp_y_before_mm", "tcp_y_after_mm",
            "actual_delta_y_mm", "abs_actual_delta_y_mm", "tracking_time_s",
            "correction_calculation_time_s", "tracking_to_correction_time_s",
            "correction_motion_time_s", "correction_status",
        )})
        # Preserve the existing JSON names as well as the CSV names.
        self.correction["status"] = self.row["correction_status"]
        self.correction["actual_delta_robot_y_mm"] = self.row["actual_delta_y_mm"]
        self.correction["abs_actual_delta_robot_y_mm"] = self.row["abs_actual_delta_y_mm"]
        _write_experiment_json(self.shot_dir / "tracking" / "reprojection_y_correction.json",
                               self.correction)

    def finish(self):
        """Called after legacy writers; never raises into the sequence."""
        if self.finished:
            return
        self.finished = True
        if self.row["retrieval_status"] == "in_progress":
            self.fail("interrupted", "Attempt ended without a retrieval result")
        if self.row["correction_status"] == "planned":
            self.row["correction_status"] = "not_executed"
        try:
            worker = getattr(self.tracker, "_thread", None)
            if worker is not None and worker.is_alive():
                # stop() has a timeout. Never copy files while its writer is alive.
                _write_experiment_json(self.shot_dir / "attempt_result.json",
                                       self._metadata("waiting_for_tracking_writer"))
                threading.Thread(target=self._finish_after_tracking, args=(worker,),
                                 name=f"Archive-{self.attempt_id}", daemon=False).start()
            else:
                self._archive()
        except Exception as exc:
            print(f"[EXPERIMENT LOG ERROR] finalization: {type(exc).__name__}: {exc}")

    def _finish_after_tracking(self, worker):
        try:
            worker.join()
            self._archive()
        except Exception as exc:
            print(f"[EXPERIMENT LOG ERROR] deferred archive: {exc}")

    def _metadata(self, archive_status, archive_error=None):
        return {**self.row, "attempt_id": self.attempt_id,
                "source_capture_path": str(self.shot_dir),
                "archive_status": archive_status, "archive_error": archive_error}

    def _archive(self):
        self.save_correction()
        root = MANIP_100TEST_DIR
        destination = root / self.attempt_id
        staging = root / f".{self.attempt_id}.partial"
        try:
            root.mkdir(parents=True, exist_ok=True)
            staging.mkdir(exist_ok=False)
            if destination.exists():
                raise FileExistsError(destination)
            self.row["capture_path"] = str(destination / "capture")
            metadata = self._metadata("complete")
            _write_experiment_json(self.shot_dir / "attempt_result.json", metadata)
            shutil.copytree(self.shot_dir, staging / "capture")
            # A complete directory appears only after all files have been copied.
            (staging / "attempt_result.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8")
            staging.rename(destination)
        except Exception as exc:
            self.row["capture_path"] = None
            message = f"{type(exc).__name__}: {exc}"
            _write_experiment_json(self.shot_dir / "attempt_result.json",
                                   self._metadata("failed", message))
            print(f"[EXPERIMENT LOG ERROR] archive {self.attempt_id}: {message}")
        # A copy failure still gets a CSV row with an empty capture_path.
        try:
            with (root / "correction_results.csv").open("a+", newline="", encoding="utf-8") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.seek(0)
                header = next(csv.reader(stream), None)
                if header is not None and header != CORRECTION_RESULT_FIELDS:
                    raise ValueError("Existing correction_results.csv header mismatch; left unchanged")
                stream.seek(0, os.SEEK_END)
                writer = csv.DictWriter(stream, fieldnames=CORRECTION_RESULT_FIELDS)
                if header is None:
                    writer.writeheader()
                writer.writerow(self.row)
                stream.flush()
                os.fsync(stream.fileno())
        except Exception as exc:
            print(f"[EXPERIMENT LOG ERROR] CSV append {self.attempt_id}: {exc}")

