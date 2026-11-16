"""Continuous, resumable outer runner for the existing retrieval ROC trial."""
from __future__ import annotations

import json
import os
import signal
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from detection.pro_handbook.thesis import roc_experiment as roc


RUN_STATE_NAME = "run_state.json"
STOP_FILE_NAME = "STOP_AFTER_TRIAL"
ENV_KEYS = (
    "BOOK_ROC_TASK",
    "BOOK_ROC_TRIAL_ID",
    "BOOK_ROC_ACTIVE_TRIAL_DIR",
    "BOOK_ROC_MAX_ATTEMPTS",
    "BOOK_ROC_SEVERITY_CONFIG",
    "BOOK_ROC_COMPLETED",
)


class _TrialBoundaryStop(Exception):
    """Leave a blocking between-trial prompt after a graceful SIGINT."""


@dataclass
class GracefulStopController:
    stop_requested: bool = False
    trial_active: bool = False
    waiting_between_trials: bool = False
    _message_printed: bool = False

    def request_graceful_stop(self) -> None:
        self.stop_requested = True
        if not self._message_printed:
            print(
                "\n[ROC CONTINUOUS]\n"
                "Graceful stop requested.\n"
                "Current trial will finish before exit."
            )
            self._message_printed = True

    def handle_sigint(self, _signum: int, _frame: Any) -> None:
        self.request_graceful_stop()
        if self.waiting_between_trials and not self.trial_active:
            raise _TrialBoundaryStop


def _results_dir() -> Path:
    return roc.ROC_ROOT / "ret" / "results"


def _plan_path() -> Path:
    return _results_dir() / "experiment_plan.csv"


def _run_state_path() -> Path:
    return _results_dir() / RUN_STATE_NAME


def _stop_file_path() -> Path:
    return roc.ROC_ROOT / "ret" / STOP_FILE_NAME


def _is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _plan_rows() -> list[dict[str, str]]:
    rows = roc.read_csv(_plan_path())
    if not rows:
        raise FileNotFoundError(
            f"retrieval experiment plan is missing or empty: {_plan_path()}"
        )
    return rows


def _progress() -> tuple[int, int]:
    rows = _plan_rows()
    completed = sum(_is_true(row.get("completed", "")) for row in rows)
    return completed, len(rows)


def _write_run_state(
    *,
    status: str,
    controller: GracefulStopController,
    current_trial_id: str | None,
    last_completed_trial_id: str | None,
    error: str | None = None,
    exception_type: str | None = None,
    exception_message: str | None = None,
) -> None:
    completed, total = _progress()
    roc.write_json_atomic(
        _run_state_path(),
        {
            "mode": "continuous",
            "status": status,
            "current_trial_id": current_trial_id,
            "stop_requested": controller.stop_requested,
            "last_completed_trial_id": last_completed_trial_id,
            "completed_count": completed,
            "remaining_count": total - completed,
            "total_count": total,
            "error": error,
            "exception_type": exception_type,
            "exception_message": exception_message,
            "updated_at": roc.now_iso(),
            "canonical_completion_source": str(_plan_path()),
        },
    )


def _print_progress(row: dict[str, str]) -> None:
    completed, total = _progress()
    print(
        "\n========================================\n"
        "ROC RETRIEVAL CONTINUOUS\n"
        f"completed: {completed} / {total}\n"
        f"remaining: {total - completed}\n\n"
        f"next trial: {row['trial_id']}\n"
        f"book_id: {row['book_id']}\n"
        f"target_iou_bin: {row['target_iou_bin']}\n"
        f"error_type: {row['error_type']}\n"
        "========================================"
    )


def _print_stop_summary() -> None:
    completed, total = _progress()
    print(
        "\nSession stopped safely.\n"
        f"completed: {completed} / {total}\n"
        f"remaining: {total - completed}\n\n"
        "Resume with:\n"
        "cd /home/book/pro_book_SAM3/pro_book_hand_book_python\n\n"
        ".pro_hand_book_fixed/bin/python \\\n"
        "  captures/thesis/ROC/ret/scripts/roc_ret.py live \\\n"
        "  --continuous \\\n"
        "  --resume \\\n"
        "  --severity-config captures/thesis/ROC/severity_config_common.json \\\n"
        "  --confirm-hardware"
    )


def _prompt_before_trial(
    row: dict[str, str],
    controller: GracefulStopController,
    input_fn: Callable[[str], str],
) -> bool:
    prompt = (
        "\n========================================\n"
        "NEXT ROC TRIAL\n"
        f"trial_id = {row['trial_id']}\n"
        f"book_id = {row['book_id']}\n"
        f"target_iou_bin = {row['target_iou_bin']}\n"
        f"error_type = {row['error_type']}\n\n"
        "Reposition / prepare the target book.\n"
        "Press Enter to start the next trial.\n"
        "Enter q to stop safely:\n"
        "========================================\n"
    )
    while True:
        controller.waiting_between_trials = True
        try:
            answer = input_fn(prompt).strip().lower()
        except _TrialBoundaryStop:
            return False
        finally:
            controller.waiting_between_trials = False
        if controller.stop_requested or answer == "q":
            return False
        if answer == "":
            return True
        print("Press Enter to continue, or enter q to stop safely.")


def _latest_trial_metadata(row: dict[str, str]) -> tuple[Path, dict[str, Any]] | None:
    directory = roc.trial_dir(row)
    if not directory.exists():
        return None
    candidates = list(directory.rglob("trial_metadata.json"))
    if not candidates:
        return None
    path = max(candidates, key=lambda item: item.stat().st_mtime_ns)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"failed to read interrupted trial metadata: {path}") from exc
    return path, payload


def _task_result_recorded(metadata: dict[str, Any]) -> bool:
    if "task_result_recorded" in metadata:
        return _is_true(metadata["task_result_recorded"])
    if _is_true(metadata.get("completed", False)):
        return True
    return isinstance(metadata.get("success"), bool)


def _record_interrupted_result(
    row: dict[str, str],
    metadata_path: Path,
    metadata: dict[str, Any],
    *,
    success: bool,
) -> None:
    metadata.update(
        {
            "success": success,
            "task_success": success,
            "completed": True,
            "task_result_recorded": True,
            "completed_at": roc.now_iso(),
            "interrupted_trial_result_recovered": True,
        }
    )
    roc.write_json_atomic(metadata_path, metadata)
    roc.update_trial_records("retrieval", row, metadata)


def _handle_interrupted_trial(
    row: dict[str, str],
    controller: GracefulStopController,
    input_fn: Callable[[str], str],
) -> str:
    found = _latest_trial_metadata(row)
    if found is None:
        return "retry"
    metadata_path, metadata = found
    motion_executed = _is_true(metadata.get("robot_motion_executed", False))
    result_recorded = _task_result_recorded(metadata)
    if not motion_executed:
        return "retry"
    if result_recorded:
        raise RuntimeError(
            "experiment plan marks a trial incomplete although its metadata "
            f"already records a task result: trial_id={row['trial_id']}"
        )

    prompt = (
        "\nPrevious trial was interrupted after robot motion.\n"
        f"trial_id = {row['trial_id']}\n\n"
        "[r] retry trial\n"
        "[s] record success\n"
        "[f] record failure\n"
        "[q] quit\n"
    )
    while True:
        controller.waiting_between_trials = True
        try:
            answer = input_fn(prompt).strip().lower()
        except _TrialBoundaryStop:
            return "quit"
        finally:
            controller.waiting_between_trials = False
        if controller.stop_requested or answer == "q":
            return "quit"
        if answer == "r":
            return "retry"
        if answer in {"s", "f"}:
            _record_interrupted_result(
                row,
                metadata_path,
                metadata,
                success=(answer == "s"),
            )
            return "recorded"
        print("Enter r, s, f, or q.")


def _activate_trial_environment(
    row: dict[str, str],
    *,
    max_attempts: int,
    severity_config: Path | None,
) -> None:
    os.environ["BOOK_ROC_TASK"] = "retrieval"
    os.environ["BOOK_ROC_TRIAL_ID"] = str(int(row["trial_id"]))
    os.environ["BOOK_ROC_MAX_ATTEMPTS"] = str(int(max_attempts))
    os.environ.pop("BOOK_ROC_ACTIVE_TRIAL_DIR", None)
    os.environ.pop("BOOK_ROC_COMPLETED", None)
    if severity_config is None:
        os.environ.pop("BOOK_ROC_SEVERITY_CONFIG", None)
    else:
        os.environ["BOOK_ROC_SEVERITY_CONFIG"] = str(severity_config.resolve())


def _default_run_single_trial() -> int:
    from Retrieval_integration_ROC import main

    return int(main())


def run_continuous_retrieval(
    *,
    resume: bool,
    max_attempts: int,
    severity_config: Path | None,
    input_fn: Callable[[str], str] = input,
    run_single_trial: Callable[[], int] | None = None,
    controller: GracefulStopController | None = None,
    install_signal_handler: bool = True,
) -> int:
    """Repeat the unchanged one-trial main while the canonical plan has work."""
    if not resume:
        raise ValueError("--continuous requires --resume")
    runner = _default_run_single_trial if run_single_trial is None else run_single_trial
    stop = GracefulStopController() if controller is None else controller
    stop_file = _stop_file_path()
    previous_handler = None
    saved_environment = {key: os.environ.get(key) for key in ENV_KEYS}
    last_completed_trial_id: str | None = None

    if stop_file.exists():
        print("STOP_AFTER_TRIAL exists.\nRemove it before resuming.")
        _write_run_state(
            status="stopped",
            controller=stop,
            current_trial_id=None,
            last_completed_trial_id=None,
        )
        return 0

    if install_signal_handler:
        previous_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, stop.handle_sigint)

    try:
        _write_run_state(
            status="idle",
            controller=stop,
            current_trial_id=None,
            last_completed_trial_id=None,
        )
        while True:
            completed, total = _progress()
            if completed == total:
                print("All retrieval ROC trials completed.")
                _write_run_state(
                    status="completed",
                    controller=stop,
                    current_trial_id=None,
                    last_completed_trial_id=last_completed_trial_id,
                )
                return 0
            if stop.stop_requested:
                _write_run_state(
                    status="stopped",
                    controller=stop,
                    current_trial_id=None,
                    last_completed_trial_id=last_completed_trial_id,
                )
                _print_stop_summary()
                return 0
            if stop_file.exists():
                print("STOP_AFTER_TRIAL detected.\nNo new trial will be started.")
                _write_run_state(
                    status="stopped",
                    controller=stop,
                    current_trial_id=None,
                    last_completed_trial_id=last_completed_trial_id,
                )
                _print_stop_summary()
                return 0

            row = roc.resolve_trial("retrieval", None, resume=True)
            _print_progress(row)
            recovery = _handle_interrupted_trial(row, stop, input_fn)
            if recovery == "quit":
                _write_run_state(
                    status="stopped",
                    controller=stop,
                    current_trial_id=None,
                    last_completed_trial_id=last_completed_trial_id,
                )
                _print_stop_summary()
                return 0
            if recovery == "recorded":
                last_completed_trial_id = row["trial_id"]
                _write_run_state(
                    status="idle",
                    controller=stop,
                    current_trial_id=None,
                    last_completed_trial_id=last_completed_trial_id,
                )
                continue

            if not _prompt_before_trial(row, stop, input_fn):
                _write_run_state(
                    status="stopped",
                    controller=stop,
                    current_trial_id=None,
                    last_completed_trial_id=last_completed_trial_id,
                )
                _print_stop_summary()
                return 0
            if stop_file.exists():
                print("STOP_AFTER_TRIAL detected.\nNo new trial will be started.")
                _write_run_state(
                    status="stopped",
                    controller=stop,
                    current_trial_id=None,
                    last_completed_trial_id=last_completed_trial_id,
                )
                _print_stop_summary()
                return 0

            _activate_trial_environment(
                row,
                max_attempts=max_attempts,
                severity_config=severity_config,
            )
            _write_run_state(
                status="running",
                controller=stop,
                current_trial_id=row["trial_id"],
                last_completed_trial_id=last_completed_trial_id,
            )
            stop.trial_active = True
            try:
                return_code = int(runner())
            except Exception as exc:
                exception_type = type(exc).__name__
                exception_message = str(exc)
                _write_run_state(
                    status="interrupted",
                    controller=stop,
                    current_trial_id=row["trial_id"],
                    last_completed_trial_id=last_completed_trial_id,
                    error=f"{exception_type}: {exception_message}",
                    exception_type=exception_type,
                    exception_message=exception_message,
                )
                traceback.print_exc()
                print(
                    "[ROC CONTINUOUS] trial ended with an exception; "
                    "it remains incomplete in experiment_plan.csv."
                )
                return 1
            finally:
                stop.trial_active = False

            refreshed = _plan_rows()
            refreshed_row = next(
                item for item in refreshed if item["trial_id"] == row["trial_id"]
            )
            if return_code != 0 or not _is_true(refreshed_row.get("completed", "")):
                reason = (
                    f"one-trial return code {return_code}"
                    if return_code != 0
                    else "one-trial process returned without a recorded task result"
                )
                _write_run_state(
                    status="interrupted",
                    controller=stop,
                    current_trial_id=row["trial_id"],
                    last_completed_trial_id=last_completed_trial_id,
                    error=reason,
                )
                print(f"[ROC CONTINUOUS] {reason}; no new trial will be started.")
                _print_stop_summary()
                return 1

            last_completed_trial_id = row["trial_id"]
            _write_run_state(
                status="idle",
                controller=stop,
                current_trial_id=None,
                last_completed_trial_id=last_completed_trial_id,
            )
            if stop.stop_requested:
                _write_run_state(
                    status="stopped",
                    controller=stop,
                    current_trial_id=None,
                    last_completed_trial_id=last_completed_trial_id,
                )
                _print_stop_summary()
                return 0
            if stop_file.exists():
                print("STOP_AFTER_TRIAL detected.\nNo new trial will be started.")
                _write_run_state(
                    status="stopped",
                    controller=stop,
                    current_trial_id=None,
                    last_completed_trial_id=last_completed_trial_id,
                )
                _print_stop_summary()
                return 0
    finally:
        if install_signal_handler and previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
        for key, value in saved_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
