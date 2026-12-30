"""Single CLI for the paired storage ROC experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .analysis import analyze
from .baseline import verify_1011_motion_contract, verify_source_contract
from .dry_run import run_all
from .live import LiveExecutionBlocked, preflight_before_hardware, run_live_trial
from .records import status_summary
from .safety import SafetyGateError
from .staged import run_capture_test, run_motion_test_stage


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Paired current-recognition / 1011-motion storage ROC "
            "(10 books, 50 pairs, 100 trials)"
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="validate immutable plan and show progress")
    dry = sub.add_parser("dry-run", help="run all 100 trials with hardware-free mocks")
    dry.add_argument("--output", type=Path)
    analysis = sub.add_parser("analyze", help="analyze append-only trial results")
    analysis.add_argument("--output", type=Path)
    sub.add_parser(
        "verify-baselines",
        help="verify current recognition and show 1011 motion evidence limits",
    )
    sub.add_parser(
        "verify-1011",
        help="compatibility alias for verify-baselines",
    )
    sub.add_parser(
        "verify-motion-1011",
        help="show the ten-step 10/11 motion comparison and callable subset",
    )
    preflight = sub.add_parser(
        "preflight", help="hardware-free plan/config/API and runtime-check diagnostics"
    )
    preflight.add_argument(
        "--readiness-file", type=Path,
        help="legacy diagnostic path only; never authorizes motion",
    )
    preflight.add_argument(
        "--sp-rot-calibration", type=Path,
        help="legacy diagnostic path only; current YAML is used at runtime",
    )
    preflight.add_argument("--require-run-ready", action="store_true")
    capture = sub.add_parser(
        "capture-test", help="move/capture views only; never writes formal results"
    )
    capture.add_argument("--include-view3", action="store_true")
    capture.add_argument("--confirm-hardware", action="store_true")
    capture.add_argument("--readiness-file", type=Path)
    capture.add_argument("--output-root", type=Path)
    motion_test = sub.add_parser(
        "motion-test", help="execute exactly one controlled operational stage"
    )
    motion_test.add_argument("--stage", type=int, required=True)
    motion_test.add_argument("--session", required=True)
    motion_test.add_argument("--context-file", type=Path, required=True)
    motion_test.add_argument("--confirm-hardware", action="store_true")
    motion_test.add_argument("--readiness-file", type=Path)
    motion_test.add_argument("--sp-rot-calibration", type=Path)
    motion_test.add_argument("--output-root", type=Path)
    live = sub.add_parser("run", help="formal live ROC; initially one trial per invocation")
    live.add_argument("--resume", action="store_true")
    live.add_argument("--trial-id")
    live.add_argument("--trial", help="numeric 1..100 or fixed Txxx ID")
    live.add_argument("--max-trials", type=int, default=1)
    live.add_argument("--confirm-hardware", action="store_true")
    live.add_argument(
        "--readiness-file", type=Path,
        help="legacy diagnostic path only; runtime safety checks remain mandatory",
    )
    live.add_argument(
        "--sp-rot-calibration", type=Path,
        help="legacy diagnostic path only; current YAML is used at runtime",
    )
    return parser


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "status":
            _print(status_summary())
            return 0
        if args.command == "dry-run":
            _print(run_all(args.output))
            return 0
        if args.command == "analyze":
            _print(analyze(args.output))
            return 0
        if args.command in {"verify-baselines", "verify-1011"}:
            _print(verify_source_contract())
            return 0
        if args.command == "verify-motion-1011":
            _print(verify_1011_motion_contract())
            return 0
        if args.command == "preflight":
            kwargs = {
                "require_live_ready": args.require_run_ready,
                "enforce_dependencies": args.require_run_ready,
            }
            if args.readiness_file is not None:
                kwargs["readiness_path"] = args.readiness_file
            if args.sp_rot_calibration is not None:
                kwargs["calibration_path"] = args.sp_rot_calibration
            _print(preflight_before_hardware(**kwargs))
            return 0
        if args.command == "capture-test":
            if not args.confirm_hardware:
                raise LiveExecutionBlocked("capture-test requires --confirm-hardware")
            kwargs = {
                "include_view3": args.include_view3,
                "hardware_confirmed": True,
            }
            if args.readiness_file is not None:
                kwargs["readiness_path"] = args.readiness_file
            if args.output_root is not None:
                kwargs["output_root"] = args.output_root
            _print(run_capture_test(**kwargs))
            return 0
        if args.command == "motion-test":
            if not args.confirm_hardware:
                raise LiveExecutionBlocked("motion-test requires --confirm-hardware")
            context = json.loads(args.context_file.read_text(encoding="utf-8"))
            release_confirmed = bool(context.get("release_confirmed", False))
            if args.stage == 10 and not release_confirmed:
                raise LiveExecutionBlocked(
                    "stage 10 requires release_confirmed=true in the current context"
                )
            kwargs = {
                "stage": args.stage,
                "session": args.session,
                "context": context,
                "hardware_confirmed": True,
                "release_confirmed": release_confirmed,
            }
            if args.readiness_file is not None:
                kwargs["readiness_path"] = args.readiness_file
            if args.sp_rot_calibration is not None:
                kwargs["calibration_path"] = args.sp_rot_calibration
            if args.output_root is not None:
                kwargs["output_root"] = args.output_root
            _print(run_motion_test_stage(**kwargs))
            return 0
        if args.command == "run":
            if not args.confirm_hardware:
                raise LiveExecutionBlocked(
                    "live run requires --confirm-hardware; plan validation still "
                    "occurs before any hardware initialization"
                )
            if args.max_trials != 1:
                raise LiveExecutionBlocked(
                    "formal live rollout is limited to --max-trials 1; invoke again "
                    "after reviewing the completed trial"
                )
            if args.trial_id and args.trial:
                raise ValueError("use either --trial-id or --trial")
            kwargs = {
                "trial_id": args.trial_id or args.trial,
                "resume": args.resume,
                "hardware_confirmed": True,
            }
            if args.readiness_file is not None:
                kwargs["readiness_path"] = args.readiness_file
            if args.sp_rot_calibration is not None:
                kwargs["calibration_path"] = args.sp_rot_calibration
            run_live_trial(**kwargs)
            return 0
    except KeyboardInterrupt as exc:
        print(f"INTERRUPTED: {exc}")
        return 130
    except (
        LiveExecutionBlocked, SafetyGateError, RuntimeError, ValueError,
        FileNotFoundError, json.JSONDecodeError,
    ) as exc:
        print(f"ERROR: {exc}")
        return 2
    raise AssertionError(f"unhandled command: {args.command}")
