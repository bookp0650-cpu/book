#!/usr/bin/env python3
"""CLI shared by the With/Without Held Book storage ROC entry points."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from storage_roc_common import (
    QuitRequested,
    analyze,
    condition_paths,
    create_plan,
    ensure_layout,
    invalidate_trial,
    next_attempt_id,
    read_csv,
    record_attempt,
    resolve_trial,
    status_summary,
    validate_plan_balance,
)
from storage_roc_pipeline import AnnotationHeld, annotate_view, process_trial


def _json(path: Path | None) -> dict[str, Any] | None:
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))


def _print_trial(row: dict[str, Any], condition: str) -> None:
    maximum_bracket = "]" if row.get("target_iou_max_inclusive") == "true" else ")"
    print("=" * 48)
    print("Storage ROC Experiment")
    print(f"Condition : {condition}")
    print(f"Trial     : {int(row['trial_id']):03d} / 100")
    print(
        f"IoU Bin   : Bin {row['target_iou_bin']} "
        f"[{float(row['target_iou_min']):.2f}, "
        f"{float(row['target_iou_max']):.2f}{maximum_bracket}"
    )
    print(f"Error     : {row['error_type']}")
    print(f"Status    : {row.get('status', 'not_started').upper()}")
    print("=" * 48)


def build_parser(condition: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Storage artificial-mask ROC experiment ({condition})",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="create the independent 100-trial plan")
    plan.add_argument("--seed", type=int, default=20261105)
    plan.add_argument("--force", action="store_true")

    commands.add_parser("status", help="show progress and the next unfinished trial")
    commands.add_parser("validate-plan", help="verify the 5x4x5 balance")

    annotate = commands.add_parser(
        "annotate-view",
        help="create only the operator-confirmed target storage-space GT",
    )
    annotate.add_argument("--view-id", choices=("view1", "view2", "view3"), required=True)
    annotate.add_argument("--rgb", type=Path, required=True)
    annotate.add_argument("--depth", type=Path, required=True)
    annotate.add_argument("--camera-intrinsics", type=Path, required=True)
    annotate.add_argument(
        "--capture-tcp-pose", type=float, nargs=6, metavar=("X", "Y", "Z", "R", "P", "YAW"),
        required=True,
    )
    annotate.add_argument("--output-dir", type=Path, required=True)

    dry = commands.add_parser(
        "dry-run", help="saved RGB-D GT selection and artificial-mask geometry; no hardware",
    )
    selected = dry.add_mutually_exclusive_group(required=True)
    selected.add_argument("--trial-id", type=int)
    selected.add_argument("--resume", action="store_true")
    dry.add_argument(
        "--view-manifest", type=Path, action="append", required=True,
        help="repeat in view1/view2/view3 order",
    )
    dry.add_argument("--severity-config", type=Path)
    dry.add_argument("--max-attempts", type=int, default=5000)
    dry.add_argument("--output-dir", type=Path)

    record = commands.add_parser(
        "record", help="append one attempt; valid success/failure completes the plan row",
    )
    record.add_argument("--metadata", type=Path, required=True)
    record.add_argument(
        "--outcome", choices=("success", "failure", "invalid", "held", "interrupted"),
        required=True,
    )
    record.add_argument("--reason", default="")

    invalidate = commands.add_parser(
        "invalidate", help="archive a valid result and reopen its plan row",
    )
    invalidate.add_argument("--trial-id", type=int, required=True)
    invalidate.add_argument("--reason", required=True)

    commands.add_parser("analyze", help="ROC analysis using valid success/failure only")

    live = commands.add_parser(
        "live", help="explicitly gated live capture/insertion path; dry-run is the normal default",
    )
    live_selected = live.add_mutually_exclusive_group(required=True)
    live_selected.add_argument("--trial-id", type=int)
    live_selected.add_argument("--resume", action="store_true")
    live.add_argument("--severity-config", type=Path)
    live.add_argument("--max-attempts", type=int, default=5000)
    live.add_argument("--confirm-hardware", action="store_true", required=True)
    live.add_argument("--confirm-every-trial", action="store_true", required=True)
    return parser


def main_for(condition: str, argv: list[str] | None = None) -> int:
    args = build_parser(condition).parse_args(argv)
    if args.command == "plan":
        path = create_plan(condition, args.seed, force=args.force)
        balance = validate_plan_balance(read_csv(path))
        print(path)
        print(json.dumps(balance, ensure_ascii=False, indent=2))
        return 0
    if args.command == "status":
        print(json.dumps(status_summary(condition), ensure_ascii=False, indent=2))
        return 0
    if args.command == "validate-plan":
        rows = read_csv(condition_paths(condition)["plan"])
        result = validate_plan_balance(rows)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["valid"] else 2
    if args.command == "annotate-view":
        try:
            manifest = annotate_view(
                view_id=args.view_id,
                rgb_path=args.rgb,
                depth_path=args.depth,
                camera_intrinsics_path=args.camera_intrinsics,
                capture_tcp_pose=args.capture_tcp_pose,
                output_dir=args.output_dir,
            )
        except QuitRequested as exc:
            print(f"[SAFE QUIT] {exc.where}; no robot command was issued")
            return 130
        except AnnotationHeld as exc:
            print(f"[HELD] {exc}; no GT was guessed or completed")
            return 2
        print(manifest)
        return 0
    if args.command == "dry-run":
        row = resolve_trial(condition, args.trial_id, resume=args.resume)
        _print_trial(row, condition)
        paths = ensure_layout(condition)
        stamp = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y%m%d_%H%M%S_%f")
        output = args.output_dir or (
            paths["dry_runs"] / f"trial_{row['trial_id']}_{stamp}"
        )
        metadata, _candidate = process_trial(
            condition=condition,
            row=row,
            manifest_paths=args.view_manifest,
            attempt_dir=output,
            max_attempts=args.max_attempts,
            severity_config=_json(args.severity_config),
        )
        print(json.dumps(metadata, ensure_ascii=False, indent=2, default=str))
        print("[DRY RUN] robot_motion_executed=false; official plan/results unchanged")
        return 0
    if args.command == "record":
        metadata_path = args.metadata.resolve()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("condition") != condition:
            raise ValueError(
                f"metadata condition mismatch: {metadata.get('condition')} / {condition}"
            )
        trial_id = str(metadata["trial_id"])
        metadata["attempt_id"] = metadata.get("attempt_id") or next_attempt_id(
            condition, trial_id,
        )
        metadata["status"] = args.outcome
        metadata["reason"] = args.reason or metadata.get("reason", "")
        metadata["metadata_path"] = str(metadata_path)
        if args.outcome in {"success", "failure"}:
            sources = metadata.get("view_annotation_sources")
            if not isinstance(sources, dict) or not sources:
                raise ValueError("valid ROC recording requires view_annotation_sources")
            non_manual = {
                view_id: source for view_id, source in sources.items()
                if source != "manual_gt"
            }
            if non_manual:
                raise ValueError(
                    "saved predictions/fixtures cannot be recorded as ROC GT: "
                    f"{non_manual}"
                )
        if args.outcome in {"success", "failure"} and metadata.get("actual_iou") is None:
            raise ValueError("valid success/failure requires actual_iou")
        if args.outcome == "success" and not metadata.get("robot_motion_executed"):
            raise ValueError("storage success cannot be recorded without executed robot motion")
        if (
            args.outcome == "failure"
            and metadata.get("geometry_succeeded", False)
            and not metadata.get("robot_motion_executed")
        ):
            raise ValueError(
                "a geometry-valid storage failure requires executed motion; use held/invalid "
                "for an operator or hardware interruption"
            )
        record_attempt(condition, metadata)
        print(json.dumps(status_summary(condition), ensure_ascii=False, indent=2))
        return 0
    if args.command == "analyze":
        print(json.dumps(analyze(condition), ensure_ascii=False, indent=2))
        return 0
    if args.command == "invalidate":
        invalidate_trial(condition, args.trial_id, args.reason)
        print(json.dumps(status_summary(condition), ensure_ascii=False, indent=2))
        return 0
    if args.command == "live":
        if not args.confirm_hardware or not args.confirm_every_trial:
            raise RuntimeError(
                "live mode requires --confirm-hardware and --confirm-every-trial"
            )
        row = resolve_trial(condition, args.trial_id, resume=args.resume)
        _print_trial(row, condition)
        from storage_roc_live import run_live_trial

        try:
            return run_live_trial(
                condition=condition,
                row=row,
                severity_config=_json(args.severity_config),
                max_attempts=args.max_attempts,
            )
        except QuitRequested:
            # Defensive fallback: live confirmations normally consume this in
            # run_live_trial so no operator quit reaches argparse as a traceback.
            print("Storage ROC experiment interrupted by operator.")
            print(f"Trial {int(row['trial_id']):03d} remains incomplete.")
            print("You can resume with --resume.")
            return 130
    raise AssertionError(args.command)

