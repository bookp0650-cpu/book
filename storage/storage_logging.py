from __future__ import annotations

from typing import Any
import numpy as np

from storage.models import (
    StorageSpaceClassification, TriangularSpacerGeometry,
    TriangularForwardPlan, StorageSpacerPlan, StorageCaptureCandidate,
)
from storage.config import (
    ENABLE_XARM_LATERAL_CORRECTION, TEST_BOOK_WIDTH_MM,
    VERTICAL_ANGLE_TOLERANCE_DEG, SPACER_EFFECTIVE_LENGTH_MM,
)

def log_storage_space_classification(
    decision: StorageSpaceClassification,
    capture_label: str,
) -> None:
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    print("\n[STORAGE SPACE CLASSIFICATION]")
    print(f"capture = {capture_label}")
    print(f"selected space ID = {decision.selected_space_id}")
    print(
        "left boundary angle from vertical = "
        f"{fmt(decision.left_boundary_tilt_deg)} deg"
    )
    print(
        "right boundary angle from vertical = "
        f"{fmt(decision.right_boundary_tilt_deg)} deg"
    )
    print(
        "tilt difference = "
        f"{fmt(decision.tilt_difference_deg)} deg"
    )
    print(
        "vertical tolerance = "
        f"{VERTICAL_ANGLE_TOLERANCE_DEG:.2f} deg"
    )
    print(
        "difference threshold = "
        f"{decision.difference_threshold_deg:.2f} deg"
    )
    print(f"classification = {decision.classification}")
    print(f"classification source = {decision.classification_source}")
    print(f"tilted side = {decision.tilted_side}")
    print(
        "image guide angle = "
        f"{fmt(decision.image_guide_angle_deg)} deg"
    )
    print(
        "xArm roll command = "
        f"{np.degrees(decision.xarm_d_roll_rad):.2f} deg "
        "(guide angle is NOT applied; keep upright)"
    )
    print(
        "spacer command angle = "
        f"{fmt(decision.spacer_command_angle_deg)} deg"
    )
    print(
        "book-bottom-side opening width = "
        f"{fmt(decision.book_bottom_side_width_px)} px"
    )
    print(f"reasons = {list(decision.reasons)}")
    for reason in decision.reasons:
        if reason.startswith("guide_side_mismatch"):
            print(f"guide-side diagnostic mismatch = {reason}")

    if decision.classification_source == "ambiguous_physical_bottleneck_fallback":
        print("\n[STORAGE AMBIGUOUS FALLBACK]")
        print(
            "left tilt = "
            f"{fmt(decision.left_boundary_tilt_deg)} deg"
        )
        print(
            "right tilt = "
            f"{fmt(decision.right_boundary_tilt_deg)} deg"
        )
        print(
            "difference = "
            f"{fmt(decision.tilt_difference_deg)} deg"
        )
        print(
            "physical bottleneck = "
            f"{fmt(decision.ambiguous_bottleneck_opening_mm)} mm"
        )
        print(f"held book width = {TEST_BOOK_WIDTH_MM:.2f} mm")
        print("clearance used for fallback = False")
        print("direct insert condition = bottleneck > held book width")
        print(f"fallback result = {decision.classification}")
        if decision.classification == "direct_insert":
            print("target side = real-world right")
            print("spacer required = False")
        elif decision.classification.startswith("triangular_"):
            print(
                "selected by larger boundary tilt = "
                f"{decision.fallback_selected_by_larger_boundary}"
            )



def log_triangular_spacer_geometry(
    geometry: TriangularSpacerGeometry,
    *,
    selected_space_width_info: dict[str, Any] | None = None,
) -> None:
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    print("\n[STORAGE TRIANGULAR SPACER GEOMETRY]")
    print(f"classification = {geometry.classification}")
    print(f"real-world tilted side = {geometry.real_world_tilted_side}")
    print(f"book width = {geometry.book_width_mm:.2f} mm")
    print(f"storage clearance = {geometry.clearance_mm:.2f} mm")
    print(
        "base required opening = "
        f"{geometry.base_required_opening_mm:.2f} mm"
    )
    print(
        "triangular extra opening calibration = "
        f"{geometry.triangular_extra_opening_mm:.2f} mm"
    )
    print(
        "calibrated required opening = "
        f"{geometry.calibrated_required_opening_mm:.2f} mm"
    )
    print(f"book height = {geometry.book_height_mm:.2f} mm")
    print(
        "spacer contact height = "
        f"{geometry.spacer_contact_height_mm:.2f} mm"
    )
    print(
        "boundary tilt from vertical = "
        f"{geometry.boundary_tilt_deg:.2f} deg"
    )
    print(
        "spacer axis offset from held-book right edge = "
        f"{geometry.spacer_axis_right_of_held_book_right_edge_mm:.2f} mm"
    )
    print(
        "geometry offset angle = "
        f"{geometry.geometry_offset_angle_deg:.2f} deg"
    )
    print(f"contact angle = {geometry.contact_angle_deg:.2f} deg")
    displacement_label = (
        "selected-space max physical width used for angle"
        if geometry.classification == "triangular_left_tilted"
        else "selected-space max physical width used for angle"
    )
    print(f"{displacement_label} = {geometry.push_displacement_mm:.2f} mm")
    print(
        "spacer effective length = "
        f"{geometry.spacer_effective_length_mm:.2f} mm"
    )
    print(
        "maximum remaining horizontal capacity = "
        f"{geometry.maximum_remaining_horizontal_capacity_mm:.2f} mm"
    )
    print(f"asin argument = {geometry.asin_argument:.6f}")
    print(
        "command angle magnitude = "
        f"{fmt(geometry.command_angle_magnitude_deg)} deg"
    )
    signed = geometry.signed_command_angle_deg
    signed_text = "n/a" if signed is None else f"{signed:+.2f}"
    print(f"signed spacer command = {signed_text} deg")
    print(
        "xArm lateral correction enabled = "
        f"{ENABLE_XARM_LATERAL_CORRECTION}"
    )
    print(f"feasible = {geometry.feasible}")
    print(f"reason = {geometry.reason}")
    if geometry.classification == "triangular_left_tilted":
        plan = geometry.right_tilted_support_plan
        if plan is None:
            raise RuntimeError("RIGHT tilted support plan is missing")
        print("\n[RIGHT-TILTED CONTROL PLAN]")
        print("classification = triangular_left_tilted")
        print("real-world tilted side = RIGHT")
        print(f"alpha from image-left boundary = {plan.boundary_tilt_deg:.2f} deg")
        print(f"contact height h = {plan.contact_height_mm:.2f} mm")
        print(
            "arm total RIGHT movement = 210*sin(abs(alpha)) = "
            f"{plan.arm_right_total_mm:.2f} mm"
        )
        print("arm direction = real-world RIGHT / robot -Y")
        print(f"G_max = {plan.max_space_width_mm:.2f} mm")
        print(f"spacer effective length = {plan.spacer_effective_length_mm:.2f} mm")
        print("SP_ROT angle method = fixed +90 deg")
        print(f"SP_ROT angle = {plan.spacer_angle_deg:+.2f} deg")
        print("SP_ROT direction = same as LEFT tilted / positive")
        print(f"high reach offset = +{plan.high_reach_offset_mm:.2f} mm")
        print("book width used for angle = False")
        print("clearance used for angle = False")
        print("boundary tilt used for SP_ROT angle = True")
    elif geometry.classification == "triangular_right_tilted":
        if selected_space_width_info is None:
            raise RuntimeError(
                "selected-space physical row widths are required for "
                f"{geometry.classification} logging"
            )
        print("\n[STORAGE SPACER GMAX ANGLE]")
        print(f"classification = {geometry.classification}")
        print(
            "real-world tilted side = "
            f"{geometry.real_world_tilted_side}"
        )
        print(
            "selected-space valid row count = "
            f"{selected_space_width_info['valid_row_count']}"
        )
        print(
            "selected-space min width = "
            f"{selected_space_width_info['row_width_min_mm']:.2f} mm"
        )
        print(
            "selected-space median width = "
            f"{selected_space_width_info['row_width_median_mm']:.2f} mm"
        )
        print(
            "G_max = "
            f"{selected_space_width_info['row_width_max_mm']:.2f} mm"
        )
        print(
            "spacer effective length = "
            f"{geometry.spacer_effective_length_mm:.2f} mm"
        )
        print("angle method = fixed +90 deg (G_max is diagnostic)")
        print("angle model = fixed +90 deg; G_max remains diagnostic")
        print(f"raw ratio = G_max / L = {geometry.asin_argument:.6f}")
        print(
            "90-degree saturation = "
            f"{geometry.push_displacement_mm >= geometry.spacer_effective_length_mm}"
        )
        print(
            "angle magnitude = "
            f"{fmt(geometry.command_angle_magnitude_deg)} deg"
        )
        signed = geometry.signed_command_angle_deg
        signed_text = "n/a" if signed is None else f"{signed:+.2f}"
        rotation_sign = (
            "negative" if signed is not None and signed < 0.0 else "positive"
        )
        print(f"rotation sign = {rotation_sign}")
        print(f"command angle = {signed_text} deg")
        print(f"boundary tilt = {geometry.boundary_tilt_deg:.2f} deg")
        print("boundary tilt used for final angle = False")
        print("book width used for final angle = False")
        print("clearance used for final angle = False")
        print("extra opening used for final angle = False")



def log_triangular_forward_plan(plan: TriangularForwardPlan) -> None:
    print("\n[STORAGE PRE-ROTATION FORWARD]")
    print(
        "pre-rotation forward = "
        f"{plan.pre_rotation_forward_mm:.2f} mm"
    )
    print(
        "original total forward = "
        f"{plan.original_total_forward_mm:.2f} mm"
    )
    print(
        "remaining forward after spacer rotation = "
        f"{plan.remaining_forward_mm:.2f} mm"
    )
    print("robot direction = base +X")



def log_storage_spacer_plan(
    plan: StorageSpacerPlan,
    *,
    rectangular_bottleneck_info: dict[str, Any] | None = None,
    selected_space_width_info: dict[str, Any] | None = None,
    diagnostic_current_opening_mm: float | None = None,
) -> None:
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    print("\n[STORAGE SPACER PLAN]")
    print(f"test book width = {plan.book_width_mm:.2f} mm")
    print(f"clearance = {plan.clearance_mm:.2f} mm")
    print(f"required opening = {plan.required_opening_mm:.2f} mm")
    print(f"classification = {plan.classification}")
    print(f"bottleneck percentile = {fmt(plan.bottleneck_percentile)}")
    print(f"valid row count = {plan.valid_row_count}")
    print(f"bottleneck opening = {fmt(plan.bottleneck_opening_mm)} mm")
    if rectangular_bottleneck_info is not None:
        print(
            "row width stats [mm] = "
            f"min={rectangular_bottleneck_info['row_width_min_mm']:.2f}, "
            f"median={rectangular_bottleneck_info['row_width_median_mm']:.2f}, "
            f"max={rectangular_bottleneck_info['row_width_max_mm']:.2f}"
        )
    if plan.triangular_geometry is None:
        print(
            "required additional opening = "
            f"{fmt(plan.required_additional_opening_mm)} mm"
        )
    else:
        print(
            "selected-space max physical width used for angle = "
            f"{fmt(plan.required_additional_opening_mm)} mm"
        )
    print(f"spacer effective length = {SPACER_EFFECTIVE_LENGTH_MM:.2f} mm")
    print(f"angle magnitude = {fmt(plan.spacer_angle_magnitude_deg)} deg")
    print(f"signed spacer command = {fmt(plan.spacer_command_angle_deg)} deg")
    print(f"spacer required = {plan.spacer_required}")
    print(
        "diagnostic current opening at 100 mm = "
        f"{fmt(diagnostic_current_opening_mm)} mm"
    )
    print(
        "current opening used for angle calculation = "
        f"{plan.current_opening_used_for_angle_calculation}"
    )
    print(
        "xArm lateral correction enabled = "
        f"{ENABLE_XARM_LATERAL_CORRECTION}"
    )
    print(f"feasible = {plan.feasible}")
    print(f"decision = {plan.decision}")
    print(f"reason = {plan.reason}")
    if plan.triangular_geometry is not None:
        log_triangular_spacer_geometry(
            plan.triangular_geometry,
            selected_space_width_info=selected_space_width_info,
        )



def _storage_recognition_error_type(message: str | None) -> str:
    if message is None:
        return "none"
    if "geometry calculation failed" in message:
        return "geometry"
    if "収納スペース候補が見つかりませんでした" in message:
        return "no_space"
    return "recognition"



def log_storage_capture_candidate(
    candidate: StorageCaptureCandidate,
    *,
    continue_to_second_capture: bool = False,
) -> None:
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    print("\n[STORAGE TWO-VIEW CANDIDATE]")
    print(f"capture = {candidate.label}")
    print(f"shot_dir = {candidate.shot_dir or 'n/a'}")
    print(f"recognition success = {candidate.recognition_success}")
    print(
        "classification = "
        f"{candidate.decision.classification if candidate.decision else 'n/a'}"
    )
    print(f"supported = {candidate.supported}")
    print(f"plan feasible = {candidate.plan_feasible}")
    print(
        "physical bottleneck = "
        f"{fmt(candidate.physical_bottleneck_mm)} mm"
    )
    print(
        "selected-space height = "
        f"{candidate.selected_space_height_px} px"
    )
    print(
        "valid physical rows = "
        f"{candidate.valid_physical_row_count}"
    )
    if candidate.physical_vertical_width_check is not None:
        width_check = candidate.physical_vertical_width_check
        print("\n[STORAGE SPACE WIDTH CHECK]")
        print(
            "physical top width = "
            f"{float(width_check['physical_top_width_mm']):.2f} mm"
        )
        print(
            "physical bottom width = "
            f"{float(width_check['physical_bottom_width_mm']):.2f} mm"
        )
        print(
            "minimum width = "
            f"{float(width_check['minimum_space_width_mm']):.2f} mm"
        )
        print(
            "held book width = "
            f"{float(width_check['held_book_width_mm']):.2f} mm"
        )
        print(f"bottom narrowing = {width_check['bottom_narrowing']}")
        print(
            "reject = "
            f"{width_check['bottom_narrowing_width_reject']}"
        )
    if candidate.recognition_error is not None:
        print(
            "error type = "
            f"{_storage_recognition_error_type(candidate.recognition_error)}"
        )
        print(f"error = {candidate.recognition_error}")
    elif candidate.planning_error is not None:
        print("error type = classification/planning")
        print(f"error = {candidate.planning_error}")
    elif not candidate.usable:
        print(f"error = {candidate.failure_reason}")
    print(f"candidate usable = {candidate.usable}")
    if continue_to_second_capture:
        print("continue to 2nd capture = True")



def log_two_view_selection(
    candidates: list[StorageCaptureCandidate],
    selected: StorageCaptureCandidate,
    reason: str,
) -> None:
    ordered = sorted(candidates, key=lambda candidate: candidate.capture_index)
    print("\n[STORAGE TWO-VIEW SELECTION]")
    print(f"selected capture = {selected.label}")
    print(f"reason = {reason}")
    for candidate in ordered:
        bottleneck = candidate.physical_bottleneck_mm
        bottleneck_text = "n/a" if bottleneck is None else f"{bottleneck:.2f}"
        print(
            f"{candidate.label} bottleneck = {bottleneck_text} mm, "
            f"space height = {candidate.selected_space_height_px} px, "
            f"valid physical rows = {candidate.valid_physical_row_count}, "
            f"usable = {candidate.usable}"
        )



def _format_timing_seconds(value: Any, unavailable: str = "n/a") -> str:
    return unavailable if value is None else f"{float(value):.3f} s"



def _print_storage_timing_summary(
    camera_session: Any,
    view_timings: dict[int, dict[str, float]],
    storage_recognition_total_s: float,
) -> None:
    executed_timings = [
        view_timings[index]
        for index in sorted(view_timings)
        if "recognition_compute_time_s" in view_timings[index]
    ]
    recognition_compute_times = [
        timing["recognition_compute_time_s"] for timing in executed_timings
    ]
    camera_inclusive_times = [
        timing["camera_inclusive_view_time_s"] for timing in executed_timings
    ]
    print("\n" + "=" * 60)
    print("[TIMING SUMMARY]\n")
    print("RealSense session")
    print(
        "  Pipeline start              : "
        f"{_format_timing_seconds(camera_session.pipeline_start_time_s)}"
    )
    print(
        "  Initial warm-up             : "
        f"{_format_timing_seconds(camera_session.initial_warmup_time_s)}"
    )
    print(
        "  Pipeline stop               : "
        f"{_format_timing_seconds(camera_session.pipeline_stop_time_s)}"
    )
    print(
        "  Lifecycle counts            : "
        f"start={camera_session.start_count}, "
        "warm-up="
        f"{1 if camera_session.initial_warmup_time_s is not None else 0}, "
        f"stop={camera_session.stop_count}"
    )

    for view_number in range(1, 4):
        print(f"\nVIEW {view_number}")
        timing = view_timings.get(view_number)
        if timing is None or "recognition_compute_time_s" not in timing:
            print("  not executed")
            continue
        print(
            "  Capture                     : "
            f"{_format_timing_seconds(timing.get('capture_time_s'))}"
        )
        print(
            "  Recognition compute         : "
            f"{_format_timing_seconds(timing.get('recognition_compute_time_s'))}"
        )
        print(
            "  Camera-inclusive total      : "
            f"{_format_timing_seconds(timing.get('camera_inclusive_view_time_s'))}"
        )

    recognition_count = len(recognition_compute_times)
    print("\nSUMMARY")
    print(f"  Recognition count           : {recognition_count}")
    print(
        "  Average recognition compute : "
        f"{_format_timing_seconds(sum(recognition_compute_times) / recognition_count)}"
    )
    print(
        "  Average camera-inclusive    : "
        f"{_format_timing_seconds(sum(camera_inclusive_times) / recognition_count)}"
    )
    print(
        "  Total recognition compute   : "
        f"{_format_timing_seconds(sum(recognition_compute_times))}"
    )
    print(
        "  Storage recognition total  : "
        f"{_format_timing_seconds(storage_recognition_total_s)}"
    )
    print("  (RealSense session start through session stop)")
    print("=" * 60)

