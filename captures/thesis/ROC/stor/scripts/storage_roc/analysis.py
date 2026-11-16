"""ROC and paired analysis over append-only valid trial outcomes."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .plan import RESULTS_ROOT, read_plan, validate_plan
from .records import latest_results


CONDITIONS = ("without_held_book", "with_held_book")


def _bool(value: Any) -> bool | None:
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _valid_rows(results_path: Path) -> dict[str, dict[str, str]]:
    rows = latest_results(results_path)
    valid: dict[str, dict[str, str]] = {}
    for trial_id, row in rows.items():
        status = row.get("status", "")
        result_status = row.get(
            "result_status", "valid" if status in {"success", "failure"} else ""
        )
        success = _bool(row.get("success", row.get("storage_success", "")))
        if (
            status in {"success", "failure"}
            and result_status == "valid"
            and success is not None
        ):
            valid[trial_id] = row
    return valid


def calculate_roc(scores: list[float], labels: list[bool]) -> dict[str, Any]:
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    if not scores:
        return {"computable": False, "reason": "no valid trial results"}
    values = np.asarray(scores, dtype=float)
    truth = np.asarray(labels, dtype=bool)
    if not np.all(np.isfinite(values)):
        raise ValueError("ROC scores must be finite")
    positives = int(truth.sum())
    negatives = int((~truth).sum())
    if positives == 0 or negatives == 0:
        return {
            "computable": False,
            "reason": "both successful and failed valid trials are required",
            "valid_count": len(scores),
            "success_count": positives,
            "failure_count": negatives,
        }
    thresholds = [float("inf")] + sorted(set(values.tolist()), reverse=True)
    fpr: list[float] = []
    tpr: list[float] = []
    for threshold in thresholds:
        predicted = values >= threshold
        tpr.append(float(np.logical_and(predicted, truth).sum() / positives))
        fpr.append(float(np.logical_and(predicted, ~truth).sum() / negatives))
    auc = float(np.trapezoid(np.asarray(tpr), np.asarray(fpr)))
    best_index = max(
        range(1, len(thresholds)),
        key=lambda index: (tpr[index] - fpr[index], thresholds[index]),
    )
    return {
        "computable": True,
        "valid_count": len(scores),
        "success_count": positives,
        "failure_count": negatives,
        "thresholds": [None if np.isinf(value) else value for value in thresholds],
        "tpr": tpr,
        "fpr": fpr,
        "auc": auc,
        "youden": {
            "threshold": thresholds[best_index],
            "j": tpr[best_index] - fpr[best_index],
            "tpr": tpr[best_index],
            "fpr": fpr[best_index],
        },
    }


def _plot_curve(
    path: Path,
    curves: list[tuple[str, dict[str, Any]]],
    title: str,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    usable = [
        (label, curve) for label, curve in curves if curve.get("computable")
    ]
    if not usable:
        return []
    figure, axis = plt.subplots(figsize=(6.2, 5.2))
    for label, curve in usable:
        axis.plot(
            curve["fpr"],
            curve["tpr"],
            marker="o",
            label=f"{label} (AUC={curve['auc']:.3f})",
        )
    axis.plot([0, 1], [0, 1], "--", color="0.6", label="chance")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=title,
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
    )
    axis.grid(True, alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    pdf = path.with_suffix(".pdf")
    figure.savefig(pdf)
    plt.close(figure)
    return [str(path), str(pdf)]


def analyze(
    output_path: Path | None = None,
    *,
    results_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    plan_report = validate_plan()
    source = results_path or RESULTS_ROOT / "trials.csv"
    destination = output_dir or RESULTS_ROOT
    valid = _valid_rows(source)
    by_condition: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in valid.values():
        by_condition[row["condition"]].append(row)

    roc: dict[str, dict[str, Any]] = {}
    bin_summary: dict[str, Any] = {}
    for condition in CONDITIONS:
        rows = by_condition[condition]
        roc[condition] = calculate_roc(
            [
                float(row.get("iou_actual", row.get("actual_iou", "nan")))
                for row in rows
            ],
            [
                bool(_bool(row.get("success", row.get("storage_success", ""))))
                for row in rows
            ],
        )
        for bin_id in range(1, 6):
            selected = [
                row
                for row in rows
                if int(row.get("iou_bin", row.get("target_iou_bin", 0))) == bin_id
            ]
            successes = sum(
                _bool(row.get("success", row.get("storage_success", ""))) is True
                for row in selected
            )
            bin_summary[f"{condition}:bin{bin_id}"] = {
                "valid": len(selected),
                "successes": successes,
                "failures": len(selected) - successes,
                "success_rate": successes / len(selected) if selected else None,
            }

    by_pair: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in valid.values():
        by_pair[row["pair_id"]][row["condition"]] = row
    pair_rows = []
    for pair_id in sorted(by_pair):
        conditions = by_pair[pair_id]
        if set(conditions) != set(CONDITIONS):
            continue
        without = conditions["without_held_book"]
        with_book = conditions["with_held_book"]
        without_iou = float(
            without.get("iou_actual", without.get("actual_iou", "nan"))
        )
        with_iou = float(
            with_book.get("iou_actual", with_book.get("actual_iou", "nan"))
        )
        pair_rows.append(
            {
                "pair_id": pair_id,
                "iou_without": without_iou,
                "iou_with": with_iou,
                "iou_with_minus_without": with_iou - without_iou,
                "success_without": _bool(
                    without.get("success", without.get("storage_success", ""))
                ),
                "success_with": _bool(
                    with_book.get("success", with_book.get("storage_success", ""))
                ),
            }
        )

    plots: list[str] = []
    plots += _plot_curve(
        destination / "roc_with.png",
        [("With", roc["with_held_book"])],
        "Storage ROC: With held book",
    )
    plots += _plot_curve(
        destination / "roc_without.png",
        [("Without", roc["without_held_book"])],
        "Storage ROC: Without held book",
    )
    plots += _plot_curve(
        destination / "roc_comparison.png",
        [
            ("With", roc["with_held_book"]),
            ("Without", roc["without_held_book"]),
        ],
        "Storage ROC comparison",
    )
    attempts = latest_results(source)
    excluded = Counter(
        row.get("result_status", row.get("status", "unknown"))
        for row in attempts.values()
        if row["trial_id"] not in valid
    )
    summary = {
        "plan": plan_report.as_dict(),
        "formal_results_path": str(source),
        "valid_trial_count": len(valid),
        "valid_results_complete": len(valid) == 100,
        "condition_valid_counts": {
            condition: len(by_condition[condition]) for condition in CONDITIONS
        },
        "roc": roc,
        "condition_bin_results": bin_summary,
        "complete_pair_count": len(pair_rows),
        "incomplete_pair_count": 50 - len(pair_rows),
        "pair_comparisons": pair_rows,
        "excluded_latest_attempts": dict(excluded),
        "plots_created": plots,
        "analysis_status": (
            "no_valid_results"
            if not valid
            else "partial" if len(valid) < 100 else "complete"
        ),
        "selection_bias_control": (
            "view and normal candidate are fixed before GT/artificial error; "
            "no artificial-error rescue selection"
        ),
    }
    target = output_path or destination / "analysis_summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return summary
