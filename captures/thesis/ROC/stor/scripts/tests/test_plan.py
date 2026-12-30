from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from storage_roc.plan import (
    MANIFEST_PATH,
    PLAN_PATH,
    PlanValidationError,
    generate_plan,
    sha256_file,
    validate_plan,
)


class PlanTests(unittest.TestCase):
    def test_fixed_plan_balance_and_master_fields(self) -> None:
        report = validate_plan()
        self.assertEqual(report.trial_count, 100)
        self.assertEqual(report.pair_count, 50)
        self.assertEqual(report.condition_counts, {
            "with_held_book": 50, "without_held_book": 50,
        })
        self.assertEqual(report.bin_trial_counts, {1: 20, 2: 20, 3: 20, 4: 20, 5: 20})
        self.assertEqual(report.error_pair_counts, {
            "expansion": 13, "shrink": 13,
            "partial_holes": 12, "local_region_addition": 12,
        })
        self.assertEqual(report.first_condition_counts, {
            "with_held_book": 25, "without_held_book": 25,
        })
        self.assertEqual(set(report.book_pair_counts.values()), {5})

    def test_generation_is_deterministic_and_paired(self) -> None:
        first, second = generate_plan(), generate_plan()
        self.assertEqual(first, second)
        for index in range(0, 100, 2):
            left, right = first[index:index + 2]
            self.assertEqual(left["pair_id"], right["pair_id"])
            self.assertNotEqual(left["condition"], right["condition"])
            for key in (
                "book_id", "shelf_layout_id", "target_iou_bin", "error_type",
                "random_seed", "capture_view_policy", "view3_rule",
            ):
                self.assertEqual(left[key], right[key])

    def test_hash_mismatch_stops_before_execution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, manifest = root / "experiment_plan.csv", root / "manifest.json"
            plan.write_bytes(PLAN_PATH.read_bytes() + b"tamper\n")
            data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            manifest.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(PlanValidationError, "SHA-256 mismatch"):
                validate_plan(plan, manifest)

    def test_manifest_hash_matches_plan_bytes(self) -> None:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(sha256_file(PLAN_PATH), data["experiment_plan_sha256"])
        self.assertIs(data["plan_locked"], True)
