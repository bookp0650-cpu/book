from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
COMMON = PROJECT_ROOT / "captures/thesis/ROC/stor/scripts/common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

import storage_roc_common as common
import storage_roc_live as live
from storage.planner import (
    direct_insert_has_minimum_clearance,
    plan_storage_spacer,
)


class StorageRocBookPlanTest(unittest.TestCase):
    def test_master_order_count_and_known_widths(self) -> None:
        books = common.load_book_master()
        self.assertEqual(len(books), 20)
        self.assertEqual(books[0].book_name, "簡単実践ロボットシミュレーション")
        self.assertEqual(books[0].ISBN_number, "9784627846913")
        self.assertEqual(books[0].book_width_mm, 14.8)
        self.assertEqual(books[1].book_name, "ScanSnap")
        self.assertEqual(books[1].book_width_mm, 23.9)

    def test_fixed_trial_blocks_and_condition_assignment_match(self) -> None:
        with_rows = common.generate_plan("with_held_book", 20261105)
        without_rows = common.generate_plan("without_held_book", 20261105)
        self.assertEqual(common.book_for_trial(1).book_index, 1)
        self.assertEqual(common.book_for_trial(5).book_index, 1)
        self.assertEqual(common.book_for_trial(6).book_index, 2)
        self.assertEqual(common.book_for_trial(10).book_index, 2)
        self.assertEqual(common.book_for_trial(96).book_index, 20)
        self.assertEqual(common.book_for_trial(100).book_index, 20)
        fields = (
            "trial_id", "target_iou_bin", "error_type", "random_seed",
            "book_index", "book_name", "ISBN_number", "bookshelf_ID",
            "book_width_mm", "book_master_sha256",
        )
        self.assertEqual(
            [[row[key] for key in fields] for row in with_rows],
            [[row[key] for key in fields] for row in without_rows],
        )

    def test_full_balance_including_one_of_each_bin_per_book(self) -> None:
        rows = common.generate_plan("without_held_book", 20261105)
        result = common.validate_plan_balance(rows)
        self.assertTrue(result["valid"], result)
        self.assertEqual(set(result["by_book"].values()), {5})
        self.assertTrue(all(sorted(value) == [1, 2, 3, 4, 5]
                            for value in result["book_bins"].values()))
        self.assertEqual(set(result["by_error"].values()), {25})
        self.assertEqual(set(result["by_bin_and_error"].values()), {5})

    def test_invalid_master_inputs_fail_closed(self) -> None:
        valid = json.loads(common.BOOK_MASTER_PATH.read_text(encoding="utf-8"))
        cases = []
        cases.append(valid[:-1])
        missing = json.loads(json.dumps(valid, ensure_ascii=False))
        missing[0].pop("book_width")
        cases.append(missing)
        duplicate = json.loads(json.dumps(valid, ensure_ascii=False))
        duplicate[1]["ISBN_number"] = duplicate[0]["ISBN_number"]
        cases.append(duplicate)
        nonnumeric = json.loads(json.dumps(valid, ensure_ascii=False))
        nonnumeric[0]["book_width"] = "not-a-number"
        cases.append(nonnumeric)
        nonpositive = json.loads(json.dumps(valid, ensure_ascii=False))
        nonpositive[0]["book_width"] = "0"
        cases.append(nonpositive)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            missing_path = root / "missing.json"
            with self.assertRaises(FileNotFoundError):
                common.load_book_master(missing_path)
            malformed = root / "malformed.json"
            malformed.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                common.load_book_master(malformed)
            for index, payload in enumerate(cases):
                path = root / f"case_{index}.json"
                path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises(ValueError):
                    common.load_book_master(path)

    def test_master_hash_mismatch_is_rejected(self) -> None:
        row = common.generate_plan("without_held_book", 20261105)[0]
        row["book_master_sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "book_master_sha256"):
            common.validate_trial_book_fields(row)


class StorageRocKnownWidthTest(unittest.TestCase):
    def test_width_changes_capacity_decision(self) -> None:
        self.assertTrue(direct_insert_has_minimum_clearance(40.0, 14.8))
        self.assertFalse(direct_insert_has_minimum_clearance(40.0, 23.9))

    def test_planner_uses_explicit_width_without_clearance_double_add(self) -> None:
        narrow = plan_storage_spacer(
            classification="rectangular", book_width_mm=14.8,
            rectangular_bottleneck_mm=40.0, rectangular_valid_row_count=20,
        )
        wide = plan_storage_spacer(
            classification="rectangular", book_width_mm=23.9,
            rectangular_bottleneck_mm=40.0, rectangular_valid_row_count=20,
        )
        self.assertEqual(narrow.book_width_mm, 14.8)
        self.assertEqual(narrow.required_opening_mm, 14.8)
        self.assertTrue(narrow.feasible)
        self.assertEqual(wide.book_width_mm, 23.9)
        self.assertEqual(wide.required_opening_mm, 47.8)
        self.assertFalse(wide.feasible)
        unsupported = plan_storage_spacer(
            classification="unsupported", book_width_mm=14.8,
        )
        self.assertEqual(
            unsupported.required_opening_mm,
            unsupported.book_width_mm + unsupported.clearance_mm,
        )


class StorageRocBookUiTest(unittest.TestCase):
    def _row(self, trial: int) -> dict[str, str]:
        return common.generate_plan("without_held_book", 20261105)[trial - 1]

    def test_initial_and_mid_block_resume_show_same_book(self) -> None:
        for trial in (1, 3):
            output = io.StringIO()
            with (
                patch("builtins.input", return_value=""),
                contextlib.redirect_stdout(output),
            ):
                live._confirm_book_ready(
                    row=self._row(trial), condition="without_held_book"
                )
            text = output.getvalue()
            self.assertIn("Book      : 01 / 20", text)
            self.assertIn("Book Width: 14.8 mm", text)
            self.assertIn(f"Current   : {trial:03d} / 100", text)

    def test_book_boundary_shows_manual_change_prompt(self) -> None:
        output = io.StringIO()
        with (
            patch("builtins.input", return_value=""),
            contextlib.redirect_stdout(output),
        ):
            live._confirm_book_ready(
                row=self._row(6), condition="with_held_book"
            )
        text = output.getvalue()
        self.assertIn("BOOK CHANGE REQUIRED", text)
        self.assertIn("Completed book : 01 / 20", text)
        self.assertIn("Next book      : 02 / 20", text)
        self.assertIn("Book Name      : ScanSnap", text)
        self.assertIn("Book Width     : 23.9 mm", text)
        self.assertIn("Next trials    : 006 - 010", text)

    def test_q_during_book_confirmation_is_safe(self) -> None:
        with patch("builtins.input", return_value="q"):
            with self.assertRaises(common.QuitRequested):
                live._confirm_book_ready(
                    row=self._row(6), condition="without_held_book"
                )


if __name__ == "__main__":
    unittest.main()
