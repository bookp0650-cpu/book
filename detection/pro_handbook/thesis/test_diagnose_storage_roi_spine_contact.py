from __future__ import annotations

import unittest
from types import SimpleNamespace

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import diagnose_storage_roi_spine_contact as target


class SpineContactDiagnosticsTest(unittest.TestCase):
    def test_contact_distance_is_first_stage_three_failure(self) -> None:
        result = SimpleNamespace(
            roi_error="left_contact:adjacent_spine_not_in_contact_or_near"
        )
        stage, code, detail = target._reason_code(result, {}, {})
        self.assertEqual(stage, 3)
        self.assertEqual(code, "CONTACT_DISTANCE_TOO_LARGE")
        self.assertIn("left_contact", detail)

    def test_no_raw_components_is_stage_five_failure(self) -> None:
        result = SimpleNamespace(
            roi_error=None,
            spaces=[],
            selected_space_id=None,
            final_space_selection={"status": "no_candidates"},
        )
        stage, code, _ = target._reason_code(
            result, {}, {"raw_component_count": 0}
        )
        self.assertEqual(stage, 5)
        self.assertEqual(code, "NO_SPACE_CANDIDATES")

    def test_retained_but_no_final_is_stage_six_failure(self) -> None:
        result = SimpleNamespace(
            roi_error=None,
            spaces=[{"space_id": 1}],
            selected_space_id=None,
            final_space_selection={"status": "no_eligible_candidates"},
        )
        stage, code, _ = target._reason_code(
            result, {}, {"raw_component_count": 1}
        )
        self.assertEqual(stage, 6)
        self.assertEqual(code, "ALL_CANDIDATES_REJECTED")

    def test_capture_context_restores_recognition_function(self) -> None:
        original = recognition.recognize_storage_space

        def fake(*args, **kwargs):
            return "captured-result"

        recognition.recognize_storage_space = fake
        installed = recognition.recognize_storage_space
        try:
            with target._capture_recognition_result() as captured:
                self.assertEqual(recognition.recognize_storage_space(), "captured-result")
            self.assertIs(recognition.recognize_storage_space, installed)
            self.assertEqual(captured, ["captured-result"])
        finally:
            recognition.recognize_storage_space = original


if __name__ == "__main__":
    unittest.main()
