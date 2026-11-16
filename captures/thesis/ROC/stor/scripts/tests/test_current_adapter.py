from __future__ import annotations

from pathlib import Path
import unittest

from storage_roc.current_adapter import CurrentRecognition1011Adapter


class CurrentAdapterTests(unittest.TestCase):
    def test_without_method_e_evidence_is_kept_but_ransac_exclusion_is_cleared(self) -> None:
        original = {
            "held_book_detection": {"held_book_spine_indices": [3]},
            "held_book_application_policy": {
                "detection_executed": True,
                "ransac_point_exclusion_enabled": True,
            },
        }
        cleaned = CurrentRecognition1011Adapter._without_ransac_false_positive_policy(original)
        self.assertEqual(cleaned["held_book_detection"]["held_book_spine_indices"], [])
        self.assertEqual(
            cleaned["held_book_application_policy"]["detected_held_book_spine_indices"],
            [3],
        )
        self.assertFalse(
            cleaned["held_book_application_policy"]["ransac_point_exclusion_enabled"]
        )
        self.assertEqual(original["held_book_detection"]["held_book_spine_indices"], [3])

    def test_artificial_mask_is_wired_to_current_geometry_override(self) -> None:
        source = Path(__file__).parents[1] / "storage_roc" / "current_adapter.py"
        content = source.read_text(encoding="utf-8")
        self.assertIn("selected_space_mask_override=np.asarray(mask", content)
        self.assertIn('selected_space_mask_override_source="roc_artificial_mask"', content)
        self.assertIn("candidate_reselected_after_artificial_error\": False", content)


if __name__ == "__main__":
    unittest.main()
