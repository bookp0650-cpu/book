from __future__ import annotations

import inspect
import unittest

from detection.pro_handbook.thesis import roc_experiment
from storage_roc import masks


class AnnotationUiTests(unittest.TestCase):
    def test_storage_reuses_retrieval_annotation_function(self) -> None:
        self.assertIs(
            masks.roc_experiment.annotate_polygon_8,
            roc_experiment.annotate_polygon_8,
        )

    def test_required_controls_remain_in_shared_ui(self) -> None:
        source = inspect.getsource(roc_experiment.annotate_polygon_8)
        for token in (
            "button_press_event", "motion_notify_event", "button_release_event",
            "scroll_event", "backspace", "delete", "escape", "enter",
        ):
            self.assertIn(token, source)
