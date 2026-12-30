from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import KeyEvent, MouseButton, MouseEvent

from detection.pro_handbook.thesis.roc_experiment import annotate_polygon_8


class RocAnnotationUiTest(unittest.TestCase):
    def test_zoom_pan_move_undo_and_source_pixel_coordinates(self):
        image = np.zeros((160, 200, 3), dtype=np.uint8)
        expected_tail = [
            [105, 45],
            [140, 55],
            [150, 85],
            [135, 115],
            [95, 125],
            [55, 115],
            [45, 80],
        ]

        def mouse(canvas, name, display_xy, *, button, step=0):
            event = MouseEvent(
                name,
                canvas,
                float(display_xy[0]),
                float(display_xy[1]),
                button=button,
                step=step,
            )
            canvas.callbacks.process(name, event)

        def click_source(canvas, ax, source_xy, *, button=MouseButton.LEFT):
            canvas.draw()
            display_xy = ax.transData.transform(source_xy)
            mouse(canvas, "button_press_event", display_xy, button=button)
            mouse(canvas, "button_release_event", display_xy, button=button)

        def drag_source(canvas, ax, start_xy, end_xy):
            canvas.draw()
            start_display = ax.transData.transform(start_xy)
            end_display = ax.transData.transform(end_xy)
            mouse(
                canvas,
                "button_press_event",
                start_display,
                button=MouseButton.LEFT,
            )
            mouse(
                canvas,
                "motion_notify_event",
                end_display,
                button=MouseButton.LEFT,
            )
            mouse(
                canvas,
                "button_release_event",
                end_display,
                button=MouseButton.LEFT,
            )

        def exercise_ui(*, block):
            fig = plt.gcf()
            ax = fig.axes[0]
            canvas = fig.canvas
            canvas.draw()

            click_source(canvas, ax, (60, 50))
            click_source(canvas, ax, (72, 50))
            canvas.callbacks.process(
                "key_press_event",
                KeyEvent("key_press_event", canvas, key="z"),
            )

            zoom_center = ax.transData.transform((100, 80))
            mouse(
                canvas,
                "scroll_event",
                zoom_center,
                button="up",
                step=1,
            )

            canvas.draw()
            pan_start = ax.transData.transform((145, 110))
            pan_end = pan_start + np.asarray([18.0, 12.0])
            mouse(
                canvas,
                "button_press_event",
                pan_start,
                button=MouseButton.LEFT,
            )
            mouse(
                canvas,
                "motion_notify_event",
                pan_end,
                button=MouseButton.LEFT,
            )
            mouse(
                canvas,
                "button_release_event",
                pan_end,
                button=MouseButton.LEFT,
            )

            drag_source(canvas, ax, (60, 50), (65, 55))
            for point in expected_tail:
                click_source(canvas, ax, point)

            canvas.callbacks.process(
                "key_press_event",
                KeyEvent("key_press_event", canvas, key="enter"),
            )

        with patch("matplotlib.pyplot.show", side_effect=exercise_ui):
            points = annotate_polygon_8(image, title="mock ROC GT annotation")

        self.assertEqual(points, [[65, 55], *expected_tail])
        self.assertNotIn([72, 50], points)
        self.assertTrue(
            all(0 <= x < image.shape[1] and 0 <= y < image.shape[0] for x, y in points)
        )

    def test_dragged_point_is_clamped_to_source_image(self):
        image = np.zeros((40, 60, 3), dtype=np.uint8)

        def exercise_ui(*, block):
            fig = plt.gcf()
            ax = fig.axes[0]
            canvas = fig.canvas
            canvas.draw()

            source_points = [
                (10, 10), (30, 5), (50, 10), (55, 20),
                (50, 30), (30, 35), (10, 30), (5, 20),
            ]
            for point in source_points:
                display = ax.transData.transform(point)
                for name in ("button_press_event", "button_release_event"):
                    canvas.callbacks.process(
                        name,
                        MouseEvent(
                            name,
                            canvas,
                            *display,
                            button=MouseButton.LEFT,
                        ),
                    )

            start = ax.transData.transform(source_points[0])
            outside = ax.transData.transform((-100, -100))
            for name, display in (
                ("button_press_event", start),
                ("motion_notify_event", outside),
                ("button_release_event", outside),
            ):
                canvas.callbacks.process(
                    name,
                    MouseEvent(
                        name,
                        canvas,
                        *display,
                        button=MouseButton.LEFT,
                    ),
                )
            canvas.callbacks.process(
                "key_press_event",
                KeyEvent("key_press_event", canvas, key="enter"),
            )

        with patch("matplotlib.pyplot.show", side_effect=exercise_ui):
            points = annotate_polygon_8(image, title="mock ROC GT bounds")

        self.assertEqual(points[0], [0, 0])

    def test_self_intersection_cannot_be_confirmed(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        invalid = [
            (10, 10), (90, 90), (90, 10), (10, 90),
            (20, 80), (80, 20), (80, 80), (20, 20),
        ]

        def exercise_ui(*, block):
            fig = plt.gcf()
            ax = fig.axes[0]
            canvas = fig.canvas
            canvas.draw()
            for point in invalid:
                display = ax.transData.transform(point)
                for name in ("button_press_event", "button_release_event"):
                    canvas.callbacks.process(
                        name,
                        MouseEvent(name, canvas, *display, button=MouseButton.LEFT),
                    )
            canvas.callbacks.process(
                "key_press_event",
                KeyEvent("key_press_event", canvas, key="enter"),
            )
            self.assertTrue(plt.fignum_exists(fig.number))
            self.assertIn("Invalid polygon", ax.get_title())
            canvas.callbacks.process(
                "key_press_event",
                KeyEvent("key_press_event", canvas, key="escape"),
            )

        with patch("matplotlib.pyplot.show", side_effect=exercise_ui):
            with self.assertRaises(KeyboardInterrupt):
                annotate_polygon_8(image, title="invalid polygon")


if __name__ == "__main__":
    unittest.main()
