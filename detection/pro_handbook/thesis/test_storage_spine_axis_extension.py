import unittest
import cv2
import numpy as np
import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import storage_spine_axis_extension as target


def polygon(points, shape=(320, 400)):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.asarray(points, np.int32)], 1)
    return mask.astype(bool)


class SpineAxisExtensionTest(unittest.TestCase):
    def test_slanted_extension_preserves_original_and_moves_in_x(self):
        mask = polygon([(100, 60), (130, 60), (180, 260), (150, 260)])
        original = mask.copy()
        output, log = target.extend_one(mask, [50, 40, 300, 281])
        self.assertEqual(log['status'], 'EXTENDED')
        self.assertTrue(np.array_equal(mask, original))
        self.assertFalse(np.any(mask & ~output))
        self.assertTrue(output[40, 100])
        self.assertLess(np.flatnonzero(output[40])[0], 100)
        self.assertGreater(np.flatnonzero(output[280])[-1], 180)
        self.assertTrue(np.array_equal(output[90:230], mask[90:230]))
        self.assertFalse(output[:40].any())
        self.assertFalse(output[281:].any())

    def test_no_gap_does_not_extend(self):
        mask = polygon([(100, 20), (130, 20), (180, 290), (150, 290)])
        output, log = target.extend_one(mask, [50, 60, 300, 250])
        self.assertTrue(np.array_equal(mask, output))
        self.assertEqual(log['status'], 'UNCHANGED')
        self.assertTrue(all(d['status'] == 'NOT_NEEDED' for d in log['directions']))

    def test_long_extension_is_rejected(self):
        mask = polygon([(100, 100), (130, 100), (150, 200), (120, 200)])
        output, log = target.extend_one(mask, [50, 0, 300, 320])
        self.assertTrue(np.array_equal(mask, output))
        self.assertIn('top_extension_too_long', log['warnings'])
        self.assertIn('bottom_extension_too_long', log['warnings'])

    def test_unstable_axis_is_logged(self):
        mask = polygon([(100, 100), (160, 100), (160, 160), (100, 160)])
        output, log = target.extend_one(mask, [50, 70, 300, 200])
        self.assertTrue(np.array_equal(mask, output))
        self.assertEqual(log['reason'], 'unstable_long_axis')

    def test_held_book_remains_byte_equal(self):
        mask = polygon([(100, 60), (130, 60), (180, 260), (150, 260)])
        masks = np.asarray([mask, mask])
        output, logs = target.extend_masks(masks, [50, 40, 300, 281], {1})
        self.assertTrue(np.array_equal(output[1], masks[1]))
        self.assertEqual(logs[1]['status'], 'HELD_BOOK_EXCLUDED')
        self.assertTrue(np.any(output[0] & ~masks[0]))

    def test_slanted_obstacle_breaks_top_bottom_wraparound(self):
        mask = polygon([(165, 60), (185, 60), (225, 260), (205, 260)])
        roi = [80, 40, 300, 281]
        before = np.zeros(mask.shape, bool)
        before[40:281, 80:300] = True
        before &= ~mask
        output, _ = target.extend_one(mask, roi)
        after = np.zeros(mask.shape, bool)
        after[40:281, 80:300] = True
        after &= ~output
        n_before, _ = cv2.connectedComponents(before.astype(np.uint8), connectivity=8)
        n_after, labels = cv2.connectedComponents(after.astype(np.uint8), connectivity=8)
        self.assertEqual(n_before - 1, 1)
        self.assertEqual(n_after - 1, 2)
        self.assertTrue(after[150, 120])
        self.assertTrue(after[150, 270])
        self.assertNotEqual(labels[150, 120], labels[150, 270])

    def test_exception_restores_both_functions(self):
        originals = recognition.residual_from_roi, recognition.build_obstacle_sequence
        with self.assertRaisesRegex(RuntimeError, 'test'):
            with target.validation_obstacle_extension():
                raise RuntimeError('test')
        self.assertIs(recognition.residual_from_roi, originals[0])
        self.assertIs(recognition.build_obstacle_sequence, originals[1])


if __name__ == '__main__':
    unittest.main()
