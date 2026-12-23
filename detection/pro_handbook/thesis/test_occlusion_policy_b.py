from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import evaluate_occlusion_policy_b as evaluator


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _obstacle(x: int, index: int, obstacle_id: int, *, held: bool = False):
    mask = np.zeros((40, 64), dtype=bool)
    mask[:, x] = True
    return {
        "mask": mask,
        "type": "book_spine",
        "instance_index": index,
        "obstacle_id": obstacle_id,
        "x_left": x,
        "x_right": x + 1,
        "center_x": float(x),
        "held": held,
    }


class OcclusionPolicyBTests(unittest.TestCase):
    def setUp(self):
        self.roi = [0, 0, 64, 40]
        self.obstacles = [
            _obstacle(2, 0, 1),
            _obstacle(20, 1, 2),
            _obstacle(50, 2, 3, held=True),
            _obstacle(62, 3, 4),
        ]
        occupied = np.zeros((40, 64), dtype=bool)
        for item in self.obstacles:
            occupied |= item["mask"]
        self.residual = ~occupied
        self.occlusion = np.zeros((40, 64), dtype=bool)
        self.occlusion[:, 5:50] = True

    def _run(self, policy: str, blocked: set[int]):
        return recognition.extract_space_candidates_by_obstacle_pairs(
            self.residual,
            self.roi,
            self.obstacles,
            blocked_book_spine_indices=blocked,
            held_book_occlusion_mask=self.occlusion if blocked else None,
            held_book_occlusion_policy=policy,
        )

    def test_policy_b_skips_nonadjacent_pair_and_applies_adjacent_pair(self):
        _, _, _, pairs, _ = self._run(
            recognition.HELD_BOOK_OCCLUSION_POLICY_ADJACENT_PAIRS,
            {2},
        )
        nonadjacent = next(item for item in pairs if item["pair_id"] == 1)
        adjacent = next(item for item in pairs if item["pair_id"] == 2)
        self.assertFalse(nonadjacent["blocked_by_held_book_spine"])
        self.assertFalse(nonadjacent["held_book_occlusion_applied"])
        self.assertEqual(
            nonadjacent["pair_space_before_occlusion_area_px"],
            nonadjacent["pair_space_after_occlusion_area_px"],
        )
        self.assertTrue(adjacent["blocked_by_held_book_spine"])
        self.assertTrue(adjacent["held_book_occlusion_applied"])
        self.assertGreater(adjacent["held_book_occlusion_removed_area_px"], 0)

    def test_policy_a_reproduces_global_application(self):
        _, _, _, pairs, _ = self._run(
            recognition.HELD_BOOK_OCCLUSION_POLICY_ALL_PAIRS,
            {2},
        )
        nonadjacent = next(item for item in pairs if item["pair_id"] == 1)
        self.assertFalse(nonadjacent["blocked_by_held_book_spine"])
        self.assertTrue(nonadjacent["held_book_occlusion_applied"])
        self.assertGreater(nonadjacent["held_book_occlusion_removed_area_px"], 0)

    def test_without_held_book_is_identical_under_a_and_b(self):
        a = self._run(recognition.HELD_BOOK_OCCLUSION_POLICY_ALL_PAIRS, set())
        b = self._run(
            recognition.HELD_BOOK_OCCLUSION_POLICY_ADJACENT_PAIRS,
            set(),
        )
        self.assertTrue(np.array_equal(a[2], b[2]))
        self.assertEqual(a[0], b[0])

    def test_thresholds_are_unchanged(self):
        self.assertEqual(recognition.HELD_BOOK_LEFT_OCCLUSION_WIDTH_PX, 45)
        self.assertEqual(recognition.FINAL_SELECTION_MIN_HEIGHT_PX, 241)
        self.assertEqual(recognition.MIN_STORAGE_SPACE_WIDTH_PX, 30)
        self.assertEqual(
            recognition.DEFAULT_HELD_BOOK_OCCLUSION_POLICY,
            recognition.HELD_BOOK_OCCLUSION_POLICY_ADJACENT_PAIRS,
        )

    def test_scene0038_fixed_masks_restore_nonadjacent_candidate(self):
        shot = (
            PROJECT_ROOT
            / "captures/thesis/stor/with_HeldBook/scene_0038/view1/20261112_010949"
        )
        rgb = np.load(shot / "input_rgb.npy", allow_pickle=False)
        spine = recognition.load_npz(shot / "book_spine_masks.npz")
        ends = recognition.load_npz(shot / "book_end_masks.npz")
        metadata = json.loads(
            (shot / "storage_recognition_metadata.json").read_text(encoding="utf-8")
        )
        held = set(metadata["held_book_spine_indices"])
        old = recognition.recognize_storage_space(
            rgb,
            spine,
            ends,
            blocked_book_spine_indices=held,
            held_book_occlusion_policy=recognition.HELD_BOOK_OCCLUSION_POLICY_ALL_PAIRS,
        )
        new = recognition.recognize_storage_space(
            rgb,
            spine,
            ends,
            blocked_book_spine_indices=held,
            held_book_occlusion_policy=recognition.HELD_BOOK_OCCLUSION_POLICY_ADJACENT_PAIRS,
        )
        self.assertEqual(old.selected_space["area_px"], 24164)
        self.assertEqual(old.selected_space["candidate_y_max"], 423)
        self.assertEqual(new.selected_space["area_px"], 27874)
        self.assertEqual(new.selected_space["candidate_y_max"], 484)
        pair = next(item for item in new.obstacle_pairs if item["pair_id"] == 8)
        self.assertFalse(pair["blocked_by_held_book_spine"])
        self.assertFalse(pair["held_book_occlusion_applied"])


class PublicationSafetyTests(unittest.TestCase):
    def test_atomic_rgb_is_pixel_exact(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rgb.png"
            rgb = np.arange(8 * 9 * 3, dtype=np.uint8).reshape(8, 9, 3)
            evaluator._atomic_rgb(path, rgb)
            with Image.open(path) as opened:
                actual = np.asarray(opened.convert("RGB"), dtype=np.uint8)
            self.assertTrue(np.array_equal(actual, rgb))

    def test_verified_rollback_restores_old_and_removes_new_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / "data/old.txt"
            new = root / "data/new.txt"
            backup = root / "backup/old.txt"
            old.parent.mkdir(parents=True)
            backup.parent.mkdir(parents=True)
            old.write_bytes(b"original")
            backup.write_bytes(b"original")
            before = evaluator._sha256(old)
            old.write_bytes(b"changed")
            new.write_bytes(b"created")
            evaluator._restore_manifest_entries(
                [
                    {
                        "path": "data/old.txt",
                        "existed_before": True,
                        "sha256_before": before,
                        "backup_path": "backup/old.txt",
                        "backup_sha256": before,
                    },
                    {
                        "path": "data/new.txt",
                        "existed_before": False,
                        "backup_path": None,
                    },
                ],
                project_root=root,
            )
            self.assertEqual(old.read_bytes(), b"original")
            self.assertFalse(new.exists())

    def test_apply_requires_completed_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileNotFoundError):
                evaluator.apply_updates(Path(temporary))


if __name__ == "__main__":
    unittest.main()
