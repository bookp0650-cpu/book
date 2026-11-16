#!/usr/bin/env python3
"""Safety-boundary tests for the offline policy-B artifact migration."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from detection.pro_handbook.thesis import migrate_storage_policy_b as migration


class PolicyBMigrationSafetyTest(unittest.TestCase):
    def test_managed_outputs_do_not_include_protected_saved_inputs(self) -> None:
        self.assertTrue(set(migration.MANAGED_VIEW_FILES))
        self.assertTrue(set(migration.PROTECTED_VIEW_FILES))
        self.assertFalse(
            set(migration.MANAGED_VIEW_FILES) & set(migration.PROTECTED_VIEW_FILES)
        )

    def test_target_universe_is_limited_to_scene_0001_through_0038(self) -> None:
        targets = migration._target_universe()
        relative = [str(path.relative_to(migration.PROJECT_ROOT)) for path in targets]
        self.assertTrue(relative)
        self.assertFalse(any("scene_0039" in path for path in relative))
        self.assertFalse(any("scene_0050" in path for path in relative))
        for path in relative:
            if "/scene_" not in path:
                continue
            scene_token = path.split("/scene_", 1)[1].split("/", 1)[0]
            self.assertIn(int(scene_token), range(1, 39))

    def test_target_universe_never_contains_saved_sources(self) -> None:
        targets = migration._target_universe()
        self.assertFalse(
            any(path.name in migration.PROTECTED_VIEW_FILES for path in targets)
        )

    def test_apply_flag_is_mandatory(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(Path(migration.__file__))],
            cwd=migration.PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Refusing to migrate without explicit --apply", completed.stderr)

    def test_restore_backup_recovers_old_file_and_removes_new_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            target = project / "data" / "existing.txt"
            created = project / "data" / "created.txt"
            backup = project / "backup" / "existing.txt"
            target.parent.mkdir(parents=True)
            backup.parent.mkdir(parents=True)
            target.write_text("new", encoding="utf-8")
            created.write_text("created", encoding="utf-8")
            backup.write_text("old", encoding="utf-8")
            manifest = {
                "entries": [
                    {
                        "path": "data/existing.txt",
                        "existed_before": True,
                        "backup_path": "backup/existing.txt",
                        "backup_sha256": migration._sha256(backup),
                        "sha256_before": migration._sha256(backup),
                    },
                    {
                        "path": "data/created.txt",
                        "existed_before": False,
                        "backup_path": None,
                        "backup_sha256": None,
                        "sha256_before": None,
                    },
                ]
            }
            with mock.patch.object(migration, "PROJECT_ROOT", project):
                migration.restore_backup(manifest)
            self.assertEqual(target.read_text(encoding="utf-8"), "old")
            self.assertFalse(created.exists())


if __name__ == "__main__":
    unittest.main()
