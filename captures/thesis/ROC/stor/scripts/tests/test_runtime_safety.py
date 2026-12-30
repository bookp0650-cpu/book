from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from storage_roc.safety import (
    SafetyGateError,
    assert_sp_rot_config_unchanged,
    confirm_runtime_safety,
    confirm_sp_rot_command_range,
    current_sp_rot_config,
)


class RuntimeSafetyTests(unittest.TestCase):
    def test_current_yaml_408_50_is_loaded_and_confirmed_without_json(self) -> None:
        current = current_sp_rot_config()
        self.assertEqual(current["zero"], 408)
        self.assertEqual(current["threshold"], 50)
        with patch("builtins.input") as mocked_input:
            result = confirm_runtime_safety(
                mode="run", hardware_confirmed=True, sp_rot_config=current,
            )
        mocked_input.assert_not_called()
        self.assertFalse(result["json_authorization_used"])
        self.assertFalse(result["interactive_input_used"])
        self.assertTrue(result["device_checks_still_required"])
        self.assertEqual(result["sp_rot_config"]["zero"], 408)
        self.assertTrue(
            result["confirmations"]["sp_rot_safe_range_verified"]["confirmed"]
        )

    def test_unconfirmed_runtime_item_blocks_motion(self) -> None:
        with self.assertRaisesRegex(SafetyGateError, "--confirm-hardware"):
            confirm_runtime_safety(mode="run", hardware_confirmed=False)

    def test_recognition_derived_sp_rot_angle_requires_confirmation(self) -> None:
        current = current_sp_rot_config()
        accepted = confirm_sp_rot_command_range(
            angle_deg=87.5, hardware_confirmed=True, sp_rot_config=current,
        )
        self.assertEqual(accepted["angle_deg"], 87.5)
        self.assertFalse(accepted["interactive_input_used"])
        with self.assertRaisesRegex(SafetyGateError, "--confirm-hardware"):
            confirm_sp_rot_command_range(
                angle_deg=87.5, hardware_confirmed=False,
                sp_rot_config=current,
            )

    def test_sp_rot_config_change_after_confirmation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Dynamixel_config.yaml"
            path.write_text(
                "pos:\n  spacer_rot:\n    zero: 408\n"
                "thresh:\n  spacer_rot_pos: 50\n",
                encoding="utf-8",
            )
            expected = current_sp_rot_config(path)
            path.write_text(
                "pos:\n  spacer_rot:\n    zero: 409\n"
                "thresh:\n  spacer_rot_pos: 50\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(SafetyGateError, "changed"):
                assert_sp_rot_config_unchanged(expected, path=path)


if __name__ == "__main__":
    unittest.main()
