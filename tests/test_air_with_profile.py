from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

from scripts import air_with_profile


ROOT = pathlib.Path(__file__).resolve().parent.parent


class AirWithProfileTests(unittest.TestCase):
    def test_stable_version_is_fail_closed(self) -> None:
        self.assertEqual(air_with_profile.SUPPORTED_AIR_VERSION, "0.1.0")

    def test_sdk_authentication_header_is_returned_without_token_copying(self) -> None:
        workspace = mock.Mock()
        workspace.config.authenticate.return_value = {
            "Authorization": "Bearer short-lived-token"
        }

        headers = air_with_profile._sdk_auth_headers(workspace)

        self.assertEqual(headers, {"Authorization": "Bearer short-lived-token"})
        workspace.config.authenticate.assert_called_once_with()

    def test_missing_authorization_header_fails(self) -> None:
        workspace = mock.Mock()
        workspace.config.authenticate.return_value = {"X-Test": "value"}

        with self.assertRaisesRegex(RuntimeError, "no Authorization header"):
            air_with_profile._sdk_auth_headers(workspace)

    def test_reexec_stops_when_interpreter_paths_are_symlink_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            real_bin = root / "real" / "bin"
            real_bin.mkdir(parents=True)
            real_interpreter = real_bin / "python"
            real_interpreter.write_text("", encoding="utf-8")
            alias = root / "alias"
            alias.symlink_to(root / "real", target_is_directory=True)
            alias_interpreter = alias / "bin" / "python"

            with (
                mock.patch.object(
                    air_with_profile,
                    "_air_python",
                    return_value=alias_interpreter,
                ),
                mock.patch.object(
                    air_with_profile.sys,
                    "executable",
                    str(real_interpreter),
                ),
                mock.patch.object(air_with_profile.os, "execv") as execv,
            ):
                air_with_profile._reexec_with_air_python(root / "air")

            execv.assert_not_called()

    def test_reexec_preserves_distinct_virtual_environment_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            base = root / "base-python"
            base.write_text("", encoding="utf-8")
            current_bin = root / "current-venv" / "bin"
            target_bin = root / "target-venv" / "bin"
            current_bin.mkdir(parents=True)
            target_bin.mkdir(parents=True)
            current_interpreter = current_bin / "python"
            target_interpreter = target_bin / "python"
            current_interpreter.symlink_to(base)
            target_interpreter.symlink_to(base)

            with (
                mock.patch.object(
                    air_with_profile,
                    "_air_python",
                    return_value=target_interpreter,
                ),
                mock.patch.object(
                    air_with_profile.sys,
                    "executable",
                    str(current_interpreter),
                ),
                mock.patch.object(air_with_profile.os, "execv") as execv,
                mock.patch.object(
                    air_with_profile.sys,
                    "argv",
                    ["air_with_profile.py", "--version"],
                ),
            ):
                air_with_profile._reexec_with_air_python(root / "air")

            execv.assert_called_once_with(
                str(target_interpreter),
                [
                    str(target_interpreter),
                    str(pathlib.Path(air_with_profile.__file__).resolve()),
                    "--version",
                ],
            )

    def test_other_air_version_is_rejected_before_cli_import(self) -> None:
        with (
            mock.patch.object(
                air_with_profile, "_air_executable", return_value=pathlib.Path("/air")
            ),
            mock.patch.object(air_with_profile, "_reexec_with_air_python"),
            mock.patch.object(
                air_with_profile.importlib.metadata,
                "version",
                return_value="1.0.0b1",
            ),
            self.assertRaisesRegex(SystemExit, "Unsupported AIR CLI version 1.0.0b1"),
        ):
            air_with_profile.main()

    def test_stable_config_preserves_image_compute_and_offline_paths(self) -> None:
        template = (
            ROOT / "config" / "qwen3vl-32b-h100-zero-egress.template.yaml"
        ).read_text(encoding="utf-8")

        for required in (
            "url: vllm/vllm-openai:v0.25.0",
            "num_accelerators: 1",
            "accelerator_type: GPU_1xH100",
            'TEST_RESULT_DIR: "__RESULT_DIR__"',
            'TEST_MODEL_DIR: "__MODEL_DIR__"',
            "TEST_BLOCKED_PROBE_URL: https://example.com",
            "export HF_HUB_OFFLINE='1'",
            "export TRANSFORMERS_OFFLINE='1'",
        ):
            self.assertIn(required, template)


if __name__ == "__main__":
    unittest.main()
