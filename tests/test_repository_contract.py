from __future__ import annotations

import contextlib
import argparse
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from runtime import qwen3vl_32b_databricks_test as runtime_test
from scripts import render_config, stage_model, validate_run


ROOT = pathlib.Path(__file__).resolve().parent.parent


class RepositoryContractTests(unittest.TestCase):
    def test_manifest_matches_runtime_and_validator_contracts(self) -> None:
        manifest = json.loads(
            (ROOT / "runtime/model-manifest-qwen3vl-32b-fp8.json").read_text()
        )
        self.assertEqual(manifest["repo_id"], runtime_test.MODEL_ID)
        self.assertEqual(manifest["revision"], runtime_test.MODEL_REVISION)
        self.assertEqual(manifest["revision"], validate_run.MODEL_REVISION)
        self.assertEqual(len(manifest["files"]), runtime_test.MODEL_EXPECTED_FILE_COUNT)
        self.assertEqual(len(manifest["files"]), validate_run.MODEL_FILE_COUNT)
        total_bytes = sum(item["size"] for item in manifest["files"].values())
        self.assertEqual(total_bytes, runtime_test.MODEL_EXPECTED_BYTES)
        self.assertEqual(total_bytes, validate_run.MODEL_VALIDATED_BYTES)

    def test_image_contract_is_consistent(self) -> None:
        template = (
            ROOT / "config/qwen3vl-32b-h100-zero-egress.template.yaml"
        ).read_text()
        self.assertIn(f"url: {runtime_test.IMAGE}", template)
        self.assertIn("accelerator_type: GPU_1xH100", template)
        self.assertIn("max_retries: 0", template)
        self.assertIn("timeout_minutes: 20", template)
        self.assertIn("  umask 077", template)
        self.assertIn('cat "$SUMMARY_FILE"', template)
        self.assertNotIn("| tee ", template)
        self.assertIn('LOCAL_DRIVER_LOG="/tmp/', template)
        self.assertIn('>"$LOCAL_DRIVER_LOG" 2>&1', template)
        self.assertNotIn('>"$DRIVER_LOG" 2>&1', template)
        self.assertIn('cp "$LOCAL_DRIVER_LOG" "$DRIVER_LOG"', template)
        self.assertIn("trap cleanup_local_driver_log EXIT", template)
        self.assertIn("DATABRICKS_32B_STAGE=runtime_active", template)
        self.assertIn('wait "$DRIVER_PID"', template)
        self.assertEqual(
            runtime_test.IMAGE_DIGEST_AMD64, validate_run.IMAGE_DIGEST_AMD64
        )
        self.assertEqual(runtime_test.VLLM_VERSION, validate_run.VLLM_VERSION)
        self.assertEqual(runtime_test.LINEAR_BACKEND, "cutlass")

    def test_renderer_replaces_every_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "rendered.yaml"
            arguments = [
                "render_config.py",
                "--model-dir",
                "/Volumes/catalog/schema/models/model",
                "--result-dir",
                "/Volumes/catalog/schema/results/run",
                "--output",
                str(output),
            ]
            with (
                mock.patch.object(sys, "argv", arguments),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                render_config.main()
            content = output.read_text()
            self.assertNotIn("__ABSOLUTE_CODE_ROOT__", content)
            self.assertNotIn("__MODEL_DIR__", content)
            self.assertNotIn("__RESULT_DIR__", content)

    def test_volume_path_rejects_relative_components(self) -> None:
        with self.assertRaises(SystemExit):
            render_config.volume_path(
                "/Volumes/catalog/schema/volume/../escape", "--model-dir"
            )

        invalid_stage_paths = (
            "relative/Volumes/catalog/schema/volume",
            "/Volumes/catalog/schema/volume/../escape",
            "/Volumes/catalog/schema/volume/./model",
            "/Volumes/catalog/schema/volume//model",
        )
        for value in invalid_stage_paths:
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                stage_model.volume_path(value)
        self.assertEqual(
            stage_model.volume_path("/Volumes/catalog/schema/volume/model"),
            ("catalog", "schema", "volume"),
        )

    def test_notebooks_are_clean_templates(self) -> None:
        for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
            notebook = json.loads(path.read_text())
            self.assertEqual(len(notebook["cells"]), 5, path.name)
            for cell in notebook["cells"]:
                self.assertFalse(cell.get("outputs", []), path.name)
                self.assertIsNone(cell.get("execution_count"), path.name)

    def test_architecture_uses_precise_status_language(self) -> None:
        for path in (ROOT / "docs/architecture").glob("*.svg"):
            content = path.read_text()
            self.assertNotIn("AI RUNTIME BETA", content, path.name)
            self.assertNotIn("Fully offline", content, path.name)
            self.assertNotIn("Serverless staging", content, path.name)
        detailed = (
            ROOT / "docs/architecture/databricks-air-vllm-zero-egress.svg"
        ).read_text()
        self.assertIn("AI RUNTIME · PUBLIC PREVIEW", detailed)
        self.assertIn("AIR CLI · BETA", detailed)

    def test_runtime_rejects_prose_around_exact_bullet_response(self) -> None:
        response = runtime_test._validate_response(
            "unity_catalog_governance",
            "Intro text.\n"
            "- Access control governs permissions.\n"
            "- Lineage connects assets.\n"
            "- Auditing records changes.",
            "stop",
        )
        self.assertFalse(response["checks"]["exactly_three_bullets"])

    def test_runtime_requires_sentence_values_in_json_response(self) -> None:
        response = runtime_test._validate_response(
            "lakebase_and_delta_lake",
            json.dumps(
                {
                    "lakebase_workload": "OLTP",
                    "delta_lake_workload": "analytics",
                    "together": "both",
                }
            ),
            "stop",
        )
        self.assertFalse(response["checks"]["all_values_nonempty_strings"])

    def test_runtime_rejects_terminal_control_characters(self) -> None:
        response = runtime_test._validate_response(
            "unity_catalog_governance",
            "- Access control.\n- Lineage.\n- Auditing.\x1b[2J",
            "stop",
        )
        self.assertFalse(response["checks"]["no_unsafe_control_characters"])

    def test_runtime_builds_a_bounded_camera_safe_summary(self) -> None:
        state = {
            "model": runtime_test.MODEL_ID,
            "declared_image": runtime_test.IMAGE,
            "gpu_details": [{"name": "NVIDIA H100 80GB HBM3"}],
            "generations": [
                {
                    "prompt_id": "unity_catalog_governance",
                    "generated_text": "- Access control.\n- Lineage.\n- Auditing.",
                },
                {
                    "prompt_id": "lakebase_and_delta_lake",
                    "generated_text": json.dumps(
                        {
                            "lakebase_workload": "Use Lakebase for OLTP.",
                            "delta_lake_workload": "Use Delta Lake for analytics.",
                            "together": "Use both for operational analytics.",
                        }
                    ),
                },
            ],
        }

        lines = runtime_test._camera_summary_lines(state)
        output = "\n".join(lines)

        self.assertIn("AIR H100 RESULT", output)
        self.assertIn("COMPUTE: 1 x NVIDIA H100 80GB HBM3", output)
        self.assertIn("VALIDATION: PASS - 2 OF 2 ANSWERS", output)
        self.assertIn("Lakebase: Use Lakebase for OLTP.", output)
        self.assertNotIn("lakebase_workload", output)
        self.assertNotIn("/Volumes/", output)
        self.assertNotIn("DATABRICKS_32B_RESULT_PATH", output)


if __name__ == "__main__":
    unittest.main()
