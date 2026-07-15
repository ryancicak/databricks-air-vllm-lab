from __future__ import annotations

import contextlib
import copy
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from scripts import validate_run


RUN_ID = 123
TASK_RUN_ID = 456
PRINCIPAL = "test-service-principal"
IMAGE = "vllm/vllm-openai:v0.25.0"
CANARY = "https://example.com"
MLFLOW_RUN_ID = "a" * 32
RESULT_DIR = "/Volumes/catalog/schema/results/qwen3vl"


def _recorded_validation(checks: dict[str, bool]) -> dict[str, object]:
    return {
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "pii_like_categories": [],
        "pii_like_scan_passed": True,
    }


def good_evidence() -> tuple[dict, dict, dict]:
    terminated = {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"}
    source_task = {
        "task_key": validate_run.SOURCE_TASK_KEY,
        "run_id": TASK_RUN_ID,
        "attempt_number": 0,
        "state": terminated,
        "gen_ai_compute_task": {
            "compute": {"gpu_type": validate_run.GPU_TYPE, "num_gpus": 1},
            "docker_image_url": IMAGE,
        },
    }
    result_task = {
        "task_key": validate_run.RESULT_TASK_KEY,
        "run_id": 789,
        "attempt_number": 0,
        "state": terminated,
        "depends_on": [{"task_key": validate_run.SOURCE_TASK_KEY}],
        "notebook_task": {"notebook_path": "/Workspace/test/show_verified_result"},
        "environment_key": "result-viewer",
    }
    run = {
        "run_id": RUN_ID,
        "creator_user_name": PRINCIPAL,
        "state": terminated,
        "tasks": [source_task, result_task],
    }
    output_task = copy.deepcopy(source_task)
    output_task["gen_ai_compute_task"]["env_vars"] = {
        "TEST_BLOCKED_PROBE_URL": CANARY,
        "TEST_RESULT_DIR": RESULT_DIR,
    }
    task_output = {
        "gen_ai_compute_output": {
            "created_by_email": PRINCIPAL,
            "gpu_type": validate_run.GPU_TYPE,
            "gpus": 1,
            "run_status": "COMPLETED",
            "run_info": {"mlflow_run_id": MLFLOW_RUN_ID},
        },
        "metadata": {
            "run_id": TASK_RUN_ID,
            "creator_user_name": PRINCIPAL,
            "state": terminated,
            "tasks": [output_task],
        },
    }

    governance_text = (
        "- Access control applies consistent permissions.\n"
        "- Lineage records relationships between assets.\n"
        "- Auditing records access and changes."
    )
    governance_checks = {
        "nonempty": True,
        "finish_reason_stop": True,
        "no_unsafe_control_characters": True,
        "exactly_three_bullets": True,
        "ordered_access_control": True,
        "ordered_lineage": True,
        "ordered_auditing": True,
    }
    workload_text = json.dumps(
        {
            "lakebase_workload": "Use Lakebase for an OLTP application.",
            "delta_lake_workload": "Use Delta Lake for analytics.",
            "together": "Use both for operational and analytical workloads.",
        }
    )
    workload_checks = {
        "nonempty": True,
        "finish_reason_stop": True,
        "no_unsafe_control_characters": True,
        "valid_json_object": True,
        "exact_json_keys": True,
        "all_values_nonempty_strings": True,
        "lakebase_value_mentions_oltp": True,
        "delta_value_mentions_analytics": True,
    }
    result = {
        "stage": "success",
        "source_type": "standalone_synthetic_prompt_test",
        "model": validate_run.MODEL_ID,
        "model_revision_requested": validate_run.MODEL_REVISION,
        "model_revision": validate_run.MODEL_REVISION,
        "model_delivery": "pre_staged_offline",
        "model_file_count": validate_run.MODEL_FILE_COUNT,
        "model_validated_bytes": validate_run.MODEL_VALIDATED_BYTES,
        "model_sha256_validated": True,
        "model_quantization_method": "fp8",
        "unexpected_model_files": [],
        "declared_image": IMAGE,
        "declared_image_digest_amd64": validate_run.IMAGE_DIGEST_AMD64,
        "package_versions": {"vllm": validate_run.VLLM_VERSION},
        "h100_assertion_passed": True,
        "all_response_checks_passed": True,
        "all_pii_like_scans_passed": True,
        "mlflow_run_id": MLFLOW_RUN_ID,
        "gpu_details": [{"name": "NVIDIA H100 80GB HBM3"}],
        "blocked_egress_probe": {
            "url": CANARY,
            "unexpectedly_allowed": False,
            "dns_block_confirmed": True,
            "redirects_disabled": True,
        },
        "generations": [
            {
                "prompt_id": "unity_catalog_governance",
                "generated_text": governance_text,
                "generated_token_count": 24,
                "finish_reason": "stop",
                "validation": _recorded_validation(governance_checks),
            },
            {
                "prompt_id": "lakebase_and_delta_lake",
                "generated_text": workload_text,
                "generated_token_count": 32,
                "finish_reason": "stop",
                "validation": _recorded_validation(workload_checks),
            },
        ],
    }
    return run, task_output, result


def validate(result_mutator=None) -> list[str]:
    run, task_output, result = good_evidence()
    if result_mutator is not None:
        result_mutator(result)
    errors, _ = validate_run.validate_evidence(
        run,
        task_output,
        result,
        expected_run_id=RUN_ID,
    )
    return errors


class ValidateRunTests(unittest.TestCase):
    def test_valid_evidence_passes(self) -> None:
        self.assertEqual(validate(), [])

    def test_summary_is_camera_safe_and_labels_both_tasks(self) -> None:
        run, task_output, result = good_evidence()
        errors, summary = validate_run.validate_evidence(
            run, task_output, result, expected_run_id=RUN_ID
        )
        self.assertEqual(errors, [])
        self.assertEqual(summary["source_compute"], "GPU_1xH100")
        self.assertEqual(summary["result_task"], "show_verified_result (CPU)")
        self.assertNotIn("run_id", summary)
        self.assertNotIn("task_run_id", summary)

    def test_control_plane_requires_exactly_two_named_tasks(self) -> None:
        run, task_output, result = good_evidence()
        run["tasks"].pop()
        errors, _ = validate_run.validate_evidence(
            run, task_output, result, expected_run_id=RUN_ID
        )
        self.assertIn("exactly two tasks", "\n".join(errors))

    def test_control_plane_requires_dependent_cpu_result_task(self) -> None:
        run, task_output, result = good_evidence()
        run["tasks"][1]["depends_on"] = []
        run["tasks"][1]["gen_ai_compute_task"] = {}
        errors, _ = validate_run.validate_evidence(
            run, task_output, result, expected_run_id=RUN_ID
        )
        combined = "\n".join(errors)
        self.assertIn("depends_on", combined)
        self.assertIn("CPU notebook task", combined)

    def test_stable_source_requires_custom_image(self) -> None:
        run, task_output, result = good_evidence()
        del run["tasks"][0]["gen_ai_compute_task"]["docker_image_url"]
        errors, _ = validate_run.validate_evidence(
            run, task_output, result, expected_run_id=RUN_ID
        )
        self.assertIn("docker_image_url", "\n".join(errors))

    def test_stable_source_requires_one_h100(self) -> None:
        run, task_output, result = good_evidence()
        run["tasks"][0]["gen_ai_compute_task"]["compute"]["gpu_type"] = "GPU_1xA10"
        errors, _ = validate_run.validate_evidence(
            run, task_output, result, expected_run_id=RUN_ID
        )
        self.assertIn("gpu_type", "\n".join(errors))

    def test_source_output_requires_legacy_h100_evidence(self) -> None:
        run, task_output, result = good_evidence()
        del task_output["gen_ai_compute_output"]
        errors, _ = validate_run.validate_evidence(
            run, task_output, result, expected_run_id=RUN_ID
        )
        self.assertIn("gen_ai_compute_output", "\n".join(errors))

    def test_result_path_is_derived_from_source_output(self) -> None:
        _, task_output, _ = good_evidence()
        self.assertEqual(
            str(validate_run._derive_result_path(task_output)),
            f"{RESULT_DIR}/{MLFLOW_RUN_ID}{validate_run.RESULT_SUFFIX}",
        )

    def test_private_receipt_supplies_parent_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            receipt = pathlib.Path(directory) / "receipt.json"
            receipt.write_text(
                json.dumps(
                    {
                        "status": "PENDING",
                        "run_id": str(RUN_ID),
                        "task_keys": [
                            validate_run.SOURCE_TASK_KEY,
                            validate_run.RESULT_TASK_KEY,
                        ],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(validate_run._receipt_run_id(receipt), RUN_ID)

    def test_bad_text_cannot_hide_behind_reported_pass_flags(self) -> None:
        def mutate(result: dict) -> None:
            result["generations"][0]["generated_text"] = "person@example.com"

        errors = validate(mutate)
        combined = "\n".join(errors)
        self.assertIn("independently recomputed checks", combined)
        self.assertIn("PII-like categories", combined)

    def test_non_json_answer_is_recomputed_as_failure(self) -> None:
        def mutate(result: dict) -> None:
            result["generations"][1]["generated_text"] = "This is not JSON."

        self.assertIn("valid_json_object", "\n".join(validate(mutate)))

    def test_terminal_control_characters_are_recomputed_as_failure(self) -> None:
        def mutate(result: dict) -> None:
            result["generations"][0]["generated_text"] += "\x1b[2J"

        self.assertIn("no_unsafe_control_characters", "\n".join(validate(mutate)))

    def test_extra_prose_around_three_bullets_is_rejected(self) -> None:
        def mutate(result: dict) -> None:
            result["generations"][0]["generated_text"] = (
                "Here are the answers:\n" + result["generations"][0]["generated_text"]
            )

        self.assertIn("exactly_three_bullets", "\n".join(validate(mutate)))

    def test_terse_json_values_are_not_accepted_as_sentences(self) -> None:
        def mutate(result: dict) -> None:
            result["generations"][1]["generated_text"] = json.dumps(
                {
                    "lakebase_workload": "OLTP",
                    "delta_lake_workload": "analytics",
                    "together": "both",
                }
            )

        self.assertIn("all_values_nonempty_strings", "\n".join(validate(mutate)))

    def test_wrong_declared_image_digest_is_rejected(self) -> None:
        def mutate(result: dict) -> None:
            result["declared_image_digest_amd64"] = "sha256:" + "0" * 64

        self.assertIn("declared_image_digest_amd64", "\n".join(validate(mutate)))

    def test_live_mode_fetches_source_and_result_without_manual_path(self) -> None:
        run, task_output, result = good_evidence()
        with (
            mock.patch.object(
                validate_run,
                "_run_databricks_json",
                side_effect=[run, task_output],
            ) as fetch,
            mock.patch.object(
                validate_run,
                "_run_databricks_text",
                return_value=json.dumps(result),
            ) as read_result,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            exit_code = validate_run.main(
                [
                    "--run-id",
                    str(RUN_ID),
                    "--profile",
                    "runtime-profile",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            fetch.call_args_list[0].args[0],
            [
                "api",
                "get",
                f"/api/2.2/jobs/runs/get?run_id={RUN_ID}",
                "--profile",
                "runtime-profile",
                "--output",
                "json",
            ],
        )
        self.assertEqual(
            read_result.call_args.args[0],
            [
                "fs",
                "cat",
                f"dbfs:{RESULT_DIR}/{MLFLOW_RUN_ID}{validate_run.RESULT_SUFFIX}",
                "--profile",
                "runtime-profile",
            ],
        )

    def test_live_mode_rejects_manual_result_json(self) -> None:
        arguments = [
            "--run-id",
            str(RUN_ID),
            "--result-json",
            "result.json",
            "--profile",
            "runtime-profile",
        ]
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaisesRegex(SystemExit, "2"),
        ):
            validate_run.main(arguments)


if __name__ == "__main__":
    unittest.main()
