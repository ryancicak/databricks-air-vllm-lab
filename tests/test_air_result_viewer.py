from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import sys
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks/03_air_result_viewer.py"
SPEC = importlib.util.spec_from_file_location("air_result_viewer", NOTEBOOK)
assert SPEC is not None and SPEC.loader is not None
viewer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = viewer
SPEC.loader.exec_module(viewer)

RUN_ID = 123
TASK_RUN_ID = 456
PRINCIPAL = "test-runtime-principal"
MLFLOW_RUN_ID = "a" * 32
RESULT_DIR = "/Volumes/catalog/schema/results_volume/qwen3vl/results"


def _state() -> dict[str, str]:
    return {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"}


def good_source_evidence() -> tuple[dict, dict]:
    task = {
        "task_key": "run_qwen_on_h100",
        "run_id": TASK_RUN_ID,
        "attempt_number": 0,
        "execution_duration": 242_000,
        "setup_duration": 151_000,
        "start_time": 1_000,
        "end_time": 394_000,
        "state": _state(),
        "gen_ai_compute_task": {
            "compute": {"gpu_type": viewer.GPU_TYPE, "num_gpus": 1}
        },
    }
    output_task = copy.deepcopy(task)
    output_task["gen_ai_compute_task"].update(
        {
            "docker_image_url": viewer.IMAGE,
            "env_vars": {
                "TEST_BLOCKED_PROBE_URL": viewer.BLOCKED_PROBE_URL,
                "TEST_RESULT_DIR": RESULT_DIR,
            },
        }
    )
    run = {
        "run_id": RUN_ID,
        "creator_user_name": PRINCIPAL,
        "state": {"life_cycle_state": "RUNNING"},
        "tasks": [
            task,
            {
                "task_key": "show_verified_result",
                "run_id": 789,
                "depends_on": [{"task_key": "run_qwen_on_h100"}],
                "state": {"life_cycle_state": "RUNNING"},
                "notebook_task": {"notebook_path": "/Workspace/test/viewer"},
            },
        ],
    }
    task_output = {
        "gen_ai_compute_output": {
            "created_by_email": PRINCIPAL,
            "gpu_type": viewer.GPU_TYPE,
            "gpus": 1,
            "run_status": "COMPLETED",
            "run_info": {"mlflow_run_id": MLFLOW_RUN_ID},
        },
        "metadata": {
            "run_id": TASK_RUN_ID,
            "creator_user_name": PRINCIPAL,
            "state": _state(),
            "tasks": [output_task],
        },
    }
    return run, task_output


def _recorded_validation(prompt_id: str, text: str) -> dict[str, object]:
    checks, categories = viewer._response_checks(prompt_id, text, "stop")
    return {
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "pii_like_categories": categories,
        "pii_like_scan_passed": not categories,
    }


def good_result() -> dict:
    governance = (
        "- **Access control**: applies consistent permissions.\n"
        "- **Lineage**: records relationships between assets.\n"
        "- **Auditing**: records access and changes."
    )
    lakebase = json.dumps(
        {
            "lakebase_workload": "Use Lakebase for an OLTP application.",
            "delta_lake_workload": "Use Delta Lake for analytics.",
            "together": "Use both for operational and analytical workloads.",
        }
    )
    return {
        "stage": "success",
        "source_type": "standalone_synthetic_prompt_test",
        "model": viewer.MODEL_ID,
        "model_revision_requested": viewer.MODEL_REVISION,
        "model_revision": viewer.MODEL_REVISION,
        "model_delivery": "pre_staged_offline",
        "model_file_count": viewer.MODEL_FILE_COUNT,
        "model_validated_bytes": viewer.MODEL_VALIDATED_BYTES,
        "model_sha256_validated": True,
        "model_quantization_method": "fp8",
        "unexpected_model_files": [],
        "declared_image": viewer.IMAGE,
        "declared_image_digest_amd64": viewer.IMAGE_DIGEST_AMD64,
        "package_versions": {"vllm": viewer.VLLM_VERSION},
        "h100_assertion_passed": True,
        "all_response_checks_passed": True,
        "all_pii_like_scans_passed": True,
        "mlflow_run_id": MLFLOW_RUN_ID,
        "gpu_details": [{"name": "NVIDIA H100 80GB HBM3"}],
        "blocked_egress_probe": {
            "url": viewer.BLOCKED_PROBE_URL,
            "unexpectedly_allowed": False,
            "dns_block_confirmed": True,
            "redirects_disabled": True,
        },
        "generations": [
            {
                "prompt_id": viewer.PROMPT_IDS[0],
                "source_prompt": viewer.PROMPT_TEXTS[viewer.PROMPT_IDS[0]],
                "generated_text": governance,
                "generated_token_count": 24,
                "finish_reason": "stop",
                "validation": _recorded_validation(viewer.PROMPT_IDS[0], governance),
            },
            {
                "prompt_id": viewer.PROMPT_IDS[1],
                "source_prompt": viewer.PROMPT_TEXTS[viewer.PROMPT_IDS[1]],
                "generated_text": lakebase,
                "generated_token_count": 32,
                "finish_reason": "stop",
                "validation": _recorded_validation(viewer.PROMPT_IDS[1], lakebase),
            },
        ],
    }


class AirResultViewerTests(unittest.TestCase):
    def test_viewer_derives_result_path_from_authoritative_task_output(self) -> None:
        run, task_output = good_source_evidence()
        evidence = viewer.validate_source_evidence(
            run,
            task_output,
            parent_run_id=RUN_ID,
            source_task_run_id=TASK_RUN_ID,
        )
        self.assertEqual(evidence.duration_ms, 393_000)
        self.assertEqual(
            str(evidence.result_path),
            f"{RESULT_DIR}/{MLFLOW_RUN_ID}{viewer.RESULT_SUFFIX}",
        )

    def test_valid_result_produces_safe_human_readable_report(self) -> None:
        run, task_output = good_source_evidence()
        evidence = viewer.validate_source_evidence(
            run,
            task_output,
            parent_run_id=RUN_ID,
            source_task_run_id=TASK_RUN_ID,
        )
        report = viewer.validate_result(good_result(), evidence)
        page = viewer.build_html(report)
        self.assertIn("Verified AIR result · same parent job", page)
        self.assertIn("Qwen3-VL 32B on one H100", page)
        self.assertIn("GPU_1xH100", page)
        self.assertIn("Succeeded", page)
        self.assertIn("6m 33s", page)
        self.assertIn('id="source-h100-task-summary"', page)
        self.assertIn('id="durable-result"', page)
        self.assertIn('id="source-h100-verification"', page)
        self.assertIn("Result task (CPU) in this same job", page)
        self.assertIn("without a second job or manual JSON hunt", page)
        self.assertIn("Use Lakebase for an OLTP application.", page)
        self.assertIn("<b>Access control:</b>", page)
        self.assertIn("Question 1 · Unity Catalog governance", page)
        self.assertIn("Question 2 · Lakebase and Delta Lake", page)
        self.assertIn("Actual prompt sent to Qwen", page)
        self.assertIn(viewer.PROMPT_TEXTS[viewer.PROMPT_IDS[0]], page)
        self.assertIn(viewer.PROMPT_TEXTS[viewer.PROMPT_IDS[1]], page)
        self.assertNotIn("**", page)
        self.assertNotIn(str(RUN_ID), page)
        self.assertNotIn(RESULT_DIR, page)
        self.assertNotIn(PRINCIPAL, page)

    def test_viewer_rejects_a_generation_with_a_different_source_prompt(self) -> None:
        run, task_output = good_source_evidence()
        evidence = viewer.validate_source_evidence(
            run,
            task_output,
            parent_run_id=RUN_ID,
            source_task_run_id=TASK_RUN_ID,
        )
        result = good_result()
        result["generations"][0]["source_prompt"] = "A different prompt"
        with self.assertRaises(viewer.ViewerValidationError):
            viewer.validate_result(result, evidence)

    def test_source_run_hardware_cannot_be_overridden_by_a_parameter(self) -> None:
        run, task_output = good_source_evidence()
        run["tasks"][0]["gen_ai_compute_task"]["compute"]["gpu_type"] = "GPU_1xA10"
        with self.assertRaises(viewer.ViewerValidationError):
            viewer.validate_source_evidence(
                run,
                task_output,
                parent_run_id=RUN_ID,
                source_task_run_id=TASK_RUN_ID,
            )

    def test_cpu_only_repair_mode_accepts_one_prior_successful_viewer_attempt(
        self,
    ) -> None:
        run, task_output = good_source_evidence()
        previous = run["tasks"][1]
        previous["attempt_number"] = 0
        previous["state"] = _state()
        current = copy.deepcopy(previous)
        current["run_id"] = 790
        current["attempt_number"] = 1
        current["state"] = {"life_cycle_state": "RUNNING"}
        run["tasks"].append(current)

        with self.assertRaises(viewer.ViewerValidationError):
            viewer.validate_source_evidence(
                run,
                task_output,
                parent_run_id=RUN_ID,
                source_task_run_id=TASK_RUN_ID,
            )

        evidence = viewer.validate_source_evidence(
            run,
            task_output,
            parent_run_id=RUN_ID,
            source_task_run_id=TASK_RUN_ID,
            allow_result_task_repair=True,
        )
        self.assertEqual(evidence.mlflow_run_id, MLFLOW_RUN_ID)

        previous["state"]["result_state"] = "FAILED"
        with self.assertRaises(viewer.ViewerValidationError):
            viewer.validate_source_evidence(
                run,
                task_output,
                parent_run_id=RUN_ID,
                source_task_run_id=TASK_RUN_ID,
                allow_result_task_repair=True,
            )

    def test_total_source_duration_wins_over_task_execution_duration(self) -> None:
        run, task_output = good_source_evidence()
        evidence = viewer.validate_source_evidence(
            run,
            task_output,
            parent_run_id=RUN_ID,
            source_task_run_id=TASK_RUN_ID,
        )
        self.assertEqual(run["tasks"][0]["execution_duration"], 242_000)
        self.assertEqual(evidence.duration_ms, 393_000)

    def test_result_directory_cannot_escape_the_source_volume(self) -> None:
        run, task_output = good_source_evidence()
        task_output["metadata"]["tasks"][0]["gen_ai_compute_task"]["env_vars"][
            "TEST_RESULT_DIR"
        ] = "/Volumes/catalog/schema/volume/../private"
        with self.assertRaises(viewer.ViewerValidationError):
            viewer.validate_source_evidence(
                run,
                task_output,
                parent_run_id=RUN_ID,
                source_task_run_id=TASK_RUN_ID,
            )

    def test_result_must_match_the_source_mlflow_run(self) -> None:
        run, task_output = good_source_evidence()
        evidence = viewer.validate_source_evidence(
            run,
            task_output,
            parent_run_id=RUN_ID,
            source_task_run_id=TASK_RUN_ID,
        )
        result = good_result()
        result["mlflow_run_id"] = "b" * 32
        with self.assertRaises(viewer.ViewerValidationError):
            viewer.validate_result(result, evidence)

    def test_html_escapes_every_displayed_value(self) -> None:
        report = viewer.ViewerReport(
            duration_ms=1_000,
            gpu_name="NVIDIA H100 <script>alert(1)</script>",
            governance_prompt="<script>alert(2)</script>",
            governance_bullets=("<b>one</b>", "two", "three"),
            lakebase_prompt="<svg onload=alert(3)>",
            lakebase_answer="<img src=x onerror=alert(1)>",
            delta_lake_answer="safe",
            together_answer="safe",
        )
        page = viewer.build_html(report)
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertNotIn("<script>alert(2)</script>", page)
        self.assertNotIn("<svg onload=alert(3)>", page)
        self.assertNotIn("<img src=x", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("&lt;svg onload=alert(3)&gt;", page)
        self.assertIn("&lt;img src=x", page)

    def test_source_output_retry_is_bounded_and_recovers(self) -> None:
        run, expected = good_source_evidence()

        class ApiClient:
            calls = 0

            def do(self, *_args, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("not ready")
                if self.calls == 2:
                    return {"metadata": {}}
                return expected

        client = type("Client", (), {"api_client": ApiClient()})()
        sleeps: list[float] = []
        actual = viewer._load_source_evidence_with_retry(
            client,
            run,
            parent_run_id=RUN_ID,
            source_task_run_id=TASK_RUN_ID,
            attempts=3,
            delay_seconds=0.25,
            sleeper=sleeps.append,
        )
        self.assertEqual(actual.mlflow_run_id, MLFLOW_RUN_ID)
        self.assertEqual(sleeps, [0.25, 0.25])

    def test_notebook_preserves_html_as_its_final_visible_output(self) -> None:
        class Widgets:
            @staticmethod
            def text(*_args) -> None:
                return None

            @staticmethod
            def get(name: str) -> str:
                return str(RUN_ID if name == "parent_run_id" else TASK_RUN_ID)

        class Notebook:
            @staticmethod
            def exit(*_args) -> None:
                raise AssertionError("notebook.exit would replace the HTML output")

        dbutils = type("Dbutils", (), {"widgets": Widgets(), "notebook": Notebook()})()
        displayed: list[str] = []
        evidence = viewer.SourceEvidence(
            result_path=pathlib.PurePosixPath("/Volumes/test/result.json"),
            mlflow_run_id=MLFLOW_RUN_ID,
            duration_ms=1_000,
        )
        report = viewer.ViewerReport(
            duration_ms=1_000,
            gpu_name="NVIDIA H100 80GB HBM3",
            governance_prompt=viewer.PROMPT_TEXTS[viewer.PROMPT_IDS[0]],
            governance_bullets=("one", "two", "three"),
            lakebase_prompt=viewer.PROMPT_TEXTS[viewer.PROMPT_IDS[1]],
            lakebase_answer="Lakebase answer.",
            delta_lake_answer="Delta Lake answer.",
            together_answer="Together answer.",
        )

        with (
            mock.patch.object(viewer, "_api_get", return_value={}),
            mock.patch.object(
                viewer,
                "_load_source_evidence_with_retry",
                return_value=evidence,
            ),
            mock.patch.object(viewer, "_load_result_with_retry", return_value={}),
            mock.patch.object(viewer, "validate_result", return_value=report),
        ):
            viewer.run_notebook(dbutils, displayed.append, lambda: object())

        self.assertEqual(len(displayed), 1)
        self.assertIn("SOURCE H100 VERIFICATION: PASS", displayed[0])
        self.assertIn("Generated answer 1", displayed[0])
        self.assertIn("Generated answer 2", displayed[0])


if __name__ == "__main__":
    unittest.main()
