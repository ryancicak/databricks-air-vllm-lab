from __future__ import annotations

import copy
import io
import json
import pathlib
import tempfile
import types
import unittest

from scripts import submit_with_result_task


def good_air_payload() -> dict:
    return {
        "run_name": "databricks-qwen3vl-32b-generic-zero-egress",
        "timeout_seconds": 1_200,
        "tasks": [
            {
                "task_key": "databricks-qwen3vl-32b-generic-zero-egress",
                "run_if": "ALL_SUCCESS",
                "timeout_seconds": 0,
                "email_notifications": {},
                "gen_ai_compute_task": {
                    "compute": {
                        "gpu_type": "GPU_1xH100",
                        "num_gpus": 1,
                        "gpu_node_pool_id": None,
                    },
                    "training_script_path": (
                        "/Workspace/Users/test/.air/cli_launch/demo/run-uuid/command.sh"
                    ),
                    "yaml_parameters_file_path": (
                        "/Workspace/Users/test/.air/cli_launch/demo/run-uuid/"
                        "training_config.yaml"
                    ),
                    "mlflow_experiment_name": "/Users/test/demo",
                    "docker_image_url": "vllm/vllm-openai:v0.25.0",
                },
            }
        ],
    }


class SubmitWithResultTaskTests(unittest.TestCase):
    def test_private_artifact_paths_must_be_distinct_files(self) -> None:
        with self.assertRaisesRegex(
            submit_with_result_task.SameRunSubmissionError,
            "two different file paths",
        ):
            submit_with_result_task._validate_private_artifact_paths(
                pathlib.Path("."), pathlib.Path(".")
            )

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            receipt = root / "receipt.json"
            log = root / "submit.log"
            submit_with_result_task._validate_private_artifact_paths(receipt, log)
            with self.assertRaisesRegex(
                submit_with_result_task.SameRunSubmissionError,
                "two different file paths",
            ):
                submit_with_result_task._validate_private_artifact_paths(
                    receipt, receipt
                )

    def test_augment_builds_exact_same_parent_task_graph(self) -> None:
        original = good_air_payload()
        augmented, upload_path = submit_with_result_task.augment_jobs_payload(original)

        self.assertEqual(len(original["tasks"]), 1)
        self.assertEqual(augmented["timeout_seconds"], 1_200)
        self.assertEqual(
            [task["task_key"] for task in augmented["tasks"]],
            ["run_qwen_on_h100", "show_verified_result"],
        )
        viewer = augmented["tasks"][1]
        self.assertEqual(viewer["depends_on"], [{"task_key": "run_qwen_on_h100"}])
        self.assertEqual(viewer["max_retries"], 0)
        self.assertIs(viewer["retry_on_timeout"], False)
        self.assertEqual(
            viewer["notebook_task"]["base_parameters"],
            {
                "parent_run_id": "{{job.run_id}}",
                "source_task_run_id": "{{tasks.run_qwen_on_h100.run_id}}",
            },
        )
        self.assertNotIn("result_dir", viewer["notebook_task"]["base_parameters"])
        self.assertNotIn("source_compute", viewer["notebook_task"]["base_parameters"])
        self.assertEqual(
            upload_path,
            "/Workspace/Users/test/.air/cli_launch/demo/run-uuid/show_verified_result",
        )
        self.assertEqual(
            viewer["notebook_task"]["notebook_path"],
            upload_path,
        )
        self.assertEqual(
            augmented["environments"],
            [{"environment_key": "result-viewer", "spec": {"client": "4"}}],
        )

    def test_augment_rejects_wrong_hardware_or_image(self) -> None:
        for mutation in ("hardware", "image"):
            payload = good_air_payload()
            task = payload["tasks"][0]["gen_ai_compute_task"]
            if mutation == "hardware":
                task["compute"]["gpu_type"] = "GPU_1xA10"
            else:
                task["docker_image_url"] = "untrusted/image:latest"
            with (
                self.subTest(mutation=mutation),
                self.assertRaises(submit_with_result_task.SameRunSubmissionError),
            ):
                submit_with_result_task.augment_jobs_payload(payload)

    def test_augment_and_validator_reject_task_retries(self) -> None:
        for field, value in (("max_retries", 3), ("retry_on_timeout", True)):
            payload = good_air_payload()
            payload["tasks"][0][field] = value
            with (
                self.subTest(task="source", field=field),
                self.assertRaises(submit_with_result_task.SameRunSubmissionError),
            ):
                submit_with_result_task.augment_jobs_payload(payload)

        augmented, _upload_path = submit_with_result_task.augment_jobs_payload(
            good_air_payload()
        )
        for field, value in (
            ("max_retries", 3),
            ("retry_on_timeout", True),
            ("run_if", "ALL_DONE"),
            ("timeout_seconds", 301),
        ):
            mutated = copy.deepcopy(augmented)
            mutated["tasks"][1][field] = value
            with (
                self.subTest(task="result", field=field),
                self.assertRaises(submit_with_result_task.SameRunSubmissionError),
            ):
                submit_with_result_task.validate_augmented_payload(mutated)

    def test_private_artifacts_refuse_symbolic_links(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            target = root / "target.txt"
            target.write_text("keep", encoding="utf-8")
            link = root / "private.json"
            try:
                link.symlink_to(target)
            except OSError:
                self.skipTest("symbolic links are not available")
            with self.assertRaisesRegex(
                submit_with_result_task.SameRunSubmissionError,
                "symbolic link",
            ):
                submit_with_result_task._write_private_json(link, {"safe": True})
            self.assertEqual(target.read_text(encoding="utf-8"), "keep")

    def test_augment_rejects_native_or_multiple_source_tasks(self) -> None:
        native = good_air_payload()
        task = native["tasks"][0]
        task["ai_runtime_task"] = task.pop("gen_ai_compute_task")
        with self.assertRaises(submit_with_result_task.SameRunSubmissionError):
            submit_with_result_task.augment_jobs_payload(native)

        multiple = good_air_payload()
        multiple["tasks"].append(copy.deepcopy(multiple["tasks"][0]))
        with self.assertRaises(submit_with_result_task.SameRunSubmissionError):
            submit_with_result_task.augment_jobs_payload(multiple)

    def test_submit_receipt_accepts_modern_and_legacy_jobs_urls(self) -> None:
        for url in (
            "https://workspace.example/jobs/runs/789?o=123",
            "https://workspace.example/?o=123#job/456/run/789",
        ):
            with self.subTest(url=url):
                self.assertEqual(
                    submit_with_result_task._valid_submit_result(
                        {"run_id": 789, "run_url": url},
                        "https://workspace.example",
                    ),
                    (789, url),
                )

        self.assertEqual(
            submit_with_result_task._valid_submit_result(
                {"run_id": 789, "run_url": None},
                "https://workspace.example",
            ),
            (789, "https://workspace.example/jobs/runs/789"),
        )

    def test_upload_reuses_only_an_identical_existing_notebook(self) -> None:
        class AlreadyExists(Exception):
            error_code = "RESOURCE_ALREADY_EXISTS"

        source_bytes = b"# Databricks notebook source\nprint('safe')\n"

        class WorkspaceApi:
            def mkdirs(self, _path):
                return None

            def upload(self, **_kwargs):
                raise AlreadyExists

            def download(self, _path, **_kwargs):
                return io.BytesIO(source_bytes)

        workspace = types.SimpleNamespace(workspace=WorkspaceApi())
        with tempfile.TemporaryDirectory() as directory:
            source = pathlib.Path(directory) / "viewer.py"
            source.write_bytes(source_bytes)
            submit_with_result_task._upload_viewer_notebook(
                workspace,
                source,
                "/Workspace/Users/test/.air/run/show_verified_result",
            )

            workspace.workspace.download = lambda *_args, **_kwargs: io.BytesIO(
                b"# Databricks notebook source\nprint('different')\n"
            )
            with self.assertRaisesRegex(
                submit_with_result_task.SameRunSubmissionError,
                "does not match",
            ):
                submit_with_result_task._upload_viewer_notebook(
                    workspace,
                    source,
                    "/Workspace/Users/test/.air/run/show_verified_result",
                )

    def test_real_path_uploads_notebook_then_submits_once(self) -> None:
        original_payload = good_air_payload()
        calls: dict[str, list] = {"uploads": [], "submits": []}

        class WorkspaceApi:
            def mkdirs(self, path):
                calls.setdefault("mkdirs", []).append(path)

            def upload(self, **kwargs):
                calls["uploads"].append(kwargs)

        workspace = types.SimpleNamespace(
            workspace=WorkspaceApi(),
            config=types.SimpleNamespace(host="https://workspace.example"),
        )

        class JobsApiClient:
            def _build_jobs_payload(self):
                return copy.deepcopy(original_payload)

        def original_submit(payload, _workspace, **kwargs):
            calls["submits"].append((payload, kwargs))
            return {
                "run_id": "789",
                "run_url": "https://workspace.example/jobs/123/runs/789",
            }

        jobs_module = types.SimpleNamespace(
            JobsApiClient=JobsApiClient,
            submit_workload=original_submit,
            _get_auth_headers=None,
        )

        def air_main(arguments):
            client = jobs_module.JobsApiClient()
            payload = client._build_jobs_payload()
            jobs_module.submit_workload(
                payload,
                workspace,
                idempotency_token="one-stable-key",
            )
            self.assertIn("--json", arguments)
            return 0

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            viewer_source = root / "viewer.py"
            viewer_source.write_text(
                "# Databricks notebook source\nprint('safe')\n", encoding="utf-8"
            )
            receipt = root / "receipt.json"
            private_log = root / "submit.log"
            dry_run = submit_with_result_task.execute(
                air_arguments=[
                    "run",
                    "--file",
                    "rendered/config.yaml",
                    "--profile",
                    "test",
                    "--idempotency-key",
                    "one-stable-key",
                ],
                viewer_source=viewer_source,
                private_receipt=receipt,
                private_log=private_log,
                jobs_api_module=jobs_module,
                air_main=air_main,
            )
            saved = json.loads(receipt.read_text())

        self.assertFalse(dry_run)
        self.assertEqual(saved["status"], "PENDING")
        self.assertEqual(
            saved["task_keys"], ["run_qwen_on_h100", "show_verified_result"]
        )
        self.assertEqual(len(calls["uploads"]), 1)
        self.assertEqual(len(calls["submits"]), 1)
        submitted, kwargs = calls["submits"][0]
        self.assertEqual(len(submitted["tasks"]), 2)
        self.assertEqual(kwargs["idempotency_token"], "one-stable-key")

    def test_dry_run_builds_two_tasks_without_upload_or_submit(self) -> None:
        original_payload = good_air_payload()

        class JobsApiClient:
            def _build_jobs_payload(self):
                return copy.deepcopy(original_payload)

        def unexpected_submit(*_args, **_kwargs):
            raise AssertionError("dry-run must not submit")

        jobs_module = types.SimpleNamespace(
            JobsApiClient=JobsApiClient,
            submit_workload=unexpected_submit,
            _get_auth_headers=None,
        )

        def air_main(_arguments):
            payload = jobs_module.JobsApiClient()._build_jobs_payload()
            self.assertEqual(len(payload["tasks"]), 2)
            return 0

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            viewer_source = root / "viewer.py"
            viewer_source.write_text("# Databricks notebook source\n", encoding="utf-8")
            receipt = root / "receipt.json"
            private_log = root / "submit.log"
            dry_run = submit_with_result_task.execute(
                air_arguments=[
                    "run",
                    "--file",
                    "rendered/config.yaml",
                    "--profile",
                    "test",
                    "--dry-run",
                ],
                viewer_source=viewer_source,
                private_receipt=receipt,
                private_log=private_log,
                jobs_api_module=jobs_module,
                air_main=air_main,
            )
            saved = json.loads(receipt.read_text())

        self.assertTrue(dry_run)
        self.assertEqual(saved["status"], "DRY_RUN_OK")


if __name__ == "__main__":
    unittest.main()
