#!/usr/bin/env python3
"""Validate the same-run AIR task graph and its durable 32B result.

The normal path needs only the private submission receipt and a Databricks CLI
profile. It discovers the source task, derives the result file from authoritative
task output, and reads it directly. No Volume browsing or JSON-tree navigation is
part of the workflow. Saved JSON inputs remain available for offline review.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any


MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct-FP8"
MODEL_REVISION = "4bf2c2f39c37c0fede78bede4056e1f18cdf8109"
MODEL_FILE_COUNT = 18
MODEL_VALIDATED_BYTES = 35_532_290_088
GPU_TYPE = "GPU_1xH100"
GPU_COUNT = 1
IMAGE = "vllm/vllm-openai:v0.25.0"
BLOCKED_PROBE_URL = "https://example.com"
SOURCE_TASK_KEY = "run_qwen_on_h100"
RESULT_TASK_KEY = "show_verified_result"
RESULT_SUFFIX = "_qwen3vl_32b_databricks_result.json"
MAX_RESULT_BYTES = 5_000_000
VLLM_VERSION = "0.25.0"
IMAGE_DIGEST_AMD64 = (
    "sha256:e1c1ff1af9a15921bfa11d1d95047258c1797392cdbfa296e7639da446b23f97"
)
PROMPT_IDS = ["unity_catalog_governance", "lakebase_and_delta_lake"]
PII_LIKE_PATTERNS = {
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "url": re.compile(r"\bhttps?://\S+", re.I),
    "uuid": re.compile(
        r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
        re.I,
    ),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}
UNSAFE_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_MISSING = object()


class EvidenceError(RuntimeError):
    """Raised when evidence cannot be loaded for validation."""


def _path_text(path: tuple[str | int, ...]) -> str:
    rendered = ""
    for component in path:
        if isinstance(component, int):
            rendered += f"[{component}]"
        else:
            rendered += ("." if rendered else "") + component
    return rendered


@dataclass
class Checks:
    errors: list[str] = field(default_factory=list)

    def value(
        self,
        document: Any,
        path: tuple[str | int, ...],
        source: str,
    ) -> Any:
        current = document
        for component in path:
            if isinstance(component, int):
                if not isinstance(current, list) or component >= len(current):
                    self.errors.append(
                        f"{source} is missing required field {_path_text(path)}"
                    )
                    return _MISSING
                current = current[component]
            else:
                if not isinstance(current, dict) or component not in current:
                    self.errors.append(
                        f"{source} is missing required field {_path_text(path)}"
                    )
                    return _MISSING
                current = current[component]
        return current

    def equal(
        self,
        document: Any,
        path: tuple[str | int, ...],
        expected: Any,
        source: str,
    ) -> Any:
        actual = self.value(document, path, source)
        if actual is not _MISSING and (
            type(actual) is not type(expected) or actual != expected
        ):
            self.errors.append(
                f"{source}.{_path_text(path)} failed its required value check"
            )
        return actual

    def one_item(self, value: Any, label: str) -> Any:
        if value is _MISSING:
            return _MISSING
        if not isinstance(value, list):
            self.errors.append(f"{label} must be a list; found {type(value).__name__}")
            return _MISSING
        if len(value) != 1:
            self.errors.append(
                f"{label} must contain exactly one item; found {len(value)}"
            )
        return value[0] if value else _MISSING


def _load_json_file(path: pathlib.Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvidenceError(f"Unable to read {label}") from exc
    except json.JSONDecodeError as exc:
        raise EvidenceError(f"Invalid JSON in {label}") from exc
    if not isinstance(payload, dict):
        raise EvidenceError(f"{label} must contain a JSON object")
    return payload


def _run_databricks_json(arguments: list[str], label: str) -> dict[str, Any]:
    try:
        process = subprocess.run(
            ["databricks", *arguments],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise EvidenceError(
            f"Unable to start the Databricks CLI while reading {label}"
        ) from exc
    if process.returncode != 0:
        raise EvidenceError(f"Databricks CLI could not read {label}")
    try:
        payload = json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        raise EvidenceError(
            f"Databricks CLI returned invalid JSON for {label}"
        ) from exc
    if not isinstance(payload, dict):
        raise EvidenceError(f"Databricks CLI returned a non-object for {label}")
    return payload


def _run_databricks_text(arguments: list[str], label: str) -> str:
    try:
        process = subprocess.run(
            ["databricks", *arguments],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise EvidenceError(
            f"Unable to start the Databricks CLI while reading {label}"
        ) from exc
    if process.returncode != 0:
        raise EvidenceError(f"Databricks CLI could not read {label}")
    return process.stdout


def _load_json_text(payload: str, label: str) -> dict[str, Any]:
    if not payload or len(payload.encode("utf-8")) > MAX_RESULT_BYTES:
        raise EvidenceError(f"{label} has an invalid size")
    try:
        document = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise EvidenceError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise EvidenceError(f"{label} must contain a JSON object")
    return document


def _receipt_run_id(path: pathlib.Path) -> int:
    receipt = _load_json_file(path, "private submission receipt")
    if receipt.get("status") != "PENDING":
        raise EvidenceError("The private submission receipt has an invalid status")
    if receipt.get("task_keys") != [SOURCE_TASK_KEY, RESULT_TASK_KEY]:
        raise EvidenceError("The private submission receipt has invalid task keys")
    run_id = receipt.get("run_id")
    if isinstance(run_id, str) and re.fullmatch(r"[1-9][0-9]*", run_id):
        return int(run_id)
    if type(run_id) is int and run_id > 0:
        return run_id
    raise EvidenceError("The private submission receipt has an invalid run ID")


def _matching_task(tasks: Any, task_key: str, label: str) -> dict[str, Any]:
    if not isinstance(tasks, list):
        raise EvidenceError(f"{label} is not a task list")
    matches = [
        task
        for task in tasks
        if isinstance(task, dict) and task.get("task_key") == task_key
    ]
    if len(matches) != 1:
        raise EvidenceError(f"{label} must contain exactly one {task_key} task")
    return matches[0]


def _extract_source_task_run_id(run: dict[str, Any]) -> int:
    tasks = run.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 2:
        raise EvidenceError("The parent Jobs run must contain exactly two tasks")
    source = _matching_task(tasks, SOURCE_TASK_KEY, "parent Jobs run")
    _matching_task(tasks, RESULT_TASK_KEY, "parent Jobs run")
    run_id = source.get("run_id")
    if type(run_id) is not int or run_id <= 0:
        raise EvidenceError("The source H100 task has an invalid run ID")
    return run_id


def _validated_result_dir(value: Any) -> pathlib.PurePosixPath:
    if not isinstance(value, str) or not value.startswith("/Volumes/"):
        raise EvidenceError("The source task result directory is not a UC Volume")
    if "\\" in value or "\x00" in value or any(ord(char) < 32 for char in value):
        raise EvidenceError("The source task result directory is malformed")
    pieces = value.split("/")
    if len(pieces) < 5 or pieces[:2] != ["", "Volumes"]:
        raise EvidenceError("The source task result directory is malformed")
    if any(piece in {"", ".", ".."} for piece in pieces[2:]):
        raise EvidenceError("The source task result directory is malformed")
    return pathlib.PurePosixPath(value)


def _derive_result_path(task_output: dict[str, Any]) -> pathlib.PurePosixPath:
    try:
        mlflow_run_id = task_output["gen_ai_compute_output"]["run_info"][
            "mlflow_run_id"
        ]
        metadata_tasks = task_output["metadata"]["tasks"]
    except (KeyError, TypeError) as exc:
        raise EvidenceError(
            "Source task output is missing authoritative result metadata"
        ) from exc
    if not isinstance(mlflow_run_id, str) or not re.fullmatch(
        r"[0-9a-f]{32}", mlflow_run_id
    ):
        raise EvidenceError("Source task output has an invalid MLflow run ID")
    source = _matching_task(metadata_tasks, SOURCE_TASK_KEY, "source task output")
    try:
        result_dir_value = source["gen_ai_compute_task"]["env_vars"]["TEST_RESULT_DIR"]
    except (KeyError, TypeError) as exc:
        raise EvidenceError(
            "Source task output is missing its authoritative result directory"
        ) from exc
    result_dir = _validated_result_dir(result_dir_value)
    result_path = result_dir / f"{mlflow_run_id}{RESULT_SUFFIX}"
    if result_path.parent != result_dir:
        raise EvidenceError("The derived durable result path is invalid")
    return result_path


def _nonempty_string(
    document: Any,
    path: tuple[str | int, ...],
    source: str,
    checks: Checks,
) -> Any:
    value = checks.value(document, path, source)
    if value is not _MISSING and (not isinstance(value, str) or not value.strip()):
        checks.errors.append(f"{source}.{_path_text(path)} must be a non-empty string")
    return value


def _validate_task_run_fields(task: Any, source: str, checks: Checks) -> Any:
    task_run_id = checks.value(task, ("run_id",), source)
    if task_run_id is not _MISSING and (
        type(task_run_id) is not int or task_run_id <= 0
    ):
        checks.errors.append(f"{source}.run_id must be a positive integer")
    checks.equal(task, ("attempt_number",), 0, source)
    checks.equal(task, ("state", "life_cycle_state"), "TERMINATED", source)
    checks.equal(task, ("state", "result_state"), "SUCCESS", source)
    return task_run_id


def _validate_source_task(
    task: Any,
    *,
    source: str,
    require_image: bool,
    checks: Checks,
) -> None:
    if isinstance(task, dict) and "ai_runtime_task" in task:
        checks.errors.append(f"{source} contains an unexpected ai_runtime_task")
    checks.equal(task, ("task_key",), SOURCE_TASK_KEY, source)
    checks.equal(
        task,
        ("gen_ai_compute_task", "compute", "gpu_type"),
        GPU_TYPE,
        source,
    )
    checks.equal(
        task,
        ("gen_ai_compute_task", "compute", "num_gpus"),
        GPU_COUNT,
        source,
    )
    if require_image:
        checks.equal(
            task,
            ("gen_ai_compute_task", "docker_image_url"),
            IMAGE,
            source,
        )


def _validate_result_task(task: Any, source: str, checks: Checks) -> None:
    checks.equal(task, ("task_key",), RESULT_TASK_KEY, source)
    _validate_task_run_fields(task, source, checks)
    dependencies = checks.value(task, ("depends_on",), source)
    if dependencies is not _MISSING and (
        not isinstance(dependencies, list)
        or len(dependencies) != 1
        or not isinstance(dependencies[0], dict)
        or dependencies[0].get("task_key") != SOURCE_TASK_KEY
    ):
        checks.errors.append(f"{source}.depends_on must reference the source task")
    notebook_task = checks.value(task, ("notebook_task",), source)
    if notebook_task is not _MISSING and not isinstance(notebook_task, dict):
        checks.errors.append(f"{source}.notebook_task must be an object")
    if isinstance(task, dict) and (
        "gen_ai_compute_task" in task or "ai_runtime_task" in task
    ):
        checks.errors.append(f"{source} must be a CPU notebook task")


def _validate_control_plane(
    run: dict[str, Any],
    task_output: dict[str, Any],
    *,
    expected_run_id: int,
    checks: Checks,
) -> tuple[Any, Any]:
    checks.equal(run, ("run_id",), expected_run_id, "run JSON")
    principal = _nonempty_string(run, ("creator_user_name",), "run JSON", checks)
    checks.equal(run, ("state", "life_cycle_state"), "TERMINATED", "run JSON")
    checks.equal(run, ("state", "result_state"), "SUCCESS", "run JSON")

    if "run_as_user_name" in run and run["run_as_user_name"] not in (None, ""):
        if principal is not _MISSING:
            checks.equal(run, ("run_as_user_name",), principal, "run JSON")

    tasks = checks.value(run, ("tasks",), "run JSON")
    if not isinstance(tasks, list) or len(tasks) != 2:
        found = len(tasks) if isinstance(tasks, list) else type(tasks).__name__
        checks.errors.append(
            f"run JSON.tasks must contain exactly two tasks; found {found}"
        )
        tasks = []
    source_matches = [
        task
        for task in tasks
        if isinstance(task, dict) and task.get("task_key") == SOURCE_TASK_KEY
    ]
    result_matches = [
        task
        for task in tasks
        if isinstance(task, dict) and task.get("task_key") == RESULT_TASK_KEY
    ]
    run_task = checks.one_item(source_matches, f"run JSON.{SOURCE_TASK_KEY}")
    result_task = checks.one_item(result_matches, f"run JSON.{RESULT_TASK_KEY}")
    task_run_id: Any = _MISSING
    if run_task is not _MISSING:
        task_run_id = _validate_task_run_fields(
            run_task, "run JSON source task", checks
        )
        _validate_source_task(
            run_task,
            source="run JSON source task",
            require_image=True,
            checks=checks,
        )
    if result_task is not _MISSING:
        _validate_result_task(result_task, "run JSON result task", checks)

    mlflow_run_id: Any = _MISSING
    if "ai_runtime_task_output" in task_output:
        checks.errors.append("task-output JSON contains unexpected native evidence")
    if principal is not _MISSING:
        checks.equal(
            task_output,
            ("gen_ai_compute_output", "created_by_email"),
            principal,
            "task-output JSON",
        )
    checks.equal(
        task_output,
        ("gen_ai_compute_output", "gpu_type"),
        GPU_TYPE,
        "task-output JSON",
    )
    checks.equal(
        task_output,
        ("gen_ai_compute_output", "gpus"),
        GPU_COUNT,
        "task-output JSON",
    )
    checks.equal(
        task_output,
        ("gen_ai_compute_output", "run_status"),
        "COMPLETED",
        "task-output JSON",
    )
    mlflow_run_id = _nonempty_string(
        task_output,
        ("gen_ai_compute_output", "run_info", "mlflow_run_id"),
        "task-output JSON",
        checks,
    )
    if mlflow_run_id is not _MISSING and (
        not isinstance(mlflow_run_id, str)
        or not re.fullmatch(r"[0-9a-f]{32}", mlflow_run_id)
    ):
        checks.errors.append("task-output JSON MLflow run ID is invalid")

    if principal is not _MISSING:
        checks.equal(
            task_output,
            ("metadata", "creator_user_name"),
            principal,
            "task-output JSON",
        )
    if task_run_id is not _MISSING:
        checks.equal(
            task_output,
            ("metadata", "run_id"),
            task_run_id,
            "task-output JSON",
        )
    checks.equal(
        task_output,
        ("metadata", "state", "life_cycle_state"),
        "TERMINATED",
        "task-output JSON",
    )
    checks.equal(
        task_output,
        ("metadata", "state", "result_state"),
        "SUCCESS",
        "task-output JSON",
    )

    output_task = checks.one_item(
        checks.value(task_output, ("metadata", "tasks"), "task-output JSON"),
        "task-output JSON.metadata.tasks",
    )
    if output_task is not _MISSING:
        output_task_run_id = _validate_task_run_fields(
            output_task, "task-output JSON metadata task", checks
        )
        if task_run_id is not _MISSING and output_task_run_id is not _MISSING:
            if (
                type(output_task_run_id) is not type(task_run_id)
                or output_task_run_id != task_run_id
            ):
                checks.errors.append("Control-plane task run IDs disagree")
        _validate_source_task(
            output_task,
            source="task-output JSON metadata task",
            require_image=True,
            checks=checks,
        )
        checks.equal(
            output_task,
            ("gen_ai_compute_task", "env_vars", "TEST_BLOCKED_PROBE_URL"),
            BLOCKED_PROBE_URL,
            "task-output JSON metadata task",
        )
        result_dir = checks.value(
            output_task,
            ("gen_ai_compute_task", "env_vars", "TEST_RESULT_DIR"),
            "task-output JSON metadata task",
        )
        if result_dir is not _MISSING:
            try:
                _validated_result_dir(result_dir)
            except EvidenceError as exc:
                checks.errors.append(str(exc))

    return task_run_id, mlflow_run_id


def _recompute_response_validation(
    prompt_id: str, text: str, finish_reason: Any
) -> tuple[dict[str, bool], list[str]]:
    """Recompute response checks from evidence instead of trusting its flags."""
    response_checks: dict[str, bool] = {
        "nonempty": bool(text.strip()),
        "finish_reason_stop": finish_reason == "stop",
        "no_unsafe_control_characters": not UNSAFE_CONTROL_CHARACTERS.search(text),
    }
    if prompt_id == "unity_catalog_governance":
        nonempty_lines = [line.strip() for line in text.splitlines() if line.strip()]
        bullets = [line for line in nonempty_lines if line.startswith("- ")]
        exactly_three_bullets = len(nonempty_lines) == 3 and len(bullets) == 3
        response_checks.update(
            {
                "exactly_three_bullets": exactly_three_bullets,
                "ordered_access_control": exactly_three_bullets
                and "access control" in bullets[0].lower(),
                "ordered_lineage": exactly_three_bullets
                and "lineage" in bullets[1].lower(),
                "ordered_auditing": exactly_three_bullets
                and "audit" in bullets[2].lower(),
            }
        )
    elif prompt_id == "lakebase_and_delta_lake":
        parsed: Any = None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            pass
        exact_keys = {
            "lakebase_workload",
            "delta_lake_workload",
            "together",
        }
        response_checks.update(
            {
                "valid_json_object": isinstance(parsed, dict),
                "exact_json_keys": isinstance(parsed, dict)
                and set(parsed) == exact_keys,
                "all_values_nonempty_strings": isinstance(parsed, dict)
                and all(_is_one_sentence(value) for value in parsed.values()),
                "lakebase_value_mentions_oltp": isinstance(parsed, dict)
                and "oltp" in str(parsed.get("lakebase_workload", "")).lower(),
                "delta_value_mentions_analytics": isinstance(parsed, dict)
                and "analytics" in str(parsed.get("delta_lake_workload", "")).lower(),
            }
        )

    pii_like_categories = sorted(
        name for name, pattern in PII_LIKE_PATTERNS.items() if pattern.search(text)
    )
    return response_checks, pii_like_categories


def _is_one_sentence(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip() or "\n" in value.strip():
        return False
    endings = re.findall(r"[.!?](?:[\"')\]]?)(?:\s|$)", value.strip())
    return len(endings) == 1


def _validate_result(
    result: dict[str, Any],
    *,
    expected_image_url: str,
    expected_canary_url: str,
    expected_mlflow_run_id: Any,
    checks: Checks,
) -> None:
    checks.equal(result, ("stage",), "success", "result JSON")
    checks.equal(
        result, ("source_type",), "standalone_synthetic_prompt_test", "result JSON"
    )
    checks.equal(result, ("model",), MODEL_ID, "result JSON")
    checks.equal(result, ("model_revision_requested",), MODEL_REVISION, "result JSON")
    checks.equal(result, ("model_revision",), MODEL_REVISION, "result JSON")
    checks.equal(result, ("model_delivery",), "pre_staged_offline", "result JSON")
    checks.equal(result, ("model_file_count",), MODEL_FILE_COUNT, "result JSON")
    checks.equal(
        result, ("model_validated_bytes",), MODEL_VALIDATED_BYTES, "result JSON"
    )
    checks.equal(result, ("model_sha256_validated",), True, "result JSON")
    checks.equal(result, ("model_quantization_method",), "fp8", "result JSON")
    checks.equal(result, ("unexpected_model_files",), [], "result JSON")
    checks.equal(result, ("declared_image",), expected_image_url, "result JSON")
    checks.equal(
        result,
        ("declared_image_digest_amd64",),
        IMAGE_DIGEST_AMD64,
        "result JSON",
    )
    checks.equal(result, ("package_versions", "vllm"), VLLM_VERSION, "result JSON")
    checks.equal(result, ("h100_assertion_passed",), True, "result JSON")
    checks.equal(result, ("all_response_checks_passed",), True, "result JSON")
    checks.equal(result, ("all_pii_like_scans_passed",), True, "result JSON")

    result_mlflow_run_id = checks.value(result, ("mlflow_run_id",), "result JSON")
    if result_mlflow_run_id is not _MISSING and (
        not isinstance(result_mlflow_run_id, str) or not result_mlflow_run_id.strip()
    ):
        checks.errors.append("result JSON.mlflow_run_id must be a non-empty string")
    if expected_mlflow_run_id is not _MISSING and result_mlflow_run_id is not _MISSING:
        if (
            type(result_mlflow_run_id) is not type(expected_mlflow_run_id)
            or result_mlflow_run_id != expected_mlflow_run_id
        ):
            checks.errors.append("MLflow run IDs disagree")

    gpu_details = checks.value(result, ("gpu_details",), "result JSON")
    gpu = checks.one_item(gpu_details, "result JSON.gpu_details")
    if gpu is not _MISSING:
        gpu_name = checks.value(gpu, ("name",), "result JSON GPU")
        if gpu_name is not _MISSING and (
            not isinstance(gpu_name, str) or "H100" not in gpu_name
        ):
            checks.errors.append("result JSON GPU.name must identify an H100")

    checks.equal(
        result,
        ("blocked_egress_probe", "url"),
        expected_canary_url,
        "result JSON",
    )
    checks.equal(
        result,
        ("blocked_egress_probe", "unexpectedly_allowed"),
        False,
        "result JSON",
    )
    checks.equal(
        result,
        ("blocked_egress_probe", "dns_block_confirmed"),
        True,
        "result JSON",
    )
    checks.equal(
        result,
        ("blocked_egress_probe", "redirects_disabled"),
        True,
        "result JSON",
    )

    generations = checks.value(result, ("generations",), "result JSON")
    if generations is _MISSING:
        return
    if not isinstance(generations, list):
        checks.errors.append(
            f"result JSON.generations must be a list; found {type(generations).__name__}"
        )
        return
    if len(generations) != 2:
        checks.errors.append(
            f"result JSON.generations must contain exactly two items; found {len(generations)}"
        )

    observed_prompt_ids: list[Any] = []
    for index, generation in enumerate(generations):
        label = f"result JSON generation[{index}]"
        if not isinstance(generation, dict):
            checks.errors.append(f"{label} must be an object")
            continue
        prompt_id = checks.value(generation, ("prompt_id",), label)
        if prompt_id is not _MISSING:
            observed_prompt_ids.append(prompt_id)
        generated_text = checks.value(generation, ("generated_text",), label)
        if generated_text is not _MISSING and (
            not isinstance(generated_text, str) or not generated_text.strip()
        ):
            checks.errors.append(f"{label}.generated_text must be a non-empty string")
        generated_token_count = checks.value(
            generation, ("generated_token_count",), label
        )
        if generated_token_count is not _MISSING and (
            type(generated_token_count) is not int or generated_token_count <= 0
        ):
            checks.errors.append(
                f"{label}.generated_token_count must be a positive integer"
            )
        finish_reason = checks.equal(generation, ("finish_reason",), "stop", label)
        if prompt_id in PROMPT_IDS and isinstance(generated_text, str):
            recomputed_checks, pii_like_categories = _recompute_response_validation(
                prompt_id, generated_text, finish_reason
            )
            failed = sorted(
                name for name, passed in recomputed_checks.items() if not passed
            )
            if failed:
                checks.errors.append(
                    f"{label} generated text failed independently recomputed checks: "
                    f"{failed}"
                )
            if pii_like_categories:
                checks.errors.append(
                    f"{label} generated text matched PII-like categories: "
                    f"{pii_like_categories}"
                )
            checks.equal(
                generation,
                ("validation", "checks"),
                recomputed_checks,
                label,
            )
            checks.equal(
                generation,
                ("validation", "all_checks_passed"),
                all(recomputed_checks.values()),
                label,
            )
            checks.equal(
                generation,
                ("validation", "pii_like_categories"),
                pii_like_categories,
                label,
            )
            checks.equal(
                generation,
                ("validation", "pii_like_scan_passed"),
                not pii_like_categories,
                label,
            )

    if observed_prompt_ids != PROMPT_IDS:
        checks.errors.append("result JSON prompt IDs failed their required value check")


def validate_evidence(
    run: dict[str, Any],
    task_output: dict[str, Any],
    result: dict[str, Any],
    *,
    expected_run_id: int,
) -> tuple[list[str], dict[str, Any]]:
    checks = Checks()
    _, mlflow_run_id = _validate_control_plane(
        run,
        task_output,
        expected_run_id=expected_run_id,
        checks=checks,
    )
    _validate_result(
        result,
        expected_image_url=IMAGE,
        expected_canary_url=BLOCKED_PROBE_URL,
        expected_mlflow_run_id=mlflow_run_id,
        checks=checks,
    )
    summary = {
        "status": "PASS" if not checks.errors else "FAIL",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_task": SOURCE_TASK_KEY,
        "source_compute": GPU_TYPE,
        "result_task": f"{RESULT_TASK_KEY} (CPU)",
        "generation_count": len(result.get("generations", []))
        if isinstance(result.get("generations"), list)
        else None,
    }
    return checks.errors, summary


def _positive_run_id(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("run ID must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("run ID must be positive")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate one same-parent AIR H100 + result-task run without mutating "
            "workspace state or manually browsing its result Volume."
        )
    )
    parser.add_argument("--receipt", type=pathlib.Path)
    parser.add_argument("--run-id", type=_positive_run_id)
    parser.add_argument(
        "--profile",
        help=(
            "Databricks CLI profile for read-only Jobs and UC Volume evidence "
            "retrieval."
        ),
    )
    parser.add_argument(
        "--run-json",
        type=pathlib.Path,
        help="Saved raw response from the Jobs runs/get API.",
    )
    parser.add_argument(
        "--task-output-json",
        type=pathlib.Path,
        help="Saved raw response from the Jobs runs/get-output API for the task.",
    )
    parser.add_argument(
        "--result-json",
        type=pathlib.Path,
        help="Saved durable result JSON for offline review.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    saved_mode = any(
        value is not None
        for value in (args.run_json, args.task_output_json, args.result_json)
    )
    if saved_mode:
        if any(
            value is None
            for value in (args.run_json, args.task_output_json, args.result_json)
        ):
            parser.error(
                "--run-json, --task-output-json, and --result-json must be supplied "
                "together"
            )
        if args.profile is not None:
            parser.error("--profile cannot be combined with saved JSON evidence")
        if args.receipt is not None:
            parser.error("--receipt cannot be combined with saved JSON evidence")
        if args.run_id is None:
            parser.error("--run-id is required with saved JSON evidence")
        run_id = args.run_id
    else:
        if args.profile is None:
            parser.error("--profile is required for live validation")
        if (args.receipt is None) == (args.run_id is None):
            parser.error("supply exactly one of --receipt or --run-id")
        try:
            run_id = (
                _receipt_run_id(args.receipt)
                if args.receipt is not None
                else args.run_id
            )
        except EvidenceError as exc:
            print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
            return 1
        assert run_id is not None

    try:
        if saved_mode:
            run = _load_json_file(args.run_json, "run JSON")
            task_output = _load_json_file(args.task_output_json, "task-output JSON")
            result = _load_json_file(args.result_json, "result JSON")
        else:
            run = _run_databricks_json(
                [
                    "api",
                    "get",
                    f"/api/2.2/jobs/runs/get?run_id={run_id}",
                    "--profile",
                    args.profile,
                    "--output",
                    "json",
                ],
                "run JSON",
            )
            task_run_id = _extract_source_task_run_id(run)
            task_output = _run_databricks_json(
                [
                    "api",
                    "get",
                    f"/api/2.2/jobs/runs/get-output?run_id={task_run_id}",
                    "--profile",
                    args.profile,
                    "--output",
                    "json",
                ],
                "task-output JSON",
            )
            result_path = _derive_result_path(task_output)
            result = _load_json_text(
                _run_databricks_text(
                    [
                        "fs",
                        "cat",
                        f"dbfs:{result_path}",
                        "--profile",
                        args.profile,
                    ],
                    "durable result",
                ),
                "durable result",
            )
    except EvidenceError as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1

    errors, summary = validate_evidence(
        run,
        task_output,
        result,
        expected_run_id=run_id,
    )
    if errors:
        print("VALIDATION FAILED", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
