# Databricks notebook source
"""Render verified AIR evidence in a dependent task of the same Jobs run."""

from __future__ import annotations

import html
import json
import pathlib
import re
import time
from dataclasses import dataclass
from typing import Any, Callable


MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct-FP8"
MODEL_REVISION = "4bf2c2f39c37c0fede78bede4056e1f18cdf8109"
MODEL_FILE_COUNT = 18
MODEL_VALIDATED_BYTES = 35_532_290_088
GPU_TYPE = "GPU_1xH100"
GPU_COUNT = 1
IMAGE = "vllm/vllm-openai:v0.25.0"
IMAGE_DIGEST_AMD64 = (
    "sha256:e1c1ff1af9a15921bfa11d1d95047258c1797392cdbfa296e7639da446b23f97"
)
VLLM_VERSION = "0.25.0"
BLOCKED_PROBE_URL = "https://example.com"
PROMPT_TEXTS = {
    "unity_catalog_governance": (
        "Respond with exactly three Markdown bullet points explaining how Unity Catalog "
        "helps govern data and AI assets on Databricks. The bullets must cover, in order: "
        "access control, lineage, and auditing. Do not mention any person, organization, "
        "workspace, or real dataset."
    ),
    "lakebase_and_delta_lake": (
        "Respond only with a valid JSON object containing exactly these string keys: "
        "lakebase_workload, delta_lake_workload, and together. In one sentence per value, "
        "explain when a generic application should use Databricks Lakebase, when it should "
        "use Delta Lake, and how they can work together. Include OLTP in "
        "lakebase_workload and analytics in delta_lake_workload. Do not use real names, "
        "organizations, identifiers, or datasets."
    ),
}
PROMPT_IDS = list(PROMPT_TEXTS)
RESULT_SUFFIX = "_qwen3vl_32b_databricks_result.json"
MAX_RESULT_BYTES = 5_000_000
ALLOW_RESULT_TASK_REPAIR = False

PII_LIKE_PATTERNS = {
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "url": re.compile(r"\bhttps?://\S+", re.I),
    "uuid": re.compile(
        r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
        r"[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
        re.I,
    ),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}
UNSAFE_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_MISSING = object()


class ViewerValidationError(RuntimeError):
    """Raised when the viewer cannot establish the complete evidence chain."""


@dataclass(frozen=True)
class SourceEvidence:
    result_path: pathlib.PurePosixPath
    mlflow_run_id: str
    duration_ms: int


@dataclass(frozen=True)
class ViewerReport:
    duration_ms: int
    gpu_name: str
    governance_prompt: str
    governance_bullets: tuple[str, str, str]
    lakebase_prompt: str
    lakebase_answer: str
    delta_lake_answer: str
    together_answer: str


def _path_text(path: tuple[str | int, ...]) -> str:
    rendered = ""
    for component in path:
        if isinstance(component, int):
            rendered += f"[{component}]"
        else:
            rendered += ("." if rendered else "") + component
    return rendered


def _value(
    document: Any,
    path: tuple[str | int, ...],
    source: str,
) -> Any:
    current = document
    for component in path:
        if isinstance(component, int):
            if not isinstance(current, list) or not 0 <= component < len(current):
                raise ViewerValidationError(
                    f"{source} is missing required field {_path_text(path)}"
                )
            current = current[component]
        else:
            if not isinstance(current, dict) or component not in current:
                raise ViewerValidationError(
                    f"{source} is missing required field {_path_text(path)}"
                )
            current = current[component]
    return current


def _equal(
    document: Any,
    path: tuple[str | int, ...],
    expected: Any,
    source: str,
) -> Any:
    actual = _value(document, path, source)
    if type(actual) is not type(expected) or actual != expected:
        raise ViewerValidationError(
            f"{source}.{_path_text(path)} failed its required value check"
        )
    return actual


def _one_item(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], dict):
        raise ViewerValidationError(f"{label} must contain exactly one object")
    return value[0]


def _positive_run_id(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ViewerValidationError(f"{label} must be a positive integer")
    return value


def parse_run_id(value: str, label: str) -> int:
    if not re.fullmatch(r"[1-9][0-9]*", value.strip()):
        raise ViewerValidationError(f"{label} must be a positive integer")
    return int(value)


def _validated_result_dir(value: Any) -> pathlib.PurePosixPath:
    if not isinstance(value, str) or not value.startswith("/Volumes/"):
        raise ViewerValidationError(
            "The source task result directory is not a UC Volume"
        )
    if "\\" in value or "\x00" in value or any(ord(char) < 32 for char in value):
        raise ViewerValidationError("The source task result directory is malformed")
    pieces = value.split("/")
    if len(pieces) < 5 or pieces[:2] != ["", "Volumes"]:
        raise ViewerValidationError("The source task result directory is malformed")
    if any(piece in {"", ".", ".."} for piece in pieces[2:]):
        raise ViewerValidationError("The source task result directory is malformed")
    return pathlib.PurePosixPath(value)


def _duration_ms(task: dict[str, Any]) -> int:
    start_time = task.get("start_time")
    end_time = task.get("end_time")
    if type(start_time) is int and type(end_time) is int and end_time >= start_time:
        return end_time - start_time
    run_duration = task.get("run_duration")
    if type(run_duration) is int and run_duration >= 0:
        return run_duration
    execution_duration = task.get("execution_duration")
    setup_duration = task.get("setup_duration")
    if type(execution_duration) is int and execution_duration >= 0:
        if type(setup_duration) is int and setup_duration >= 0:
            return execution_duration + setup_duration
        return execution_duration
    raise ViewerValidationError("The source H100 task has no valid duration")


def _legacy_source_task(
    task: Any,
    source: str,
    expected_run_id: int,
    *,
    require_image_and_result_dir: bool,
) -> pathlib.PurePosixPath | None:
    if not isinstance(task, dict):
        raise ViewerValidationError(f"{source} must be an object")
    _equal(task, ("task_key",), "run_qwen_on_h100", source)
    _equal(task, ("run_id",), expected_run_id, source)
    _equal(task, ("attempt_number",), 0, source)
    _equal(task, ("state", "life_cycle_state"), "TERMINATED", source)
    _equal(task, ("state", "result_state"), "SUCCESS", source)
    if "ai_runtime_task" in task:
        raise ViewerValidationError(f"{source} contains an unexpected native AIR task")
    _equal(
        task,
        ("gen_ai_compute_task", "compute", "gpu_type"),
        GPU_TYPE,
        source,
    )
    _equal(
        task,
        ("gen_ai_compute_task", "compute", "num_gpus"),
        GPU_COUNT,
        source,
    )
    if not require_image_and_result_dir:
        return None
    _equal(
        task,
        ("gen_ai_compute_task", "docker_image_url"),
        IMAGE,
        source,
    )
    _equal(
        task,
        ("gen_ai_compute_task", "env_vars", "TEST_BLOCKED_PROBE_URL"),
        BLOCKED_PROBE_URL,
        source,
    )
    return _validated_result_dir(
        _value(
            task,
            ("gen_ai_compute_task", "env_vars", "TEST_RESULT_DIR"),
            source,
        )
    )


def _validate_result_task_shape(task: Any, source: str) -> str:
    if not isinstance(task, dict):
        raise ViewerValidationError(f"{source} must be an object")
    _equal(task, ("task_key",), "show_verified_result", source)
    if "notebook_task" not in task or "ai_runtime_task" in task:
        raise ViewerValidationError(f"{source} is not a CPU notebook task")
    dependencies = _value(task, ("depends_on",), source)
    if (
        not isinstance(dependencies, list)
        or len(dependencies) != 1
        or not isinstance(dependencies[0], dict)
        or dependencies[0].get("task_key") != "run_qwen_on_h100"
    ):
        raise ViewerValidationError(f"{source} dependency is invalid")
    notebook_path = _value(task, ("notebook_task", "notebook_path"), source)
    if (
        not isinstance(notebook_path, str)
        or not notebook_path.startswith("/Workspace/")
        or any(part in {"", ".", ".."} for part in notebook_path.split("/")[2:])
    ):
        raise ViewerValidationError(f"{source} notebook path is invalid")
    return notebook_path


def _select_result_task(
    tasks: list[Any], *, allow_result_task_repair: bool
) -> dict[str, Any]:
    viewer_matches = [
        task
        for task in tasks
        if isinstance(task, dict) and task.get("task_key") == "show_verified_result"
    ]
    if not allow_result_task_repair:
        if len(tasks) != 2:
            raise ViewerValidationError("The parent run must contain exactly two tasks")
        viewer_task = _one_item(viewer_matches, "result task")
        _validate_result_task_shape(viewer_task, "result task")
        return viewer_task

    if len(tasks) != 3 or len(viewer_matches) != 2:
        raise ViewerValidationError(
            "The CPU-only repair must contain one source and two result attempts"
        )
    if (
        sum(
            isinstance(task, dict) and task.get("task_key") == "run_qwen_on_h100"
            for task in tasks
        )
        != 1
    ):
        raise ViewerValidationError("The CPU-only repair source task is ambiguous")
    if any(
        not isinstance(task, dict)
        or task.get("task_key") not in {"run_qwen_on_h100", "show_verified_result"}
        for task in tasks
    ):
        raise ViewerValidationError("The CPU-only repair contains an unexpected task")

    previous = _one_item(
        [task for task in viewer_matches if task.get("attempt_number") == 0],
        "previous result attempt",
    )
    current = _one_item(
        [task for task in viewer_matches if task.get("attempt_number") == 1],
        "active result repair attempt",
    )
    previous_path = _validate_result_task_shape(previous, "previous result attempt")
    current_path = _validate_result_task_shape(current, "active result repair attempt")
    if previous_path != current_path:
        raise ViewerValidationError("The result repair changed the notebook path")
    _equal(
        previous,
        ("state", "life_cycle_state"),
        "TERMINATED",
        "previous result attempt",
    )
    _equal(
        previous,
        ("state", "result_state"),
        "SUCCESS",
        "previous result attempt",
    )
    _equal(
        current,
        ("state", "life_cycle_state"),
        "RUNNING",
        "active result repair attempt",
    )
    if current.get("state", {}).get("result_state") not in (None, ""):
        raise ViewerValidationError("The active result repair has a result state")
    return current


def validate_source_evidence(
    run: dict[str, Any],
    task_output: dict[str, Any],
    *,
    parent_run_id: int,
    source_task_run_id: int,
    allow_result_task_repair: bool = ALLOW_RESULT_TASK_REPAIR,
) -> SourceEvidence:
    _equal(run, ("run_id",), parent_run_id, "parent run")
    parent_state = _value(run, ("state", "life_cycle_state"), "parent run")
    if parent_state not in {"RUNNING", "TERMINATING"}:
        raise ViewerValidationError(
            "The parent run must still be active while the result task executes"
        )
    if run.get("state", {}).get("result_state") not in (None, ""):
        raise ViewerValidationError(
            "The active parent run has an unexpected result state"
        )

    principal = _value(run, ("creator_user_name",), "parent run")
    if not isinstance(principal, str) or not principal:
        raise ViewerValidationError("The parent run principal is invalid")
    if run.get("run_as_user_name") not in (None, "", principal):
        raise ViewerValidationError(
            "The parent run creator and run-as principal disagree"
        )

    tasks = _value(run, ("tasks",), "parent run")
    if not isinstance(tasks, list):
        raise ViewerValidationError("The parent run tasks are malformed")
    matches = [
        task
        for task in tasks
        if isinstance(task, dict) and task.get("run_id") == source_task_run_id
    ]
    source_task = _one_item(matches, "matching source H100 task")
    _legacy_source_task(
        source_task,
        "source H100 task",
        source_task_run_id,
        require_image_and_result_dir=False,
    )

    _select_result_task(
        tasks,
        allow_result_task_repair=allow_result_task_repair,
    )

    if "ai_runtime_task_output" in task_output:
        raise ViewerValidationError(
            "The source output contains unexpected native evidence"
        )
    _equal(
        task_output,
        ("gen_ai_compute_output", "created_by_email"),
        principal,
        "source task output",
    )
    _equal(
        task_output,
        ("gen_ai_compute_output", "gpu_type"),
        GPU_TYPE,
        "source task output",
    )
    _equal(
        task_output,
        ("gen_ai_compute_output", "gpus"),
        GPU_COUNT,
        "source task output",
    )
    _equal(
        task_output,
        ("gen_ai_compute_output", "run_status"),
        "COMPLETED",
        "source task output",
    )
    mlflow_run_id = _value(
        task_output,
        ("gen_ai_compute_output", "run_info", "mlflow_run_id"),
        "source task output",
    )
    if not isinstance(mlflow_run_id, str) or not re.fullmatch(
        r"[0-9a-f]{32}", mlflow_run_id
    ):
        raise ViewerValidationError("The source task MLflow run ID is invalid")

    _equal(
        task_output,
        ("metadata", "creator_user_name"),
        principal,
        "source task output",
    )
    _equal(
        task_output,
        ("metadata", "state", "life_cycle_state"),
        "TERMINATED",
        "source task output",
    )
    _equal(
        task_output,
        ("metadata", "state", "result_state"),
        "SUCCESS",
        "source task output",
    )

    metadata_task = _one_item(
        _value(task_output, ("metadata", "tasks"), "source task output"),
        "source task output.metadata.tasks",
    )
    validated_dir = _legacy_source_task(
        metadata_task,
        "source output task",
        source_task_run_id,
        require_image_and_result_dir=True,
    )
    if validated_dir is None:
        raise ViewerValidationError("The authoritative result directory is missing")
    result_path = validated_dir / f"{mlflow_run_id}{RESULT_SUFFIX}"
    if result_path.parent != validated_dir:
        raise ViewerValidationError("The derived result path escaped its UC directory")

    return SourceEvidence(
        result_path=result_path,
        mlflow_run_id=mlflow_run_id,
        duration_ms=_duration_ms(source_task),
    )


def load_result(path: pathlib.PurePosixPath) -> dict[str, Any]:
    local_path = pathlib.Path(str(path))
    try:
        size = local_path.stat().st_size
        if not 0 < size <= MAX_RESULT_BYTES:
            raise ViewerValidationError("The durable result has an invalid size")
        with local_path.open("r", encoding="utf-8") as stream:
            result = json.load(stream)
    except ViewerValidationError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ViewerValidationError(
            "The durable result could not be read as JSON"
        ) from None
    if not isinstance(result, dict):
        raise ViewerValidationError("The durable result must be a JSON object")
    return result


def _is_one_sentence(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip() or "\n" in value.strip():
        return False
    endings = re.findall(r"[.!?](?:[\"')\]]?)(?:\s|$)", value.strip())
    return len(endings) == 1


def _response_checks(
    prompt_id: str, text: str, finish_reason: Any
) -> tuple[dict[str, bool], list[str]]:
    checks: dict[str, bool] = {
        "nonempty": bool(text.strip()),
        "finish_reason_stop": finish_reason == "stop",
        "no_unsafe_control_characters": not UNSAFE_CONTROL_CHARACTERS.search(text),
    }
    if prompt_id == "unity_catalog_governance":
        nonempty_lines = [line.strip() for line in text.splitlines() if line.strip()]
        bullets = [line for line in nonempty_lines if line.startswith("- ")]
        exactly_three_bullets = len(nonempty_lines) == 3 and len(bullets) == 3
        checks.update(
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
        exact_keys = {"lakebase_workload", "delta_lake_workload", "together"}
        checks.update(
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
    else:
        raise ViewerValidationError("The durable result contains an unknown prompt")

    pii_like_categories = sorted(
        label for label, pattern in PII_LIKE_PATTERNS.items() if pattern.search(text)
    )
    return checks, pii_like_categories


def validate_result(result: dict[str, Any], evidence: SourceEvidence) -> ViewerReport:
    _equal(result, ("stage",), "success", "durable result")
    _equal(
        result,
        ("source_type",),
        "standalone_synthetic_prompt_test",
        "durable result",
    )
    _equal(result, ("model",), MODEL_ID, "durable result")
    _equal(
        result,
        ("model_revision_requested",),
        MODEL_REVISION,
        "durable result",
    )
    _equal(result, ("model_revision",), MODEL_REVISION, "durable result")
    _equal(result, ("model_delivery",), "pre_staged_offline", "durable result")
    _equal(result, ("model_file_count",), MODEL_FILE_COUNT, "durable result")
    _equal(
        result,
        ("model_validated_bytes",),
        MODEL_VALIDATED_BYTES,
        "durable result",
    )
    _equal(result, ("model_sha256_validated",), True, "durable result")
    _equal(result, ("model_quantization_method",), "fp8", "durable result")
    _equal(result, ("unexpected_model_files",), [], "durable result")
    _equal(result, ("declared_image",), IMAGE, "durable result")
    _equal(
        result,
        ("declared_image_digest_amd64",),
        IMAGE_DIGEST_AMD64,
        "durable result",
    )
    _equal(
        result,
        ("package_versions", "vllm"),
        VLLM_VERSION,
        "durable result",
    )
    _equal(result, ("h100_assertion_passed",), True, "durable result")
    _equal(result, ("all_response_checks_passed",), True, "durable result")
    _equal(result, ("all_pii_like_scans_passed",), True, "durable result")
    _equal(
        result,
        ("mlflow_run_id",),
        evidence.mlflow_run_id,
        "durable result",
    )

    gpu = _one_item(
        _value(result, ("gpu_details",), "durable result"),
        "durable result.gpu_details",
    )
    gpu_name = _value(gpu, ("name",), "durable result GPU")
    if (
        not isinstance(gpu_name, str)
        or "H100" not in gpu_name
        or len(gpu_name) > 100
        or any(ord(char) < 32 for char in gpu_name)
    ):
        raise ViewerValidationError("The durable result GPU identity is invalid")

    _equal(
        result,
        ("blocked_egress_probe", "url"),
        BLOCKED_PROBE_URL,
        "durable result",
    )
    _equal(
        result,
        ("blocked_egress_probe", "unexpectedly_allowed"),
        False,
        "durable result",
    )
    _equal(
        result,
        ("blocked_egress_probe", "dns_block_confirmed"),
        True,
        "durable result",
    )
    _equal(
        result,
        ("blocked_egress_probe", "redirects_disabled"),
        True,
        "durable result",
    )

    generations = _value(result, ("generations",), "durable result")
    if not isinstance(generations, list) or len(generations) != 2:
        raise ViewerValidationError("The durable result must contain two generations")

    prompts: dict[str, str] = {}
    texts: dict[str, str] = {}
    for index, expected_prompt_id in enumerate(PROMPT_IDS):
        generation = generations[index]
        if not isinstance(generation, dict):
            raise ViewerValidationError("A durable result generation is malformed")
        _equal(
            generation,
            ("prompt_id",),
            expected_prompt_id,
            f"generation {index + 1}",
        )
        prompt = _equal(
            generation,
            ("source_prompt",),
            PROMPT_TEXTS[expected_prompt_id],
            f"generation {index + 1}",
        )
        text = _value(generation, ("generated_text",), f"generation {index + 1}")
        if not isinstance(text, str) or not text.strip() or len(text) > 20_000:
            raise ViewerValidationError("A durable result generation has invalid text")
        token_count = _value(
            generation, ("generated_token_count",), f"generation {index + 1}"
        )
        if type(token_count) is not int or token_count <= 0:
            raise ViewerValidationError("A generation token count is invalid")
        finish_reason = _equal(
            generation,
            ("finish_reason",),
            "stop",
            f"generation {index + 1}",
        )
        recomputed, pii_like_categories = _response_checks(
            expected_prompt_id, text, finish_reason
        )
        if not all(recomputed.values()) or pii_like_categories:
            raise ViewerValidationError(
                "Generated text failed independent format or PII-like checks"
            )
        _equal(
            generation,
            ("validation", "checks"),
            recomputed,
            f"generation {index + 1}",
        )
        _equal(
            generation,
            ("validation", "all_checks_passed"),
            True,
            f"generation {index + 1}",
        )
        _equal(
            generation,
            ("validation", "pii_like_categories"),
            [],
            f"generation {index + 1}",
        )
        _equal(
            generation,
            ("validation", "pii_like_scan_passed"),
            True,
            f"generation {index + 1}",
        )
        prompts[expected_prompt_id] = prompt
        texts[expected_prompt_id] = text.strip()

    governance_lines = tuple(
        re.sub(r"\*\*([^*\r\n]+)\*\*", r"\1", line.strip()[2:])
        for line in texts["unity_catalog_governance"].splitlines()
        if line.strip()
    )
    if len(governance_lines) != 3:
        raise ViewerValidationError("The governance answer is malformed")

    lakebase = json.loads(texts["lakebase_and_delta_lake"])
    return ViewerReport(
        duration_ms=evidence.duration_ms,
        gpu_name=gpu_name,
        governance_prompt=prompts["unity_catalog_governance"],
        governance_bullets=(
            governance_lines[0],
            governance_lines[1],
            governance_lines[2],
        ),
        lakebase_prompt=prompts["lakebase_and_delta_lake"],
        lakebase_answer=lakebase["lakebase_workload"],
        delta_lake_answer=lakebase["delta_lake_workload"],
        together_answer=lakebase["together"],
    )


def _format_duration(duration_ms: int) -> str:
    total_seconds = round(duration_ms / 1000)
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def build_html(report: ViewerReport) -> str:
    escape = html.escape

    def bullet_html(item: str) -> str:
        label, separator, body = item.partition(":")
        if separator and label and body:
            return f"<li><b>{escape(label)}:</b>{escape(body)}</li>"
        return f"<li>{escape(item)}</li>"

    def prompt_html(number: int, title: str, prompt: str) -> str:
        return f"""
        <div style="margin-top:24px;font-size:21px;font-weight:800">
          Question {number} · {escape(title)}
        </div>
        <div style="margin-top:8px;border-left:4px solid #2563eb;
                    border-radius:8px;background:#eff6ff;padding:12px 14px;
                    line-height:1.45">
          <div style="color:#1d4ed8;font-size:11px;letter-spacing:.08em;
                      text-transform:uppercase;font-weight:800;margin-bottom:5px">
            Actual prompt sent to Qwen
          </div>
          {escape(prompt)}
        </div>
        """

    bullet_items = "".join(bullet_html(item) for item in report.governance_bullets)
    governance_prompt = prompt_html(
        1, "Unity Catalog governance", report.governance_prompt
    )
    lakebase_prompt = prompt_html(2, "Lakebase and Delta Lake", report.lakebase_prompt)
    return f"""
<div style="font-family:Inter,Arial,sans-serif;max-width:1120px;margin:0 auto;
            color:#111827;background:#fff;padding:8px 4px 32px">
  <div style="border:1px solid #e5e7eb;border-radius:18px;overflow:hidden;
              box-shadow:0 10px 28px rgba(17,24,39,.08)">
    <div style="background:#111827;color:white;padding:28px 32px">
      <div style="font-size:13px;letter-spacing:.12em;text-transform:uppercase;
                  color:#fca5a5;font-weight:800">Verified AIR result · same parent job</div>
      <div style="font-size:34px;line-height:1.12;font-weight:800;margin-top:8px">
        Qwen3-VL 32B on one H100
      </div>
      <div style="display:inline-block;margin-top:16px;padding:7px 12px;
                  border-radius:999px;background:#166534;color:#dcfce7;
                  font-weight:800">SOURCE H100 VERIFICATION: PASS</div>
      <div style="margin-top:10px;color:#d1d5db;font-size:13px;font-weight:700">
        VIEWING: show_verified_result · dependent CPU task
      </div>
    </div>
    <div style="padding:26px 32px">
      <div style="border:1px solid #fdba74;background:#fff7ed;border-radius:12px;
                  padding:14px 16px;line-height:1.45">
        <b>Result task (CPU) in this same job.</b> Its own Succeeded badge and
        duration describe result rendering, not inference. Every <b>SOURCE H100</b>
        fact below is verified from the completed upstream AIR task and its durable
        result. The pinned AIR CLI 0.1.0 leaves the source task's Output pane blank, so this
        dependent task presents the result without a second job or manual JSON hunt.
      </div>

      <section id="source-h100-task-summary" style="scroll-margin-top:16px">
        <div style="margin-top:26px;font-size:13px;letter-spacing:.1em;
                    text-transform:uppercase;color:#6b7280;font-weight:800">
          1 · Source H100 task summary
        </div>
        <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));
                    gap:14px;margin-top:10px">
          <div style="background:#f9fafb;border-radius:12px;padding:16px">
            <div style="color:#6b7280;font-size:12px;font-weight:800;
                        text-transform:uppercase">Source H100 task status</div>
            <div style="font-size:23px;font-weight:800;margin-top:5px;color:#166534">
              Succeeded
            </div>
          </div>
          <div style="background:#fff7ed;border-radius:12px;padding:16px">
            <div style="color:#9a3412;font-size:12px;font-weight:800;
                        text-transform:uppercase">Source H100 task compute</div>
            <div style="font-size:23px;font-weight:800;margin-top:5px">GPU_1xH100</div>
            <div style="color:#6b7280;margin-top:3px">{escape(report.gpu_name)}</div>
          </div>
          <div style="background:#f9fafb;border-radius:12px;padding:16px">
            <div style="color:#6b7280;font-size:12px;font-weight:800;
                        text-transform:uppercase">Source H100 task duration</div>
            <div style="font-size:23px;font-weight:800;margin-top:5px">
              {escape(_format_duration(report.duration_ms))}
            </div>
          </div>
        </div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;
                    margin-top:14px">
          <div style="border:1px solid #e5e7eb;border-radius:12px;padding:16px">
            <div style="color:#6b7280;font-size:12px;font-weight:800;
                        text-transform:uppercase">Model</div>
            <div style="font-weight:750;margin-top:5px">{escape(MODEL_ID)}</div>
          </div>
          <div style="border:1px solid #e5e7eb;border-radius:12px;padding:16px">
            <div style="color:#6b7280;font-size:12px;font-weight:800;
                        text-transform:uppercase">Custom image</div>
            <div style="font-weight:750;margin-top:5px">{escape(IMAGE)}</div>
          </div>
        </div>
      </section>

      <section id="durable-result" style="scroll-margin-top:16px">
        <div style="margin-top:30px;font-size:13px;letter-spacing:.1em;
                    text-transform:uppercase;color:#6b7280;font-weight:800">
          2 · Durable result
        </div>
        <div style="margin-top:10px;border-left:4px solid #16a34a;
                    background:#f0fdf4;padding:13px 15px;font-weight:700">
          ✓ Public DNS canary blocked · model hashes validated · response checks passed
        </div>

        {governance_prompt}
        <div style="margin-top:14px;font-size:18px;font-weight:800">Generated answer 1</div>
        <ul style="line-height:1.6;margin-top:10px;padding-left:25px">{bullet_items}</ul>

        {lakebase_prompt}
        <div style="margin-top:14px;font-size:18px;font-weight:800">Generated answer 2</div>
        <div style="margin-top:10px;display:grid;gap:9px">
          <div style="background:#f9fafb;border-radius:10px;padding:13px 15px">
            <b>Lakebase:</b> {escape(report.lakebase_answer)}
          </div>
          <div style="background:#f9fafb;border-radius:10px;padding:13px 15px">
            <b>Delta Lake:</b> {escape(report.delta_lake_answer)}
          </div>
          <div style="background:#f9fafb;border-radius:10px;padding:13px 15px">
            <b>Together:</b> {escape(report.together_answer)}
          </div>
        </div>
      </section>

      <section id="source-h100-verification" style="scroll-margin-top:16px">
        <div style="margin-top:30px;font-size:13px;letter-spacing:.1em;
                    text-transform:uppercase;color:#6b7280;font-weight:800">
          3 · Source H100 verification
        </div>
        <div style="font-size:26px;font-weight:850;color:#166534;margin-top:8px">PASS</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:9px;
                    margin-top:10px">
          <div style="background:#f9fafb;border-radius:10px;padding:12px 14px">
            <b>Jobs state:</b> TERMINATED / SUCCESS
          </div>
          <div style="background:#f9fafb;border-radius:10px;padding:12px 14px">
            <b>Jobs compute:</b> GPU_1xH100 × 1
          </div>
          <div style="background:#f9fafb;border-radius:10px;padding:12px 14px">
            <b>Task output ↔ result:</b> MLflow binding MATCH
          </div>
          <div style="background:#f9fafb;border-radius:10px;padding:12px 14px">
            <b>Generations:</b> 2
          </div>
          <div style="background:#f9fafb;border-radius:10px;padding:12px 14px">
            <b>Model revision:</b> MATCH
          </div>
          <div style="background:#f9fafb;border-radius:10px;padding:12px 14px">
            <b>Raw private JSON:</b> NOT DISPLAYED
          </div>
        </div>
      </section>

      <div style="margin-top:24px;border-top:1px solid #e5e7eb;padding-top:14px;
                  color:#6b7280;font-size:13px;line-height:1.45">
        This CPU task rendered verified evidence from the completed upstream H100
        task in this same job; it did not run the model. Generated text passed
        structural and limited PII-like checks and still requires human factual
        review before publishing.
      </div>
    </div>
  </div>
</div>
""".strip()


def _api_get(
    client: Any, path: str, query: dict[str, int], label: str
) -> dict[str, Any]:
    # Keep this as a raw API call. The generated Jobs SDK model can discard AIR
    # 0.1.0 preview fields such as gen_ai_compute_output and metadata task env_vars,
    # which are required to bind the displayed result to the source H100 task.
    try:
        payload = client.api_client.do("GET", path, query=query)
    except Exception:
        raise ViewerValidationError(
            f"Unable to read {label} from the Jobs API"
        ) from None
    if not isinstance(payload, dict):
        raise ViewerValidationError(f"The Jobs API returned an invalid {label}")
    return payload


def _load_source_evidence_with_retry(
    client: Any,
    run: dict[str, Any],
    *,
    parent_run_id: int,
    source_task_run_id: int,
    attempts: int = 13,
    delay_seconds: float = 5,
    sleeper: Callable[[float], None] = time.sleep,
) -> SourceEvidence:
    for attempt in range(attempts):
        try:
            task_output = _api_get(
                client,
                "/api/2.2/jobs/runs/get-output",
                {"run_id": source_task_run_id},
                "source task output",
            )
            return validate_source_evidence(
                run,
                task_output,
                parent_run_id=parent_run_id,
                source_task_run_id=source_task_run_id,
            )
        except ViewerValidationError:
            if attempt == attempts - 1:
                raise ViewerValidationError(
                    "Complete source task evidence was not available after "
                    "bounded retries"
                ) from None
            sleeper(delay_seconds)
    raise AssertionError("unreachable")


def _load_result_with_retry(
    path: pathlib.PurePosixPath,
    *,
    attempts: int = 13,
    delay_seconds: float = 5,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    for attempt in range(attempts):
        try:
            return load_result(path)
        except ViewerValidationError:
            if attempt == attempts - 1:
                raise ViewerValidationError(
                    "The durable result was not available after bounded retries"
                ) from None
            sleeper(delay_seconds)
    raise AssertionError("unreachable")


def run_notebook(
    dbutils: Any,
    display_html: Callable[[str], None],
    workspace_client_factory: Callable[[], Any],
) -> None:
    dbutils.widgets.text("parent_run_id", "", "Parent Jobs run ID")
    dbutils.widgets.text("source_task_run_id", "", "Source H100 task run ID")
    parent_run_id = parse_run_id(dbutils.widgets.get("parent_run_id"), "parent_run_id")
    source_task_run_id = parse_run_id(
        dbutils.widgets.get("source_task_run_id"), "source_task_run_id"
    )
    client = workspace_client_factory()
    run = _api_get(
        client,
        "/api/2.2/jobs/runs/get",
        {"run_id": parent_run_id},
        "parent run",
    )
    evidence = _load_source_evidence_with_retry(
        client,
        run,
        parent_run_id=parent_run_id,
        source_task_run_id=source_task_run_id,
    )
    report = validate_result(_load_result_with_retry(evidence.result_path), evidence)
    display_html(build_html(report))
    # Do not call dbutils.notebook.exit() after displayHTML. Databricks stores the
    # exit value as the command's final result and replaces the rendered HTML in
    # the Jobs Output tab. Normal notebook completion preserves the proof card
    # and both generated answers while the task state still records SUCCESS.


if __name__ == "__main__":
    from databricks.sdk import WorkspaceClient

    run_notebook(
        globals()["dbutils"],
        globals()["displayHTML"],
        WorkspaceClient,
    )
