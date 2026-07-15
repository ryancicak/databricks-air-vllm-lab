#!/usr/bin/env python3
"""Submit AIR plus its dependent, human-readable result task in one Jobs run."""

from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.metadata
import json
import os
import pathlib
import re
import shlex
import shutil
import stat
import sys
import traceback
import urllib.parse
from typing import Any, Callable


SUPPORTED_AIR_VERSION = "0.1.0"
GPU_TYPE = "GPU_1xH100"
GPU_COUNT = 1
IMAGE = "vllm/vllm-openai:v0.25.0"
SOURCE_TASK_KEY = "run_qwen_on_h100"
RESULT_TASK_KEY = "show_verified_result"
VIEWER_ENVIRONMENT_KEY = "result-viewer"
VIEWER_CLIENT_VERSION = "4"
PRIVATE_PATH_ERROR = (
    "set --private-receipt and --private-log to two different file paths"
)


class SameRunSubmissionError(RuntimeError):
    """Raised when the one-run task graph cannot be built or submitted safely."""


def _air_executable() -> pathlib.Path:
    executable = shutil.which("air")
    if not executable:
        raise SameRunSubmissionError("The AIR CLI was not found on PATH")
    return pathlib.Path(executable).resolve()


def _air_python(executable: pathlib.Path) -> pathlib.Path:
    first_line = executable.open("rb").readline().decode("utf-8").strip()
    if not first_line.startswith("#!"):
        raise SameRunSubmissionError("The AIR executable has no Python shebang")
    parts = shlex.split(first_line[2:])
    if not parts:
        raise SameRunSubmissionError("The AIR executable has an empty shebang")
    if pathlib.Path(parts[0]).name == "env":
        if len(parts) != 2:
            raise SameRunSubmissionError(
                "The AIR executable has an unsupported shebang"
            )
        resolved = shutil.which(parts[1])
        if not resolved:
            raise SameRunSubmissionError("The AIR Python interpreter was not found")
        return pathlib.Path(resolved).absolute()
    interpreter = pathlib.Path(parts[0])
    if not interpreter.is_absolute():
        raise SameRunSubmissionError("The AIR Python interpreter is not absolute")
    return interpreter


def _reexec_with_air_python(executable: pathlib.Path) -> None:
    interpreter = _air_python(executable)
    current = pathlib.Path(sys.executable)
    canonical_interpreter = interpreter.parent.resolve() / interpreter.name
    canonical_current = current.parent.resolve() / current.name
    if canonical_current == canonical_interpreter:
        return
    os.execv(
        str(interpreter),
        [str(interpreter), str(pathlib.Path(__file__).resolve()), *sys.argv[1:]],
    )


def _sdk_auth_headers(workspace: Any, retry_login: bool = True) -> dict[str, str]:
    del retry_login
    headers = workspace.config.authenticate()
    if not any(name.lower() == "authorization" for name in headers):
        raise SameRunSubmissionError("Databricks SDK returned no Authorization header")
    return headers


def _one_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], dict):
        raise SameRunSubmissionError(f"{label} must contain exactly one object")
    return value[0]


def _workspace_path(value: Any, label: str) -> pathlib.PurePosixPath:
    if not isinstance(value, str) or not value.startswith("/Workspace/"):
        raise SameRunSubmissionError(f"{label} is not an absolute Workspace path")
    if "\\" in value or "\x00" in value or any(ord(char) < 32 for char in value):
        raise SameRunSubmissionError(f"{label} is malformed")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts[2:]):
        raise SameRunSubmissionError(f"{label} is malformed")
    return pathlib.PurePosixPath(value)


def augment_jobs_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return the exact two-task runs/submit payload and viewer upload path."""
    augmented = copy.deepcopy(payload)
    source = _one_object(augmented.get("tasks"), "AIR payload.tasks")
    if "ai_runtime_task" in source or "gen_ai_compute_task" not in source:
        raise SameRunSubmissionError(
            "Pinned AIR CLI 0.1.0 must produce one legacy gen_ai_compute_task"
        )
    if source.get("run_if") != "ALL_SUCCESS":
        raise SameRunSubmissionError("The source AIR task run_if is invalid")
    if (
        type(source.get("max_retries", 0)) is not int
        or source.get("max_retries", 0) != 0
    ):
        raise SameRunSubmissionError("The source AIR task must have zero retries")
    if source.get("retry_on_timeout", False) is not False:
        raise SameRunSubmissionError("The source AIR task must not retry on timeout")
    gen_ai = source["gen_ai_compute_task"]
    if not isinstance(gen_ai, dict):
        raise SameRunSubmissionError("The source AIR task is malformed")
    compute = gen_ai.get("compute")
    if not isinstance(compute, dict):
        raise SameRunSubmissionError("The source AIR compute specification is missing")
    if compute.get("gpu_type") != GPU_TYPE or compute.get("num_gpus") != GPU_COUNT:
        raise SameRunSubmissionError("The source AIR task is not exactly one H100")
    if gen_ai.get("docker_image_url") != IMAGE:
        raise SameRunSubmissionError(
            "The source AIR custom image is not the pinned image"
        )

    launch_path = _workspace_path(
        gen_ai.get("training_script_path"), "source AIR training script"
    )
    # SOURCE imports with an explicit language may use an extensionless target.
    # Keeping the upload path identical to notebook_path avoids relying on AUTO's
    # extension-removal behavior.
    viewer_upload_path = str(launch_path.parent / RESULT_TASK_KEY)
    viewer_notebook_path = viewer_upload_path

    source["task_key"] = SOURCE_TASK_KEY
    result_task = {
        "task_key": RESULT_TASK_KEY,
        "description": (
            "CPU result task in this same job. It verifies the upstream H100 task "
            "and durable result before rendering human-readable output."
        ),
        "depends_on": [{"task_key": SOURCE_TASK_KEY}],
        "run_if": "ALL_SUCCESS",
        "notebook_task": {
            "notebook_path": viewer_notebook_path,
            "source": "WORKSPACE",
            "base_parameters": {
                "parent_run_id": "{{job.run_id}}",
                "source_task_run_id": f"{{{{tasks.{SOURCE_TASK_KEY}.run_id}}}}",
            },
        },
        "environment_key": VIEWER_ENVIRONMENT_KEY,
        "timeout_seconds": 300,
        "max_retries": 0,
        "retry_on_timeout": False,
    }
    augmented["tasks"] = [source, result_task]

    environments = augmented.get("environments", [])
    if not isinstance(environments, list):
        raise SameRunSubmissionError("AIR payload.environments must be a list")
    if any(
        isinstance(environment, dict)
        and environment.get("environment_key") == VIEWER_ENVIRONMENT_KEY
        for environment in environments
    ):
        raise SameRunSubmissionError("The result-viewer environment key already exists")
    environments.append(
        {
            "environment_key": VIEWER_ENVIRONMENT_KEY,
            "spec": {"client": VIEWER_CLIENT_VERSION},
        }
    )
    augmented["environments"] = environments
    validate_augmented_payload(augmented)
    return augmented, viewer_upload_path


def validate_augmented_payload(payload: dict[str, Any]) -> None:
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 2:
        raise SameRunSubmissionError("The final Jobs payload must contain two tasks")
    source, result = tasks
    if source.get("task_key") != SOURCE_TASK_KEY:
        raise SameRunSubmissionError("The source task key is invalid")
    if (
        type(source.get("max_retries", 0)) is not int
        or source.get("max_retries", 0) != 0
    ):
        raise SameRunSubmissionError("The source task retry count is invalid")
    if source.get("retry_on_timeout", False) is not False:
        raise SameRunSubmissionError("The source task timeout retry is invalid")
    if result.get("task_key") != RESULT_TASK_KEY:
        raise SameRunSubmissionError("The result task key is invalid")
    if result.get("run_if") != "ALL_SUCCESS":
        raise SameRunSubmissionError("The result task run_if is invalid")
    if result.get("timeout_seconds") != 300:
        raise SameRunSubmissionError("The result task timeout is invalid")
    if type(result.get("max_retries")) is not int or result.get("max_retries") != 0:
        raise SameRunSubmissionError("The result task retry count is invalid")
    if result.get("retry_on_timeout") is not False:
        raise SameRunSubmissionError("The result task timeout retry is invalid")
    if result.get("depends_on") != [{"task_key": SOURCE_TASK_KEY}]:
        raise SameRunSubmissionError("The result task dependency is invalid")
    parameters = result.get("notebook_task", {}).get("base_parameters")
    if parameters != {
        "parent_run_id": "{{job.run_id}}",
        "source_task_run_id": f"{{{{tasks.{SOURCE_TASK_KEY}.run_id}}}}",
    }:
        raise SameRunSubmissionError("The result task dynamic parameters are invalid")
    if "result_dir" in parameters or "source_compute" in parameters:
        raise SameRunSubmissionError("The result task contains an untrusted parameter")
    if result.get("environment_key") != VIEWER_ENVIRONMENT_KEY:
        raise SameRunSubmissionError("The result task environment is invalid")


def _upload_viewer_notebook(
    workspace: Any,
    source_path: pathlib.Path,
    upload_path: str,
) -> None:
    from databricks.sdk.service.workspace import ExportFormat, ImportFormat, Language

    if not source_path.is_file():
        raise SameRunSubmissionError("The local result-viewer notebook is missing")
    if source_path.stat().st_size > 1_000_000:
        raise SameRunSubmissionError("The local result-viewer notebook is too large")
    target = _workspace_path(upload_path, "result-viewer upload path")
    source_bytes = source_path.read_bytes()
    workspace.workspace.mkdirs(str(target.parent))
    try:
        workspace.workspace.upload(
            path=str(target),
            content=source_bytes,
            format=ImportFormat.SOURCE,
            language=Language.PYTHON,
            overwrite=False,
        )
    except Exception as exc:
        if getattr(exc, "error_code", None) != "RESOURCE_ALREADY_EXISTS":
            raise
        try:
            with workspace.workspace.download(
                str(target), format=ExportFormat.SOURCE
            ) as stream:
                existing = stream.read()
        except Exception:
            raise SameRunSubmissionError(
                "An existing result-viewer notebook could not be verified"
            ) from None
        if existing != source_bytes:
            raise SameRunSubmissionError(
                "An existing result-viewer notebook does not match this submission"
            ) from None


def _secure_text_stream(path: pathlib.Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise SameRunSubmissionError(
            "Refusing to write a private artifact through a symbolic link"
        )
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError:
        raise SameRunSubmissionError(
            "Unable to create the private artifact safely"
        ) from None
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise SameRunSubmissionError("The private artifact is not a regular file")
        os.fchmod(descriptor, 0o600)
        return os.fdopen(descriptor, "w", encoding="utf-8", buffering=1)
    except Exception:
        os.close(descriptor)
        raise


def _write_private_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    with _secure_text_stream(path) as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _validate_private_artifact_paths(
    private_receipt: pathlib.Path, private_log: pathlib.Path
) -> None:
    paths = (private_receipt, private_log)
    if any(
        str(path) in {"", "."} or (path.exists() and path.is_dir()) for path in paths
    ):
        raise SameRunSubmissionError(PRIVATE_PATH_ERROR)
    if private_receipt.resolve() == private_log.resolve():
        raise SameRunSubmissionError(PRIVATE_PATH_ERROR)


def _validate_air_arguments(arguments: list[str]) -> tuple[list[str], bool]:
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    if not arguments or arguments[0] != "run":
        raise SameRunSubmissionError("The forwarded AIR command must start with run")
    if "--file" not in arguments or "--profile" not in arguments:
        raise SameRunSubmissionError("The AIR run requires --file and --profile")
    dry_run = "--dry-run" in arguments
    if not dry_run and "--idempotency-key" not in arguments:
        raise SameRunSubmissionError("A real AIR submission requires --idempotency-key")
    if "--json" not in arguments:
        arguments = [*arguments, "--json"]
    return arguments, dry_run


def _valid_submit_result(result: Any, expected_host: str) -> tuple[int, str]:
    if not isinstance(result, dict):
        raise SameRunSubmissionError("AIR returned an invalid submission result")
    run_id = result.get("run_id")
    run_url = result.get("run_url")
    if type(run_id) is not int or run_id <= 0:
        if isinstance(run_id, str) and re.fullmatch(r"[1-9][0-9]*", run_id):
            run_id = int(run_id)
        else:
            raise SameRunSubmissionError("AIR returned an invalid parent run ID")
    expected = urllib.parse.urlparse(expected_host)
    if expected.scheme != "https" or not expected.netloc:
        raise SameRunSubmissionError("The authenticated workspace host is invalid")
    if run_url is None:
        run_url = f"https://{expected.netloc}/jobs/runs/{run_id}"
    if not isinstance(run_url, str):
        raise SameRunSubmissionError("AIR returned no valid parent Jobs URL")
    parsed = urllib.parse.urlparse(run_url)
    modern_identity = re.search(rf"/runs/{run_id}/?$", parsed.path) is not None
    legacy_identity = (
        re.search(rf"(?:^|/)run/{run_id}(?:$|/)", parsed.fragment) is not None
    )
    if (
        parsed.scheme != "https"
        or parsed.netloc != expected.netloc
        or not (modern_identity or legacy_identity)
    ):
        raise SameRunSubmissionError("AIR returned an invalid parent Jobs URL")
    return run_id, run_url


def execute(
    *,
    air_arguments: list[str],
    viewer_source: pathlib.Path,
    private_receipt: pathlib.Path,
    private_log: pathlib.Path,
    jobs_api_module: Any | None = None,
    air_main: Callable[[list[str]], int | None] | None = None,
) -> bool:
    air_arguments, dry_run = _validate_air_arguments(air_arguments)
    _validate_private_artifact_paths(private_receipt, private_log)

    captured: dict[str, Any] = {}
    with _secure_text_stream(private_log) as log_stream:
        try:
            with (
                contextlib.redirect_stdout(log_stream),
                contextlib.redirect_stderr(log_stream),
            ):
                if jobs_api_module is None or air_main is None:
                    from cli import jobs_api_client
                    from cli.cli_entrypoint import main as air_main
                else:
                    jobs_api_client = jobs_api_module

                original_auth = jobs_api_client._get_auth_headers
                jobs_api_client._get_auth_headers = _sdk_auth_headers
                original_build = jobs_api_client.JobsApiClient._build_jobs_payload
                original_submit = jobs_api_client.submit_workload

                def build_with_result_task(client: Any, *args: Any, **kwargs: Any):
                    if "payload" in captured:
                        raise SameRunSubmissionError(
                            "AIR attempted to build more than one Jobs payload"
                        )
                    original = original_build(client, *args, **kwargs)
                    augmented, upload_path = augment_jobs_payload(original)
                    captured["payload"] = augmented
                    captured["upload_path"] = upload_path
                    return augmented

                def submit_once(
                    payload: dict[str, Any],
                    workspace: Any,
                    idempotency_token: str,
                    max_attempts: int = 3,
                    backoff_seconds: float = 2.0,
                ) -> dict[str, Any]:
                    if "submit_result" in captured:
                        raise SameRunSubmissionError(
                            "AIR attempted more than one Jobs submission"
                        )
                    validate_augmented_payload(payload)
                    if payload != captured.get("payload"):
                        raise SameRunSubmissionError(
                            "The submitted payload differs from the validated payload"
                        )
                    _upload_viewer_notebook(
                        workspace,
                        viewer_source,
                        captured["upload_path"],
                    )
                    captured["workspace_host"] = workspace.config.host
                    result = original_submit(
                        payload,
                        workspace,
                        idempotency_token=idempotency_token,
                        max_attempts=max_attempts,
                        backoff_seconds=backoff_seconds,
                    )
                    captured["submit_result"] = result
                    return result

                jobs_api_client.JobsApiClient._build_jobs_payload = (
                    build_with_result_task
                )
                jobs_api_client.submit_workload = submit_once
                try:
                    return_code = air_main(air_arguments)
                finally:
                    jobs_api_client.JobsApiClient._build_jobs_payload = original_build
                    jobs_api_client.submit_workload = original_submit
                    jobs_api_client._get_auth_headers = original_auth
            if return_code not in (None, 0):
                raise SameRunSubmissionError("AIR did not complete successfully")
        except (Exception, SystemExit):
            traceback.print_exc(file=log_stream)
            raise SameRunSubmissionError("Same-run AIR submission failed") from None

    if "payload" not in captured:
        raise SameRunSubmissionError("AIR did not build a Jobs payload")
    if dry_run:
        if "submit_result" in captured:
            raise SameRunSubmissionError("AIR dry-run unexpectedly submitted a job")
        _write_private_json(
            private_receipt,
            {
                "status": "DRY_RUN_OK",
                "task_keys": [SOURCE_TASK_KEY, RESULT_TASK_KEY],
            },
        )
        return True

    run_id, run_url = _valid_submit_result(
        captured.get("submit_result"), captured.get("workspace_host", "")
    )
    _write_private_json(
        private_receipt,
        {
            "status": "PENDING",
            "run_id": str(run_id),
            "dashboard_url": run_url,
            "task_keys": [SOURCE_TASK_KEY, RESULT_TASK_KEY],
        },
    )
    return False


def _parser() -> argparse.ArgumentParser:
    default_viewer = (
        pathlib.Path(__file__).resolve().parent.parent
        / "notebooks/03_air_result_viewer.py"
    )
    parser = argparse.ArgumentParser(
        description="Submit one Jobs run containing AIR H100 and its result task."
    )
    parser.add_argument("--viewer-source", type=pathlib.Path, default=default_viewer)
    parser.add_argument("--private-receipt", type=pathlib.Path, required=True)
    parser.add_argument("--private-log", type=pathlib.Path, required=True)
    parser.add_argument("air_arguments", nargs=argparse.REMAINDER)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    try:
        executable = _air_executable()
        _reexec_with_air_python(executable)
        installed = importlib.metadata.version("databricks-air")
        if installed != SUPPORTED_AIR_VERSION:
            raise SameRunSubmissionError(
                f"Unsupported AIR CLI version {installed}; expected {SUPPORTED_AIR_VERSION}"
            )
        dry_run = execute(
            air_arguments=arguments.air_arguments,
            viewer_source=arguments.viewer_source,
            private_receipt=arguments.private_receipt,
            private_log=arguments.private_log,
        )
    except SameRunSubmissionError as exc:
        if str(exc) == PRIVATE_PATH_ERROR:
            print(f"SUBMIT FAILED · {exc}", file=sys.stderr)
        else:
            print("SUBMIT FAILED · inspect the private log", file=sys.stderr)
        raise SystemExit(1) from None
    if dry_run:
        print("DRY RUN PASSED · H100 + RESULT TASK")
    else:
        print("SUBMITTED · H100 + RESULT TASK")


if __name__ == "__main__":
    main()
