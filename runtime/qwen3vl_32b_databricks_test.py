"""Generic Databricks inference smoke test for Qwen3-VL 32B FP8 on AIR.

This standalone test uses synthetic, public-product questions.
"""

from __future__ import annotations

import contextlib
import faulthandler
import hashlib
import importlib.machinery
import importlib.metadata
import json
import os
import pathlib
import platform
import re
import socket
import subprocess
import sys
import time
import traceback
import types
import urllib.error
import urllib.request
from typing import Any


MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct-FP8"
MODEL_REVISION = "4bf2c2f39c37c0fede78bede4056e1f18cdf8109"
MODEL_EXPECTED_FILE_COUNT = 18
MODEL_EXPECTED_BYTES = 35_532_290_088
IMAGE = "vllm/vllm-openai:v0.25.0"
IMAGE_DIGEST_AMD64 = (
    "sha256:e1c1ff1af9a15921bfa11d1d95047258c1797392cdbfa296e7639da446b23f97"
)
VLLM_VERSION = "0.25.0"
LINEAR_BACKEND = "cutlass"
BLOCKED_PROBE_URL = os.environ.get("TEST_BLOCKED_PROBE_URL", "https://example.com")

_FASTAPI_APPLICATIONS_MODULE = "fastapi.applications"
_FASTAPI_SHIM_MARKER = "__databricks_offline_fastapi_shim__"

PROMPTS = [
    {
        "id": "unity_catalog_governance",
        "text": (
            "Respond with exactly three Markdown bullet points explaining how Unity Catalog "
            "helps govern data and AI assets on Databricks. The bullets must cover, in order: "
            "access control, lineage, and auditing. Do not mention any person, organization, "
            "workspace, or real dataset."
        ),
    },
    {
        "id": "lakebase_and_delta_lake",
        "text": (
            "Respond only with a valid JSON object containing exactly these string keys: "
            "lakebase_workload, delta_lake_workload, and together. In one sentence per value, "
            "explain when a generic application should use Databricks Lakebase, when it should "
            "use Delta Lake, and how they can work together. Include OLTP in "
            "lakebase_workload and analytics in delta_lake_workload. Do not use real names, "
            "organizations, identifiers, or datasets."
        ),
    },
]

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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        return None


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


@contextlib.contextmanager
def _fastapi_applications_placeholder():
    """Temporarily bypass one serving-only import during vLLM offline import.

    vLLM 0.25.0's offline ``LLM`` import reaches pooling modules that import
    ``FastAPI`` only for type annotations. Importing ``fastapi.applications`` in
    this image compiles a large serving module that the offline workload never
    uses. Pre-seeding only that leaf lets the real FastAPI package and its other
    types load normally while making accidental server construction fail closed.
    """

    installed_version = _package_version("vllm")
    if installed_version != VLLM_VERSION:
        raise RuntimeError(
            "The offline vLLM import shim is valid only for "
            f"vLLM {VLLM_VERSION}; found {installed_version}"
        )

    if _FASTAPI_APPLICATIONS_MODULE in sys.modules:
        raise RuntimeError(
            "fastapi.applications was loaded before the offline vLLM import shim"
        )

    applications = types.ModuleType(_FASTAPI_APPLICATIONS_MODULE)
    applications.__package__ = "fastapi"
    applications.__spec__ = importlib.machinery.ModuleSpec(
        _FASTAPI_APPLICATIONS_MODULE,
        loader=None,
        is_package=False,
    )

    class FastAPI:
        def __new__(cls, *_args: Any, **_kwargs: Any):
            raise RuntimeError(
                "FastAPI server construction is disabled in this offline workload"
            )

    FastAPI.__module__ = _FASTAPI_APPLICATIONS_MODULE
    applications.FastAPI = FastAPI
    applications.__all__ = ["FastAPI"]
    setattr(applications, _FASTAPI_SHIM_MARKER, True)
    sys.modules[_FASTAPI_APPLICATIONS_MODULE] = applications
    try:
        yield applications
    finally:
        if sys.modules.get(_FASTAPI_APPLICATIONS_MODULE) is applications:
            sys.modules.pop(_FASTAPI_APPLICATIONS_MODULE, None)


def _import_vllm_offline() -> tuple[Any, Any]:
    with _fastapi_applications_placeholder():
        from vllm import LLM, SamplingParams

    return LLM, SamplingParams


def _gpu_details() -> list[dict[str, str]]:
    query = "name,driver_version,memory.total,compute_cap"
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    fields = ["name", "driver_version", "memory_total_mib", "compute_capability"]
    return [
        dict(zip(fields, (value.strip() for value in line.split(","))))
        for line in result.stdout.splitlines()
        if line.strip()
    ]


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_and_validate_model(model_path: pathlib.Path) -> dict[str, Any]:
    manifest_path = pathlib.Path(__file__).with_name(
        "model-manifest-qwen3vl-32b-fp8.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["repo_id"] != MODEL_ID or manifest["revision"] != MODEL_REVISION:
        raise RuntimeError("The bundled model manifest does not match the pinned model")
    if len(manifest["files"]) != MODEL_EXPECTED_FILE_COUNT:
        raise RuntimeError(
            f"Expected {MODEL_EXPECTED_FILE_COUNT} manifest files, "
            f"found {len(manifest['files'])}"
        )

    expected_files = set(manifest["files"])
    actual_files = {
        str(path.relative_to(model_path))
        for path in model_path.rglob("*")
        if path.is_file() and path.relative_to(model_path).parts[0] != ".cache"
    }
    missing = sorted(expected_files - actual_files)
    unexpected = sorted(actual_files - expected_files)
    errors: list[str] = []
    if missing:
        errors.append(f"missing files: {missing}")
    if unexpected:
        errors.append(f"unexpected files: {unexpected}")

    validated_bytes = 0
    for relative_name, expected in manifest["files"].items():
        path = model_path / relative_name
        if not path.is_file():
            continue
        actual_size = path.stat().st_size
        validated_bytes += actual_size
        if actual_size != expected["size"]:
            errors.append(
                f"size mismatch for {relative_name}: {actual_size} != {expected['size']}"
            )
            continue
        actual_hash = _sha256_file(path)
        if actual_hash != expected["sha256"]:
            errors.append(
                f"sha256 mismatch for {relative_name}: {actual_hash} != {expected['sha256']}"
            )

    if errors:
        raise RuntimeError("Model snapshot validation failed: " + "; ".join(errors))
    if validated_bytes != MODEL_EXPECTED_BYTES:
        raise RuntimeError(
            f"Expected {MODEL_EXPECTED_BYTES} validated model bytes, found {validated_bytes}"
        )

    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    quantization = config.get("quantization_config", {})
    if quantization.get("quant_method") != "fp8":
        raise RuntimeError(f"Expected an FP8 checkpoint, found {quantization!r}")

    return {
        "model_path": str(model_path),
        "model_revision": MODEL_REVISION,
        "model_file_count": len(expected_files),
        "model_validated_bytes": validated_bytes,
        "model_sha256_validated": True,
        "model_quantization_method": quantization["quant_method"],
        "unexpected_model_files": unexpected,
    }


def _blocked_egress_probe() -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "url": BLOCKED_PROBE_URL,
        "unexpectedly_allowed": False,
        "dns_block_confirmed": False,
        "redirects_disabled": True,
    }
    try:
        opener = urllib.request.build_opener(_NoRedirect)
        with opener.open(BLOCKED_PROBE_URL, timeout=15) as response:
            evidence["unexpectedly_allowed"] = True
            evidence["status"] = response.status
    except urllib.error.URLError as exc:
        evidence["error_type"] = type(exc).__name__
        evidence["reason_type"] = type(exc.reason).__name__
        evidence["dns_block_confirmed"] = isinstance(
            exc.reason, socket.gaierror
        ) or any(
            marker in str(exc.reason).lower()
            for marker in (
                "name resolution",
                "name or service not known",
                "nodename nor servname",
            )
        )
    except Exception as exc:
        evidence["error_type"] = type(exc).__name__

    if evidence["unexpectedly_allowed"]:
        raise RuntimeError(
            f"Blocked canary was unexpectedly reachable: {BLOCKED_PROBE_URL}"
        )
    if not evidence["dns_block_confirmed"]:
        raise RuntimeError(f"Egress probe was inconclusive: {evidence}")
    return evidence


def _validate_response(
    prompt_id: str, text: str, finish_reason: str | None
) -> dict[str, Any]:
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
        exact_keys = {
            "lakebase_workload",
            "delta_lake_workload",
            "together",
        }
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

    pii_like_categories = sorted(
        label for label, pattern in PII_LIKE_PATTERNS.items() if pattern.search(text)
    )
    return {
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "pii_like_categories": pii_like_categories,
        "pii_like_scan_passed": not pii_like_categories,
    }


def _is_one_sentence(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip() or "\n" in value.strip():
        return False
    endings = re.findall(r"[.!?](?:[\"')\]]?)(?:\s|$)", value.strip())
    return len(endings) == 1


def _camera_summary_lines(state: dict[str, Any]) -> list[str]:
    """Build the bounded, human-readable summary saved with durable evidence."""
    generations = {item["prompt_id"]: item for item in state["generations"]}
    governance = generations["unity_catalog_governance"]["generated_text"].strip()
    lakehouse = json.loads(generations["lakebase_and_delta_lake"]["generated_text"])
    gpu_name = state["gpu_details"][0]["name"]

    return [
        "=" * 88,
        "AIR H100 RESULT",
        "STATUS: SUCCESS",
        f"COMPUTE: 1 x {gpu_name}",
        f"MODEL: {state['model']}",
        f"CUSTOM IMAGE: {state['declared_image']}",
        "EGRESS CANARY: BLOCKED AS EXPECTED",
        "VALIDATION: PASS - 2 OF 2 ANSWERS",
        "",
        "ANSWER 1 - UNITY CATALOG GOVERNANCE",
        governance,
        "",
        "ANSWER 2 - LAKEBASE AND DELTA LAKE",
        f"Lakebase: {lakehouse['lakebase_workload']}",
        f"Delta Lake: {lakehouse['delta_lake_workload']}",
        f"Together: {lakehouse['together']}",
        "",
        "DURABLE EVIDENCE: SAVED TO UNITY CATALOG",
        "=" * 88,
    ]


def _print_camera_summary(state: dict[str, Any]) -> None:
    print("\n".join(_camera_summary_lines(state)), flush=True)


def main() -> dict[str, Any]:
    started = time.monotonic()
    result_dir = pathlib.Path(os.environ["TEST_RESULT_DIR"])
    model_dir = pathlib.Path(os.environ["TEST_MODEL_DIR"])
    result_dir.mkdir(parents=True, exist_ok=True)
    run_id = os.environ["MLFLOW_RUN_ID"]
    result_path = result_dir / f"{run_id}_qwen3vl_32b_databricks_result.json"
    trace_path = result_dir / f"{run_id}_qwen3vl_32b_trace.log"
    summary_path = result_dir / f"{run_id}_qwen3vl_32b_human_summary.txt"
    trace_stream = trace_path.open("a", encoding="utf-8", buffering=1)
    faulthandler.enable(file=trace_stream)
    faulthandler.dump_traceback_later(120, repeat=True, file=trace_stream)

    state: dict[str, Any] = {
        "test_name": "generic_databricks_qwen3vl_32b_fp8",
        "source_type": "standalone_synthetic_prompt_test",
        "model": MODEL_ID,
        "model_revision_requested": MODEL_REVISION,
        "model_delivery": "pre_staged_offline",
        "declared_image": IMAGE,
        "declared_image_digest_amd64": IMAGE_DIGEST_AMD64,
        "linear_backend": LINEAR_BACKEND,
        "mlflow_run_id": run_id,
        "python_version": platform.python_version(),
        "package_versions": {
            name: _package_version(name)
            for name in (
                "vllm",
                "transformers",
                "tokenizers",
                "huggingface-hub",
                "numpy",
                "torch",
            )
        },
    }

    def checkpoint(stage: str, **values: Any) -> None:
        state.update(values)
        state["stage"] = stage
        state["elapsed_seconds"] = round(time.monotonic() - started, 3)
        result_path.write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            "DATABRICKS_32B_CHECKPOINT=" + json.dumps(state, sort_keys=True), flush=True
        )

    try:
        gpu_details = _gpu_details()
        if len(gpu_details) != 1 or "H100" not in gpu_details[0]["name"]:
            raise RuntimeError(
                f"Expected exactly one NVIDIA H100, found {gpu_details!r}"
            )
        checkpoint(
            "python_started", gpu_details=gpu_details, h100_assertion_passed=True
        )
        checkpoint(
            "egress_block_confirmed", blocked_egress_probe=_blocked_egress_probe()
        )
        checkpoint("model_validation_started")
        checkpoint("model_pre_staged_validated", **_load_and_validate_model(model_dir))

        checkpoint("vllm_import_started")
        LLM, SamplingParams = _import_vllm_offline()

        checkpoint("vllm_engine_starting")
        model = LLM(
            model=str(model_dir),
            tokenizer=str(model_dir),
            tensor_parallel_size=1,
            max_model_len=8192,
            max_num_seqs=2,
            trust_remote_code=True,
            enforce_eager=True,
            gpu_memory_utilization=0.85,
            disable_log_stats=True,
            linear_backend=LINEAR_BACKEND,
        )
        checkpoint("vllm_engine_ready")

        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True
        )
        processed_prompts = [
            processor.apply_chat_template(
                [{"role": "user", "content": prompt["text"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in PROMPTS
        ]
        checkpoint("prompts_processed", prompt_count=len(processed_prompts))

        sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=256, seed=42)
        checkpoint("generation_started")
        outputs = model.generate(processed_prompts, sampling, use_tqdm=False)
        if len(outputs) != len(PROMPTS):
            raise RuntimeError(
                f"Expected {len(PROMPTS)} generations, received {len(outputs)}"
            )
        generations: list[dict[str, Any]] = []
        for prompt, processed_prompt, output in zip(
            PROMPTS, processed_prompts, outputs
        ):
            generated = output.outputs[0]
            validation = _validate_response(
                prompt["id"], generated.text, generated.finish_reason
            )
            item = {
                "prompt_id": prompt["id"],
                "source_prompt": prompt["text"],
                "processed_prompt": processed_prompt,
                "generated_text": generated.text,
                "generated_token_count": len(generated.token_ids),
                "finish_reason": generated.finish_reason,
                "validation": validation,
            }
            generations.append(item)
            print("-" * 100, flush=True)
            print(f"Prompt ID: {prompt['id']}", flush=True)
            print(f"Generated text:\n{generated.text}", flush=True)

        if not all(item["validation"]["checks"]["nonempty"] for item in generations):
            raise RuntimeError("One or more model generations were empty")

        all_response_checks_passed = all(
            item["validation"]["all_checks_passed"] for item in generations
        )
        all_pii_like_scans_passed = all(
            item["validation"]["pii_like_scan_passed"] for item in generations
        )
        if not all_response_checks_passed or not all_pii_like_scans_passed:
            checkpoint(
                "response_validation_failed",
                generations=generations,
                all_response_checks_passed=all_response_checks_passed,
                all_pii_like_scans_passed=all_pii_like_scans_passed,
            )
            raise RuntimeError(
                "Generated responses did not pass all format and PII-like checks"
            )

        checkpoint(
            "success",
            generations=generations,
            all_response_checks_passed=all_response_checks_passed,
            all_pii_like_scans_passed=all_pii_like_scans_passed,
        )
        summary_path.write_text(
            "\n".join(_camera_summary_lines(state)) + "\n",
            encoding="utf-8",
        )
        _print_camera_summary(state)
        return state
    except Exception as exc:
        checkpoint(
            "failed",
            error_type=type(exc).__name__,
            error=str(exc)[:5000],
            traceback=traceback.format_exc()[-20000:],
        )
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        trace_stream.flush()


if __name__ == "__main__":
    main()
