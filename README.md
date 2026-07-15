<div align="center">

# Databricks AIR vLLM Lab

**Bring your own container and model to AIR, tested with Qwen3-VL 32B FP8 on one H100 with no public internet access during inference.**

</div>

This repository demonstrates AIR's bring-your-own compatible Docker image pattern through one fully tested proof point: `Qwen/Qwen3-VL-32B-Instruct-FP8` with the vLLM project’s `vllm/vllm-openai:v0.25.0` image. “OpenAI” in that image name means API-compatible serving; OpenAI does not publish the image.

The normal result path is one parent Databricks Jobs run:

```text
run_qwen_on_h100       AIR source task · 1 × H100 · runs the model
        │
        └──▶ show_verified_result   dependent serverless CPU task · presents proof
```

The second task is not a second job and does not run inference. It verifies the completed source task, derives the durable result from authoritative task output, and renders a readable report in the same parent run. You do not browse a Volume, find a timestamped folder, or expand raw JSON.

> Single-node AIR is Public Preview. The AIR CLI, custom Docker images for AIR CLI workloads, and the `GPU_1xH100` accelerator option used here are Beta.

![Architecture](docs/architecture/databricks-air-vllm-simple.svg)

## What generalizes

The core capability demonstrated here is bring your own container and model. AIR is not limited to vLLM, OpenAI-compatible serving, or Qwen: a compatible Docker image can carry another framework, dependency stack, and workload. This pattern can be adapted to any model that the chosen image can run within AIR's supported compute, access, and licensing constraints. This repository is intentionally pinned to one tested proof point; adapting it means replacing the image, model manifest, runtime code, and validation contract.

If you do not need an exact custom stack, [AI Runtime notebooks](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/environment) also offer the managed Databricks AI v5 environment with vLLM `0.13.0` and common ML libraries preinstalled. Standard v5 and the AIR CLI's `environment.version: "5"` are not the same as selecting AI v5. This demo uses a custom image because it validates vLLM `0.25.0` exactly.

## Run it

Complete the [one-time setup](docs/RUNBOOK.md#prerequisites) first: AIR access, one available H100, two UC Volumes, the enforced restricted-egress policy, and a configured Databricks CLI profile. Locally, install Python 3.12, `uv`, a modern Databricks CLI (tested with v1.4.0; legacy 0.18 is unsupported), `jq`, and Docker with Buildx. Step 3 stages the model only when the exact pinned snapshot is not already present.

### 1. Install the pinned AIR CLI

```bash
uv tool install --force 'databricks-air==0.1.0' --python 3.12
air --version
```

The banner must include `v0.1.0`. The helper and same-run launcher fail closed on any other version.

### 2. Set the environment-specific values

```bash
export PROFILE=your-runtime-profile
export MODEL_DIR=/Volumes/your_catalog/your_schema/your_model_volume/models/Qwen3-VL-32B-Instruct-FP8
export RESULT_DIR=/Volumes/your_catalog/your_schema/your_result_volume/qwen3vl-32b/results
export AIR_CONFIG=rendered/qwen3vl-32b-h100-zero-egress.yaml
export TAKE="qwen3vl32b-$(date -u +%Y%m%dT%H%M%SZ)"
export IDEMPOTENCY_KEY="$TAKE"

mkdir -p rendered
umask 077
export PRIVATE_RECEIPT="rendered/$TAKE-submit-private.json"
export PRIVATE_LOG="rendered/$TAKE-submit-private.log"
export DRY_RECEIPT="rendered/$TAKE-dry-run-private.json"
export DRY_LOG="rendered/$TAKE-dry-run-private.log"
export IMAGE_REGISTRATION="rendered/$TAKE-image-registration-private.json"
export IMAGE_REGISTRATION_LOG="rendered/$TAKE-image-registration-private.log"
```

Run that setup block once for each genuinely new run. If a submission is interrupted and you are retrying that same request, preserve the existing `TAKE` and idempotency key; regenerating them would create a second run. Conversely, reusing a key from an already-completed take returns the old run instead of launching new work.

### 3. Stage the model once

If the exact pinned model is already present at `$MODEL_DIR`, skip this step.

Choose one clean notebook and run all five cells. Keep the notebook inside a clone of this complete repository; it discovers the repository files it depends on by walking the repository tree and is not a standalone upload.

- [Local laptop staging](notebooks/01_local_laptop_stage_model_to_uc.ipynb)
- [Databricks classic-compute staging](notebooks/02_databricks_classic_stage_model_to_uc.ipynb)

Staging requires approved outbound access and about 45 GB of disk. The later AIR inference run does not download the model or install packages.

### 4. Verify and register the vLLM image

```bash
docker buildx imagetools inspect vllm/vllm-openai:v0.25.0
```

The `linux/amd64` manifest must match:

```text
sha256:e1c1ff1af9a15921bfa11d1d95047258c1797392cdbfa296e7639da446b23f97
```

Then register the image with the same identity that will submit the run:

```bash
uv run python scripts/air_with_profile.py register image \
  vllm/vllm-openai:v0.25.0 \
  --tag-policy latest \
  --profile "$PROFILE" \
  --json \
  >"$IMAGE_REGISTRATION" \
  2>"$IMAGE_REGISTRATION_LOG"

jq -e --arg expected \
  'sha256:e1c1ff1af9a15921bfa11d1d95047258c1797392cdbfa296e7639da446b23f97' \
  '.data.status == "AVAILABLE" and
   .data.docker_image_url == "vllm/vllm-openai:v0.25.0" and
   .data.manifest_sha256 == $expected' \
  "$IMAGE_REGISTRATION" >/dev/null && echo 'IMAGE REGISTRATION VERIFIED'
```

Do not proceed unless the final line is exactly `IMAGE REGISTRATION VERIFIED`. This binds the workspace registration used by the tag to the inspected `linux/amd64` manifest. Rerun this gate immediately before submission if anyone may have re-registered the tag.

### 5. Render and dry-run the exact two-task graph

```bash
uv run python scripts/render_config.py \
  --model-dir "$MODEL_DIR" \
  --result-dir "$RESULT_DIR" \
  --output "$AIR_CONFIG" \
  --overwrite

uv run python scripts/submit_with_result_task.py \
  --private-receipt "$DRY_RECEIPT" \
  --private-log "$DRY_LOG" \
  -- run \
  --file "$AIR_CONFIG" \
  --dry-run \
  --profile "$PROFILE"
```

Expected terminal output:

```text
DRY RUN PASSED · H100 + RESULT TASK
```

The dry-run validates the same two-task payload used for submission. It uploads no notebook, submits no Jobs run, and requests no GPU.

### 6. Submit once

For a genuinely new run, confirm the setup block generated a fresh idempotency key, then execute this command once:

```bash
uv run python scripts/submit_with_result_task.py \
  --private-receipt "$PRIVATE_RECEIPT" \
  --private-log "$PRIVATE_LOG" \
  -- run \
  --file "$AIR_CONFIG" \
  --idempotency-key "$IDEMPOTENCY_KEY" \
  --profile "$PROFILE"
```

Expected terminal output:

```text
SUBMITTED · H100 + RESULT TASK
```

That line means the validated graph was accepted, not that the H100 work has already completed. Run IDs, the workspace URL, and diagnostics stay in the mode-600 private files.

### 7. See the result in the same Jobs run

Open the private run URL without printing it into terminal history:

```bash
uv run python -c 'import json, os, webbrowser; webbrowser.open(json.load(open(os.environ["PRIVATE_RECEIPT"]))["dashboard_url"])'
```

In Databricks:

1. Wait for both tasks to show **Succeeded**.
2. Click **show_verified_result** in the task graph.
3. Open **Output**.
4. Click **Hide code** if the notebook source is visible.
5. Frame the report from its top.

The report opens with **Verified AIR result · same parent job**, **Qwen3-VL 32B on one H100**, and **SOURCE H100 VERIFICATION: PASS**. The same Output report contains the source H100 status, compute, duration, model, image, both exact prompts, both generated answers, and validation summary; scroll within the report rather than opening any raw file.

The `run_qwen_on_h100` source task’s blank Output pane is expected with the pinned AIR CLI `0.1.0`; its raw result is durable evidence, not the presentation UI.

### 8. Optional independent verification

This one command discovers the source task and durable result from the private receipt. It does not require a result filename or Volume path:

```bash
uv run python scripts/validate_run.py \
  --receipt "$PRIVATE_RECEIPT" \
  --profile "$PROFILE"
```

It prints a camera-safe summary with no run IDs, principals, workspace host, Volume path, or raw generated JSON.

## Evidence status

Three H100 source workloads using the pinned AIR CLI `0.1.0` and Beta `GPU_1xH100` option have passed: two on July 14, 2026, and one in a same-parent two-task run on July 15. The July 15 run proved source attempt-0 success, attempt-0 viewer validation, two generations, and an independent validator `PASS`.

The original viewer's exit call replaced its formatted HTML with a text receipt. Viewer attempts 1 and 2 then failed during CPU-only repair; attempt 3 stored the verified HTML without rerunning the H100 task or touching the model. The checked-in viewer removes that exit call and has regression coverage, but a fresh attempt-0 run is still required before claiming that the current clean UI flow passed end to end.

The July 15 run reused the existing pre-staged 18-file UC model snapshot. No staging, upload, or overwrite step was run; before loading, the workload validated all 18 expected files (35,532,290,088 bytes) by SHA-256. `show_verified_result` was the dependent serverless CPU presentation task; all model inference remained in `run_qwen_on_h100` on one H100. The final repaired Output was verified to contain a real HTML result with the H100 proof and both generated answers, with no workspace URL, Volume path, or raw private JSON. See [measured results](docs/RESULTS.md), the [runbook](docs/RUNBOOK.md), and the [test plan](docs/TEST_PLAN.md).

## Local gates

```bash
uv run --with 'databricks-sdk==0.120.0' python -m unittest discover -s tests -v
uvx --from 'ruff==0.15.20' ruff check .
uvx --from 'ruff==0.15.20' ruff format --check .
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
```

## License

[MIT](LICENSE)
