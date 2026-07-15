# Detailed runbook

This guide contains the setup, security, execution, and evidence detail behind the short README.

## The workflow

Model staging is a one-time operation. Each inference submission is one parent Jobs run with two tasks:

1. `run_qwen_on_h100` runs the pinned model and image on exactly one H100.
2. `show_verified_result` starts only after source success. It is a serverless CPU notebook task in the same parent run.
3. The CPU task reads the raw source-task Jobs response, derives the durable result path from `TEST_RESULT_DIR` plus the source MLflow run ID, validates the full evidence chain, and renders a readable report.

The result task never accepts `source_compute`, `result_dir`, or a result filename from the caller. Those values could make a presentation disagree with the job that actually ran. Its only dynamic inputs are the parent run ID and source task run ID supplied by Databricks Jobs.

The result task is not a second job and does not run inference. Its own Succeeded badge and duration describe result rendering. Every H100 claim in its report is explicitly labeled **SOURCE H100**.

## Prerequisites

- single-node AIR Public Preview access
- AIR CLI, custom Docker image, and `GPU_1xH100` Beta access
- one available H100
- Databricks CLI authentication for the runtime identity
- pinned `databricks-air==0.1.0`
- local Python 3.12, `uv`, a modern Databricks CLI (tested with v1.4.0; legacy 0.18 is unsupported), `jq`, and Docker with Buildx
- an enforced serverless network policy with no public destinations for this run
- a UC model Volume and separate UC results Volume
- acceptance of the model license and any internal approval required for the weights

The runtime identity needs:

- `USE CATALOG` and `USE SCHEMA` on the relevant namespaces;
- `READ VOLUME` on the model Volume; and
- `READ VOLUME` plus `WRITE VOLUME` on the results Volume.

The same identity executes both tasks. The source writes durable evidence and the dependent CPU task reads it. Workspace admin rights are not required.

## Exact AIR version and profile helper

Install the tested public release:

```bash
uv tool install --force 'databricks-air==0.1.0' --python 3.12
air --version
```

The banner must include `v0.1.0`.

AIR `0.1.0` submits this workload as `gen_ai_compute_task`. Its source Jobs Output pane can be blank even when the task succeeds because the useful result is written to UC rather than surfaced as notebook output. That is the reason for the dependent result task.

`scripts/air_with_profile.py` and `scripts/submit_with_result_task.py` replace AIR’s U2M-only token lookup with the Databricks SDK authentication attached to the selected profile. They never place the short-lived bearer token in command arguments, environment variables, stdout, or files. Both fail closed if the installed AIR version is not exactly `0.1.0`.

Set the environment-specific values:

```bash
export STAGING_PROFILE=your-staging-profile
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

Run that setup block once per genuinely new run. Preserve the same `TAKE` and idempotency key only when retrying the same interrupted submission. Reusing a key from a completed take returns the old run; generating a different key while an earlier submission may have been accepted risks a duplicate.

## Model contract

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3-VL-32B-Instruct-FP8` |
| Revision | `4bf2c2f39c37c0fede78bede4056e1f18cdf8109` |
| Files | 18 |
| Bytes | 35,532,290,088 |
| Manifest | `runtime/model-manifest-qwen3vl-32b-fp8.json` |

The staging code verifies the file inventory, sizes, and hashes. The AIR runtime repeats the full UC inventory, byte-count, and SHA-256 verification before loading the model.

## Stage the model once

Skip staging when the exact model revision is already present at `$MODEL_DIR`.

### Local laptop

Use [the local staging notebook](../notebooks/01_local_laptop_stage_model_to_uc.ipynb) when serverless compute must retain an empty public allowlist. Select a local Python 3.10+ kernel, set the profile and destination, and run all five cells.

The equivalent command-line uploader is:

```bash
export SOURCE_DIR=/path/to/Qwen3-VL-32B-Instruct-FP8

uv run --isolated --no-project --no-env-file \
  --with 'databricks-sdk==0.120.0' \
  python scripts/stage_model.py \
  --source "$SOURCE_DIR" \
  --manifest runtime/model-manifest-qwen3vl-32b-fp8.json \
  --destination "$MODEL_DIR" \
  --profile "$STAGING_PROFILE" \
  --parallelism 8
```

The uploader resumes matching files and refuses to overwrite a size mismatch.

### Databricks classic compute

Clone or upload this complete repository as a Databricks Git folder, then use [the classic staging notebook](../notebooks/02_databricks_classic_stage_model_to_uc.ipynb) from that folder on UC-enabled CPU compute with approved outbound access and at least 45 GB of free driver storage. Do not upload the notebook alone: it discovers the repository files it depends on from the repository tree. Set the destination, set `CONFIRM_CLASSIC_COMPUTE_WITH_OUTBOUND_ACCESS = True`, and run all five cells.

A GPU is not required for staging. Staging outbound access is separate from the restricted AIR inference run.

## Verify and register the container image

The image is `vllm/vllm-openai:v0.25.0`, published by the vLLM project. Python, vLLM, PyTorch, and CUDA are already in the image. The AIR task performs no package installation.

```bash
docker buildx imagetools inspect vllm/vllm-openai:v0.25.0
```

Require this `linux/amd64` digest:

```text
sha256:e1c1ff1af9a15921bfa11d1d95047258c1797392cdbfa296e7639da446b23f97
```

Then register with the submitting identity:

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

Do not proceed unless the final line is exactly `IMAGE REGISTRATION VERIFIED`. The returned `manifest_sha256` binds AIR’s workspace registration for the tag to the inspected `linux/amd64` manifest. Rerun this gate immediately before submission if anyone may have re-registered the tag. The result validator separately verifies the configured image URL, declared digest, and runtime vLLM version but does not independently resolve AIR’s mirrored image.

## Render the config

```bash
uv run python scripts/render_config.py \
  --model-dir "$MODEL_DIR" \
  --result-dir "$RESULT_DIR" \
  --output "$AIR_CONFIG" \
  --overwrite
```

The rendered file contains environment-specific UC paths and is Git-ignored.

## Runtime settings

| Setting | Value |
| --- | --- |
| Source task | `run_qwen_on_h100` |
| Accelerator | `GPU_1xH100` |
| GPU count | 1 |
| Image | `vllm/vllm-openai:v0.25.0` |
| Maximum model length | 8,192 |
| Maximum sequences | 2 |
| GPU memory utilization | 0.85 |
| Retries | 0 |
| Timeout | 20 minutes |
| Result task | `show_verified_result`, serverless CPU client 4 |

The shell sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. The enforced network policy is the primary egress control; offline environment variables are defense in depth.

## Dry-run the exact submission graph

```bash
uv run python scripts/submit_with_result_task.py \
  --private-receipt "$DRY_RECEIPT" \
  --private-log "$DRY_LOG" \
  -- run \
  --file "$AIR_CONFIG" \
  --dry-run \
  --profile "$PROFILE"
```

Success prints only:

```text
DRY RUN PASSED · H100 + RESULT TASK
```

The launcher lets the pinned AIR CLI build its normal one-task payload, validates that it requests exactly one H100 and the pinned image, renames that task `run_qwen_on_h100`, and appends `show_verified_result`. The dry-run builds and checks that exact graph without uploading the notebook, submitting a run, or requesting a GPU.

## Submit once

For a genuinely new run, confirm the setup block generated a fresh idempotency key. Then run this command once:

```bash
uv run python scripts/submit_with_result_task.py \
  --private-receipt "$PRIVATE_RECEIPT" \
  --private-log "$PRIVATE_LOG" \
  -- run \
  --file "$AIR_CONFIG" \
  --idempotency-key "$IDEMPOTENCY_KEY" \
  --profile "$PROFILE"
```

Success prints only:

```text
SUBMITTED · H100 + RESULT TASK
```

Immediately before the single `runs/submit`, the launcher uploads the result notebook beside AIR’s unique command file using an extensionless Workspace notebook path. The uploaded path and the submitted `notebook_path` are identical. A retry may reuse an existing notebook only when its exported bytes exactly match; a mismatch fails closed.

The receipt and log are created with mode `0600`. The receipt contains the parent run ID and URL. The log contains private AIR diagnostics. Do not show either on camera.

`max_retries: 0` prevents task retries. The idempotency key prevents duplicate parent submissions. Reuse the same key after a client interruption; use a new key for a genuinely new run.

## View the result

Open the run without printing its URL:

```bash
uv run python -c 'import json, os, webbrowser; webbrowser.open(json.load(open(os.environ["PRIVATE_RECEIPT"]))["dashboard_url"])'
```

Then perform exactly these UI actions:

1. Stay on the parent Jobs run page.
2. Wait until both `run_qwen_on_h100` and `show_verified_result` show **Succeeded**.
3. Select `show_verified_result` in the task graph.
4. Select **Output**.
5. Click **Hide code** if the source is expanded.
6. Return to the top of the rendered report.

The report’s opening frame contains:

- **Verified AIR result · same parent job**;
- **Qwen3-VL 32B on one H100**;
- **SOURCE H100 VERIFICATION: PASS**; and
- **VIEWING: show_verified_result · dependent CPU task**.

The report then shows source status, H100 compute and hardware name, source duration, model, image, both exact prompts, both generated answers, egress/model checks, and the final evidence binding.

Do not click the source task expecting notebook-style output. A blank source Output pane is expected for the pinned AIR CLI `0.1.0` and does not mean the job failed.

## Independent verification without Volume browsing

After both tasks succeed:

```bash
uv run python scripts/validate_run.py \
  --receipt "$PRIVATE_RECEIPT" \
  --profile "$PROFILE"
```

The validator performs read-only operations:

1. reads the parent run from the receipt;
2. requires exactly the two named tasks and their dependency;
3. selects `run_qwen_on_h100` explicitly;
4. retrieves that task’s raw `get-output` response;
5. derives the result file from the authoritative `TEST_RESULT_DIR` and MLflow run ID;
6. reads the file directly with `databricks fs cat`; and
7. independently validates compute, image, model, hashes, egress canary, answers, and limited PII-like checks.

The viewer intentionally calls `WorkspaceClient.api_client.do` for the raw Jobs response. The generated Jobs SDK model can silently omit AIR `0.1.0` preview fields such as `gen_ai_compute_output` and the metadata task’s environment variables. Replacing the raw call with `jobs.get_run_output` breaks the evidence binding.

For an offline audit, the validator also accepts `--run-id` together with all three saved inputs: `--run-json`, `--task-output-json`, and `--result-json`. That is an advanced evidence-review path, not the normal result-viewing flow.

## Security rules

- Keep the model Volume read-only for the runtime identity.
- Use a separate writable results Volume.
- Keep receipts, workspace URLs, run IDs, principals, policy IDs, paths, and raw logs out of source control and off camera.
- Treat the network policy as the egress enforcement boundary; a blocked canary supports but does not replace policy evidence.
- Review generated product text before publishing it.
- Do not describe the CPU result task as running on H100.

## Common failures

| Failure | Action |
| --- | --- |
| AIR version rejected | Install exactly `databricks-air==0.1.0` |
| Image not registered | Register it with the same identity that submits |
| Model path missing | Stage the pinned revision once, then rerender |
| Volume permission error | Check catalog, schema, and Volume grants for the runtime identity |
| H100 unavailable | Do not invent a new idempotency key until you know no run was accepted |
| Public canary reachable | Stop and have the platform team verify policy attachment |
| Source Output is blank | Expected on AIR `0.1.0`; select `show_verified_result` |
| Result task fails | Inspect the private log and task error off camera; do not browse and present unvalidated JSON |
| Existing viewer notebook differs | Stop; the launcher intentionally refuses to overwrite mismatched code |

## Limits and release gate

- This is a single-node functional smoke test, not a throughput or production-availability benchmark.
- The prompts test local inference and instruction following, not live Unity Catalog, Lakebase, or Delta Lake operations.
- Generated text still requires factual review.
- Custom images are not used as an interactive notebook kernel here.
- Three H100 source workloads using the pinned AIR CLI and Beta H100 option passed. The July 15 same-parent run also proved viewer validation, independent validator `PASS`, and final stored HTML, but the HTML required CPU-only repair attempts. The checked-in viewer fix has regression coverage; a fresh attempt-0 run is still required before describing the current UI flow as measured end to end.
