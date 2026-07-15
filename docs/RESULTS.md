# Measured results

The Qwen3-VL 32B FP8 source workload passed twice end to end on July 14, 2026. The second run followed the public quickstart and reused the existing UC model without downloading or staging it again.

A fresh integration take, `20260715T190424Z-e2e-cutlass`, added same-parent evidence on July 15 using the pinned AIR CLI `0.1.0` control-plane shape. The H100 source and initial dependent serverless CPU viewer both succeeded on attempt 0, but the original viewer's exit call replaced its formatted HTML with a text receipt. A later CPU-only repair stored the HTML. The viewer never ran inference or used the H100.

Together, the runs establish the model, image, H100, generated answers, model integrity, restricted-egress evidence, dependent-task validation, and final same-run presentation output described below. They do not establish a clean attempt-0 run of the currently checked-in viewer.

Published results are sanitized. They exclude workspace paths, run IDs, task IDs, principals, policy IDs, MLflow IDs, and raw logs.

## Test configuration

| Item | Value |
| --- | --- |
| Model | `Qwen/Qwen3-VL-32B-Instruct-FP8` |
| Revision | `4bf2c2f39c37c0fede78bede4056e1f18cdf8109` |
| Container | `vllm/vllm-openai:v0.25.0`, published by the vLLM project |
| GPU | 1 NVIDIA H100 80GB HBM3 |
| Model delivery | Pre-staged Unity Catalog Volume |
| Runtime public internet destinations | None allowed by the attached policy |
| Runtime identity | Non-admin service principal in the `users` group only |
| Configured task retries | 0 |
| AIR CLI | Pinned `0.1.0` (Beta) |
| Accelerator option | `GPU_1xH100` (Beta) |

## Timing and memory

| Run | Total run time | Python test time | Result |
| --- | --- | --- | --- |
| Initial validation | 354 seconds | 236.67 seconds | `PASS` |
| Quickstart reproduction | 362 seconds | 233.78 seconds | `PASS` |
| Same-parent initial attempt-0 chain | 384.392 seconds | 216.87 seconds | Validation `PASS`; HTML replaced by exit receipt |

For the July 15 parent run, Jobs reported 352.856 seconds of source-task elapsed time (rendered as `5m 53s`) and 24 seconds of viewer execution after 6 seconds of viewer setup. The tasks ran in dependency order, not concurrently.

The model Volume file inventory and modification-time fingerprint were identical before and after the reproduction.

| Measurement | Result |
| --- | --- |
| Full UC model verification | Complete at 53.04 seconds |
| vLLM engine ready | 213.75 seconds |
| Model loading reported by vLLM | 33.92 GiB and 24.14 seconds |
| Available KV cache | 29.94 GiB |
| KV cache capacity | 122,624 tokens |
| Estimated concurrency at 8,192 tokens | 14.97 requests |
| Batched output throughput | 12.94 tokens per second |

In the July 14 reproduction, the two generations produced 278 output tokens in about 21.5 seconds. The first request included a Triton JIT compilation latency spike, so these numbers are smoke-test observations, not a performance benchmark.

## Fresh same-parent integration result

| Check | Measured result |
| --- | --- |
| Parent run | `TERMINATED` / `SUCCESS` |
| `run_qwen_on_h100` | `SUCCESS` on 1 H100 |
| `show_verified_result` attempt 0 | `SUCCESS` validation on dependent serverless CPU; text receipt stored instead of HTML |
| `show_verified_result` attempts 1–2 | `FAILED` during CPU-only repair |
| `show_verified_result` attempt 3 | `SUCCESS`; one-off recovery stored the verified HTML |
| Independent evidence validator | `PASS` |
| Model generations | 2 |
| Final result-task Output | Stored HTML containing H100 proof and both generated answers after repair |
| Model delivery | Existing pre-staged 18-file UC snapshot reused |
| Staging, upload, or overwrite during take | None |
| Integrity before load | 18 of 18 SHA-256 checks passed |

Viewer attempt 0 completed the full evidence validation and returned the bounded status `VALIDATED · SAME JOB · SOURCE H100 SUCCESS · two generated answers`. An export audit then found that `dbutils.notebook.exit(...)` had replaced the preceding `displayHTML(...)` result in the visible Output payload. CPU-only repair attempts 1 and 2 failed because complete source-task evidence was not available through the normal retry path. Attempt 3 used one-off historical recovery logic and stored the formatted HTML without rerunning the H100 source task or touching the model.

The attempt-3 task export contains one `text/html` result with **SOURCE H100 VERIFICATION: PASS**, both generated-answer headings, and the actual answer text. It contains no workspace URL, UC Volume path, or raw private JSON. That successful recovery used one-off historical logic that is not part of the reusable workflow. The checked-in viewer has no `notebook.exit` call, defaults to the strict two-task live-evidence path with `ALLOW_RESULT_TASK_REPAIR = False`, and has regression coverage. A fresh run is still needed to prove that current path stores the HTML on attempt 0 with no repair history.

The successful integration take used these runtime controls:

- a vLLM `0.25.0`-guarded placeholder for the serving-only `fastapi.applications` import used during offline `LLM` import;
- local driver-output capture followed by a copy to durable UC storage after the process exits;
- a liveness marker every 20 seconds while the Python driver is active;
- the CUTLASS linear backend for the block-FP8 model, which selected `CutlassFp8BlockScaledMMKernel`; and
- zero retries with a 20-minute runtime cap.

## Security and integrity checks

| Check | Result |
| --- | --- |
| H100 count and type | Passed |
| Public image `linux/amd64` digest before registration | Passed |
| Model file count | 18 of 18 |
| Model byte count | 35,532,290,088 |
| Model SHA-256 validation | Passed for every file |
| FP8 configuration | Confirmed |
| Public DNS canary | Blocked |
| Source task attempts | 1 |
| Source Jobs result | `SUCCESS` |
| Independent evidence validator | `PASS` |

The expected public image digest was:

```text
sha256:e1c1ff1af9a15921bfa11d1d95047258c1797392cdbfa296e7639da446b23f97
```

The validator checks the configured image URL, declared digest, and runtime vLLM package version. Resolving the public tag remains a separate registration-time control.

## Prompt checks

No dataset or customer content was supplied.

### Unity Catalog governance

```text
Respond with exactly three Markdown bullet points explaining how Unity Catalog helps govern data and AI assets on Databricks. The bullets must cover, in order: access control, lineage, and auditing. Do not mention any person, organization, workspace, or real dataset.
```

Result:

- exactly three bullets returned;
- access control, lineage, and auditing appeared in the requested order;
- finish reason was `stop`; and
- the limited PII-like scan passed.

### Lakebase and Delta Lake

```text
Respond only with a valid JSON object containing exactly these string keys: lakebase_workload, delta_lake_workload, and together. In one sentence per value, explain when a generic application should use Databricks Lakebase, when it should use Delta Lake, and how they can work together. Include OLTP in lakebase_workload and analytics in delta_lake_workload. Do not use real names, organizations, identifiers, or datasets.
```

Result:

- valid JSON returned;
- the exact key set returned;
- the required OLTP and analytics terms returned;
- finish reason was `stop`; and
- the limited PII-like scan passed.

These prompts test local inference and instruction following. They do not test a live Unity Catalog workflow, Lakebase connection, or Delta Lake workload. Generated product descriptions still require factual review.

## Verified result-viewing status

The source task’s blank Output pane is an expected AIR `0.1.0` presentation limitation, not contrary evidence. The July 15 integration run verified the two roles in one parent run:

- `run_qwen_on_h100`: successful H100 compute and inference source;
- `show_verified_result`: successful dependent serverless CPU validation and presentation task.

The technical same-run task chain completed, and the stored Output payload plus a camera-safe rendering of that exact HTML were confirmed. Opening the live completed page, clicking **Hide code**, and choosing the final recording crop remain filming checks rather than integration gates.
