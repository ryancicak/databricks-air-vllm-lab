# Qwen3-VL 32B FP8 AIR test plan

## Scope

- Feature status: single-node AI Runtime is Public Preview; the AIR CLI, AIR CLI custom Docker images, and `GPU_1xH100` are Beta
- CLI: exact pinned `databricks-air==0.1.0`
- Source task: legacy `gen_ai_compute_task`, named `run_qwen_on_h100`
- Result task: dependent serverless CPU notebook, named `show_verified_result`
- Parent graph: exactly those two tasks in one Jobs run
- Model: `Qwen/Qwen3-VL-32B-Instruct-FP8`
- Revision: `4bf2c2f39c37c0fede78bede4056e1f18cdf8109`
- Image: `vllm/vllm-openai:v0.25.0`
- Compute: exactly one H100 for the source task
- Model delivery: pre-staged UC Volume, with no public model download at runtime
- Prompts: synthetic Databricks product questions with no customer data

This is a functional preview-feature validation, not a GA-support or production-SLA claim.

## Success criteria

1. The public image’s `linux/amd64` digest matches the pinned manifest before registration.
2. The launcher accepts only AIR CLI `0.1.0` and its `gen_ai_compute_task` input.
3. The submitted parent run contains exactly `run_qwen_on_h100` and `show_verified_result`.
4. `show_verified_result` depends on source success and is a CPU notebook task; it is never described as H100 compute.
5. The source requests and reports exactly `GPU_1xH100 × 1` with the pinned image.
6. Every model file passes inventory, byte-count, and SHA-256 verification.
7. The public canary fails with the expected DNS block.
8. vLLM loads the 32B FP8 model without an out-of-memory error.
9. Both prompts return the required structures, finish with `stop`, and pass the limited PII-like scans.
10. The source and result tasks both terminate on attempt 0 with `SUCCESS`, neither task has an additional attempt, and the formatted HTML is stored by that same attempt-0 viewer.
11. The result task accepts only dynamic parent and source-task run IDs. It derives compute, image, result directory, filename, and MLflow binding from raw source evidence.
12. The result task’s Output page renders the H100 source summary, both answers, and `SOURCE H100 VERIFICATION: PASS` without IDs, principals, hosts, paths, or raw JSON.
13. The independent receipt-based validator reaches the same PASS result without manual Volume browsing.

## Local and dry-run gates

Run before any GPU submission:

```bash
uv run --with 'databricks-sdk==0.120.0' python -m unittest discover -s tests -v
uvx --from 'ruff==0.15.20' ruff check .
uvx --from 'ruff==0.15.20' ruff format --check .
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
```

Then run the exact launcher in `--dry-run` mode. Require:

- `DRY RUN PASSED · H100 + RESULT TASK` on stdout;
- a mode-600 receipt with `DRY_RUN_OK`;
- the private log to show the two expected task keys; and
- no workspace upload, Jobs submission, or GPU request.

## Fresh integration gate

One fresh submitted run must establish the complete current workflow:

1. The parent Jobs graph shows the two named tasks.
2. `run_qwen_on_h100` succeeds first.
3. `show_verified_result` begins only after source success and also succeeds.
4. Selecting the result task and opening Output shows the formatted report.
5. The report’s source duration matches the H100 task, not the short CPU rendering task.
6. The displayed GPU name contains `H100` and is bound to `GPU_1xH100 × 1` in raw Jobs evidence.
7. Both generated answers match the durable result bound by the same MLflow run ID.
8. The receipt-based validator prints `PASS`.

Until that gate passes, describe the two-task UI as dry-run and locally validated, not measured end to end.

The July 15 evidence proved the H100 source, same-parent dependency, attempt-0 viewer validation, two generations, and independent validator `PASS`. Its formatted HTML was stored only after a CPU-only repair, so it does not satisfy the clean attempt-0 gate above for the currently checked-in viewer.

## Negative tests

The automated suite must reject:

- a native `ai_runtime_task` or any AIR version other than `0.1.0`;
- multiple or missing source tasks;
- task keys other than the two explicit names;
- an A10, multiple GPUs, or a different image;
- a result task without the source dependency;
- caller-supplied `source_compute`, result directory, or result filename;
- a result path that escapes its UC Volume directory;
- mismatched task run IDs, principals, or MLflow run IDs;
- an unverified or different existing viewer notebook;
- altered model inventory, revision, digest, or vLLM version;
- reachable public canary evidence;
- malformed responses, prose around exact output formats, control characters, or PII-like patterns; and
- any attempt to use only a generated typed Jobs output object when the required raw AIR fields were dropped.

## Interpretation

- A model-load or CUDA out-of-memory error is a model-fit failure.
- A missing file or hash mismatch is a staging failure.
- A non-DNS canary failure is inconclusive for the strict-egress criterion.
- A valid generation with a format-check failure proves inference occurred but fails the overall test.
- A blank source Output pane is expected with AIR `0.1.0`; it is not a failed inference result.
- A Succeeded badge on `show_verified_result` proves the CPU presentation task succeeded, not that it used an H100. The report’s separately labeled source evidence supports the H100 claim.
- The Lakebase prompt is a public-concept generation check, not a live Lakebase integration.
