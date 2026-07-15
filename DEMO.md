# AIR H100 same-run results demo

## Audience and outcome

This customer-facing YouTube demo shows a 32B FP8 vision-language model running
on one Databricks AI Runtime H100 without public internet access during
inference. The viewer should leave understanding three things:

1. AIR can launch a short-lived H100 workload from a pinned custom image.
2. The model and durable evidence remain in Unity Catalog Volumes.
3. The completed inference and its readable result appear in one Databricks
   Jobs run, without browsing a Volume or opening raw JSON.

## Honest product boundary

The public implementation uses `databricks-air==0.1.0`. Its AIR source task can
have an empty **Output** pane even when inference succeeds. The submitted Jobs
run therefore contains exactly two ordered tasks:

1. `run_qwen_on_h100` is the AIR source task. It runs inference on one H100 and
   writes durable evidence to a Unity Catalog Volume.
2. `show_verified_result` is a dependent serverless CPU notebook task. It
   verifies the upstream Jobs metadata and durable result, then renders a
   camera-safe report in its own **Output** pane.

Both tasks belong to the same parent Jobs run. The second task did not use the
H100 and did not run the model. It exists because the pinned AIR CLI does not
surface the source process output in the Jobs UI.

## Architecture

```text
Cursor terminal
  -> public AIR CLI 0.1.0
  -> one Databricks Jobs run
       -> run_qwen_on_h100
            -> registered vLLM custom image
            -> one GPU_1xH100
            -> pinned model in UC Volume
            -> private result, trace, and summary in results Volume
       -> show_verified_result (depends on source success)
            -> serverless CPU notebook
            -> verifies source task state, compute, MLflow binding, and result
            -> displays the two answers and verification summary in Jobs Output
```

## Demo content

- Feature status: single-node AI Runtime is Public Preview; the AIR CLI,
  custom-image path, and `GPU_1xH100` accelerator option are Beta.
- Model: `Qwen/Qwen3-VL-32B-Instruct-FP8`
- Model revision: `4bf2c2f39c37c0fede78bede4056e1f18cdf8109`
- Image: `vllm/vllm-openai:v0.25.0`, published by the vLLM project
- Compute: `GPU_1xH100`, one GPU
- Prompts: synthetic public-product questions about Unity Catalog, Lakebase, and
  Delta Lake
- Network proof: an unallowlisted public DNS canary must be blocked
- Durable output: private evidence in a UC Volume; human-readable output in the
  dependent task of the same Jobs run

## Presentation and safety rules

- Use Databricks product names exactly and label preview or Beta features.
- Use the Databricks UI as the primary visual. Keep custom presentation styling
  restrained: white, charcoal, green for pass, and Databricks red accents.
- Never show a workspace hostname, URL bar, job or run ID, principal, Volume
  path, private receipt, raw result JSON, or terminal scrollback containing them.
- Always name the selected task before discussing its badge or duration.
- Never imply that `show_verified_result` ran inference or used a GPU.
- The cold open is captured from the fresh completed parent run after filming
  the result beats, then moved to 0:00 during editing.
- Do not launch an H100 run or stage or overwrite model files without explicit
  operator approval.

## Acceptance gate

The demo is ready only when local tests, Ruff, checksums, the non-GPU dry-run,
and the filming-sheet viewport checks pass. The workstation-specific filming
sheet is intentionally maintained outside this public repository. A real H100
submission remains a separate, explicit operator action. The final run must
show both tasks in one parent run and a readable verified report stored by
attempt 0 of `show_verified_result`, with no repair attempts.
