# Architecture assets

The two `.drawio` files are the editable sources. Open them in [diagrams.net](https://www.diagrams.net/), then export matching SVG and PNG files after an edit. The repository commits all three formats so the README renders without a diagram-generation toolchain.

- `databricks-air-vllm-simple.*` is the video and README overview.
- `databricks-air-vllm-zero-egress.*` is a source-runtime-only detail view of
  the H100 task. It intentionally predates and omits the dependent CPU result
  task; use `databricks-air-vllm-simple.*` for the current complete two-task
  Jobs flow.

Current status context, checked against Databricks documentation and pinned CLI help on July 14–15, 2026: single-node AI Runtime is Public Preview, while the AIR CLI, custom Docker images for AIR CLI workloads, and the `GPU_1xH100` accelerator option are Beta. The overview graphic omits lifecycle labels so the video visual remains evergreen; this dated note and the repository README carry the disclosure.

Product and company marks in the diagrams identify the corresponding technologies. Those marks remain the property of their respective owners.
