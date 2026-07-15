# Demo task ledger

The workstation-specific filming deck referenced below is a production asset
and is intentionally not part of this public repository.

## Complete

- [x] Pin the model revision, file manifest, image, and linux/amd64 digest.
- [x] Keep model staging separate from the zero-public-egress AIR run.
- [x] Verify the model, H100 identity, generated answers, and blocked canary in
      the runtime result.
- [x] Confirm that the published AIR CLI `0.1.0` can leave the source task Output
      pane blank.
- [x] Reject the unpublished AIR prerelease as a public demo dependency.
- [x] Build a same-parent-run launcher with `run_qwen_on_h100` followed by
      `show_verified_result`.
- [x] Make the dependent CPU task independently validate upstream Jobs metadata
      and the durable result before rendering readable output.
- [x] Make dry-run prove the two-task payload without creating a Jobs run,
      requesting a GPU, or uploading the viewer notebook.
- [x] Preserve private receipts, URLs, IDs, logs, and raw JSON outside the camera
      path.
- [x] Preserve the viewer's HTML as the final Output result instead of replacing
      it with a `notebook.exit` receipt; cover that behavior with a regression
      test.
- [x] Simplify the 11-beat filming deck to SAY, SHOW, RUN/DO, and PASS/NEXT,
      with detailed recovery guidance kept in off-camera appendices.
- [x] Add an in-script ACTION NOW marker to every beat so narration pauses at
      the exact run, point, show, or hold moment and then resumes.

## Final local gates

- [x] Remove every stale prerelease, native-output, separate companion-job, and
      manual-JSON instruction from the repository and filming materials.
- [x] Rewrite all 11 filming beats and appendices around the same parent run.
- [x] Replace outdated screenshot references with explicit fresh-run capture
      instructions or honest labeled references.
- [x] Regenerate `SHA256SUMS` after the final documentation and filming changes.
- [x] Re-run the full unit-test, Ruff, checksum, and HTML viewport gates.

## Historical integration evidence

- [x] Submit one fresh H100 run with a new idempotency key.
- [x] Confirm `run_qwen_on_h100` succeeds on attempt 0 and the first
      `show_verified_result` attempt validates the source evidence.
- [x] Confirm the fresh run reused the existing 18-file snapshot without a
      staging, upload, or overwrite step; all 18 hashes passed before load.
- [x] Run the independent post-run validator and receive `PASS`.
- [x] Use CPU-only historical recovery, without rerunning H100, to store HTML
      containing the H100 proof and both actual generated answers; attempts
      1–2 failed and attempt 3 succeeded.
- [ ] Run the checked-in viewer in one fresh parent run and confirm attempt 0
      stores the HTML with no repair history before claiming a clean current
      end-to-end UI pass.

## Remaining filming checks

- [ ] Open the live `show_verified_result` page, hide notebook code, and confirm
      the complete Output report is framed cleanly.
- [ ] Capture the completed result page for Beats 8, 10, and 11 and reuse the
      report-top frame as the Beat 1 cold open in editing.
