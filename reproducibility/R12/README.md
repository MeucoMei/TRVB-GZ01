# TRVB R12 reproducibility evidence

Partial synchronization of the recovered archive. This is not yet a complete replication release.

- `results/`: four original JSON artifacts from the initial commit, with verified blob hashes.
- `inventory/`: full 65-asset inventory, SHA-256 manifest and per-asset remote coverage.
- `extracted_tables/`: five readable CSV copies (814 data rows); parser serialization differs from original bytes, so these are not original payloads.
- `tools/upload_trvb_r12.py`: local GitHub CLI helper for an authenticated draft release; not executed here.
- Existing `archives/` entries: three relevant study archives have matching recorded SHA-256 and contiguous remote parts/size or matching whole-file size. No fresh byte-level reassembly check has been run in this batch.

The remaining original binary archive payloads require a separate binary-capable transfer. The manuscript source is not published in this evidence directory. No experimental results have been recomputed or changed.
