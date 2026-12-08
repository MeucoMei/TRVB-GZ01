# TRVB R12 reproducibility evidence

Partial synchronization of the recovered archive. This is not yet a complete replication release.

- `results/`: four original JSON artifacts from the initial commit, with verified blob hashes.
- `inventory/`: full 65-asset inventory, SHA-256 manifest and per-asset remote coverage.
- `extracted_tables/`: five readable CSV copies (814 data rows); parser serialization differs from original bytes, so these are not original payloads.
- `tools/upload_trvb_r12.py`: local GitHub CLI helper for an authenticated draft release; not executed here.
- Existing `archives/`: two study archives match the recorded SHA-256 and remote layout/size; fresh byte-level reassembly was not performed. A third archive, `TRVB_P0P1_Reproducible_Study.zip`, has only 52 of the expected 63 parts, with 10,775,988 bytes missing. It is incomplete and remains pending.

Of the 65 original assets, four original JSON files were uploaded and two historical archive layouts qualify; 59 original assets remain pending, including the incomplete archive. The remaining original binary archive payloads require a separate binary-capable transfer. The manuscript source is not published in this evidence directory. No experimental results have been recomputed or changed.
