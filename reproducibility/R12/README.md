# TRVB R12 reproducibility evidence

Partial synchronization of recovered research evidence; not a complete replication release.

- `results/`: four original mathematical results/audit JSONs, Git blob verified.
- `studies/`: four original R12-A/B/C/D study reports, Git blob verified against their archived members.
- `original_tables/`: five byte-identical original experimental CSVs, 814 data rows. These supersede the normalized copies for exact data analysis.
- `extracted_tables/`: readable CSV copies, with parser normalization; retained separately.
- `inventory/`: complete 65-asset manifest, original SHA-256 values and verified/pending remote coverage.
- `tools/upload_trvb_r12.py`: authenticated local GitHub CLI draft-release uploader; not run remotely.
- Existing archive checks: all 11 Boundary parts and the complete Novelty ZIP match local original Git blob hashes; 52 existing P0P1 parts also match, with 11 parts missing.

Seven of 65 original assets are verified as covered, 58 pending. Individual members of pending study archives are not counted as complete archives. Full manuscript source is excluded from this evidence directory. No experimental results were recomputed or changed.
