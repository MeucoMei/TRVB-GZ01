# TRVB R12 reproducibility evidence

Partial synchronization of the recovered original inventory, not a complete replication release. Verified original-asset name coverage: **42/65**; 23 original payloads remain.

- `original_archives/`: byte-verified original ZIP study packages.
- `../../archives/parts/`: historical and R12 split archives, including all SIM01, Gazebo and RC-TMPC split packages. Split archives can be restored with `tools/reassemble_split_archives.py` (run from a clone); manifests are in `inventory/parts/`. Historical split archives use their original reassembly script.
- `studies/`: original study reports.
- `results/`, `original_tables/`: original JSON and CSV results.
- `extracted_tables/`: readable CSV copies; serialization can differ from original bytes.
- `inventory/`: original asset manifest, SHA-256 and [remote coverage](inventory/remote_coverage.json).
- `tools/upload_trvb_r12.py`: local authenticated GitHub CLI draft-release helper.

Historical files and failed/undecided results are retained. The CG01G R3 and RC-TMPC G3 archives have byte-identical payloads; both original names are preserved. No results were recomputed or changed. Full manuscript source is not published in this evidence directory. Full remote-clone restoration has not yet been run in this session.
