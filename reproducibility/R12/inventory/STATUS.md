# R12 synchronization status

Recovered inventory: 65 original asset names. **59/65** have verified remote coverage (403673192 bytes by original name); 6 original payloads remain pending (656016603 bytes).

See [remote_coverage.json](remote_coverage.json) for per-asset status and [the recovery script](../tools/reassemble_split_archives.py). Verification uses Git tree blob IDs and byte sizes against local-derived digests; full clone restoration is not yet tested. No experiment was rerun or changed.
