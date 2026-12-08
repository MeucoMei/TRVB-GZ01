# R12 synchronization status

Recovered inventory: 65 original asset names. **55/65** have verified remote coverage (351836709 bytes by original name); 10 original payloads remain pending (707853086 bytes).

SIM01, Gazebo, RC-TMPC, CG01G, CG01M, CG01MO, Theory01, and Theory02 original archives are complete. The RC-TMPC G3 frozen input and CG01G R3 archive have identical size and SHA-256; both names are recoverable using the same Git blob objects. Historical files and original JSON/CSV results remain preserved. See [remote_coverage.json](remote_coverage.json) for per-asset status and [the recovery script](../tools/reassemble_split_archives.py). Verification uses Git tree blob IDs and byte sizes against local-derived digests; full clone restoration is not yet tested. No experiment was rerun or changed.
