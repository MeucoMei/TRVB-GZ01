# R12 synchronization status

Recovered inventory: 65 original asset names. **42/65** have verified remote coverage (284196106 bytes by original name); 23 original payloads remain pending (775493689 bytes).

SIM01, Gazebo and RC-TMPC original archives are complete. The original Gazebo recovery ZIP has all 81 parts. The RC-TMPC G3 frozen input and CG01G R3 archive have identical size and SHA-256; both names are recoverable from the same Git blob objects. The historical archives and original JSON/CSV results remain preserved. See [remote_coverage.json](remote_coverage.json) for per-asset status and [the R12 recovery script](../tools/reassemble_split_archives.py) for split ZIP reconstruction. Verification uses remote Git tree blob IDs and byte sizes, against local-derived digests; a full clone restoration has not been run in this session. No experiment was rerun or changed.
