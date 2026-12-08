# R12 synchronization status

Recovered inventory: 65 original asset names. **53/65** have verified remote coverage (342597239 bytes by original name); 12 original payloads remain pending (717092556 bytes).

SIM01, Gazebo, RC-TMPC, CG01M and CG01MO original archives are complete. CG01MO includes the core, closed-loop, corrected boundary, generalization, both retained R1 and all three historical R2 datasets. The RC-TMPC G3 frozen input and CG01G R3 archive have identical size and SHA-256; both names are recoverable using the same Git blob objects. Historical files and original JSON/CSV results remain preserved. See [remote_coverage.json](remote_coverage.json) for per-asset status and [the R12 recovery script](../tools/reassemble_split_archives.py) for split ZIP reconstruction. Verification uses remote Git tree blob IDs and byte sizes against local-derived digests; a full clone restoration has not been run in this session. No experiment was rerun or changed.
