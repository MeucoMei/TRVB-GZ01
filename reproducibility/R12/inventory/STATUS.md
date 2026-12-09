# R12 synchronization status

Recovered inventory: 65 original asset names. **61/65** have verified remote coverage (473585635 bytes by original name); 4 original payloads remain pending (586104160 bytes).

CG01F: all 37 parts committed, every remote part read back and SHA-256 verified; concatenated original ZIP SHA-256 matches the original. Payload commit: `bea61b1dc4ddfbebcbf60f1cb19cc4814b30dab5`.

See [remote_coverage.json](remote_coverage.json) for per-asset status and [the recovery script](../tools/reassemble_split_archives.py). Other prior assets retain their previous verification scope. No experiment was rerun or changed.
