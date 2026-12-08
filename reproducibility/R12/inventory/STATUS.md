# R12 synchronization status

The inventory and SHA-256 manifest describe the recovered local archive set, not files already present on GitHub. The four exact JSON artifacts in `../results/` were synchronized in the initial commit. The archive payloads (ZIP files, raw trajectories, source packages) remain pending. The upload helper is intended for an authenticated local GitHub CLI session and creates a draft release; it has not run here. Original archive bytes must be retained and verified against the manifest. No new experimental results have been generated.
