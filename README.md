# TRVB-GZ01

PX4/Gazebo validation of relocation-induced value bias in tube MPC.

## Reproduction status

This repository is being initialized. The original frozen controller source, RR references, initial states and archived trajectories are not present until separately committed and verified. Do not treat this README as evidence of completed simulations.

## Planned workflow

1. G0: Verify original controller source and frozen input hashes; reproduce archived linear experiments.
2. G1: Audit PX4/Gazebo state, attitude/thrust mapping and timing.
3. G2: Run engineering qualification with Original TMPC, RC-TMPC and feasible LQR projection.
4. Only after qualification, perform the frozen paired nonlinear validation.
