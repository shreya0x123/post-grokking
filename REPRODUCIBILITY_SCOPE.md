# Reproducibility scope and release checks

Audit date: 11 November 2026

## Checks completed for this bundle

- The nine archived WD=1.0 trajectory folders are present, each with `log.npy` and `summary.json`.
- The notebook's event checks are designed to recompute 14 abrupt events and 23 sub-70% episodes from those trajectories.
- `replay_tables.py` evaluates every phase offset for each evaluation or checkpoint interval. For Table 5, the schedule count is `9 × interval`; at a 100-step interval this is 900 run–offset schedules and 25.7% contain at least one sub-70% checkpoint.
- The generated Table 3 and Table 4 replay values agree with the manuscript's tabulated values to rounding.
- The loss audit implements the arithmetic-mean quiet-window baseline stated in the manuscript and returns a median ratio of 0.4678 (reported as 0.468) and range 0.2742–1.5574 (reported as 0.274–1.557); zero of 14 pre-onset windows exceed the per-run 95th-percentile threshold.
- The current manuscript's output-layer retraining settings agree with `analysis.py`: AdamW, 2,000 steps, learning rate `1e-2`, weight decay `0`, betas `(0.9, 0.999)`, and epsilon `1e-8`.
- The Table 5 regression suite passes all three tests, and the Python scripts compile.

## What this bundle does not independently reproduce

1. **Full weight-decay sweep:** raw per-step logs for WD 0.01, 0.1, 0.5 and 0.75 are not included. The full Table 2 comparison cannot be independently regenerated from this ZIP.
2. **Checkpoint-level interventions and Fourier analysis:** the ZIP contains archived event-level CSVs and a checkpoint manifest, but no selected `.pt` model weights. The 95.8% existing-output-layer retraining result and other interventions are therefore archived outputs here, not freshly rerun from weights.
3. **Fresh linear probe:** the 14 per-event values are archived original-run outputs; per-event initialization was not independently fixed.
4. **Independent monitoring validation:** evaluation replay is retrospective and uses the same held-out trajectories to define episodes and evaluate detections. Phase offsets are repeated schedules over the same nine runs, not independent training runs.
5. **Software/hardware identity:** full training reruns may vary across PyTorch versions and hardware. The repository does not promise bitwise-identical retraining.

## Before inviting external reuse

- Attach the selected `.pt` checkpoint archive to a GitHub Release and add its exact URL to the README if checkpoint-level reruns are to be supported.
- Add raw logs for the remaining weight-decay settings if the full weight-decay sweep is to be independently reproducible.
- Add a license only after all authors approve the code and data reuse terms. No license is included in this package.

The bundle is a focused reproduction companion for the nine WD=1.0 trajectories and replay analyses. It should not be described as a complete reproduction of every experiment in the paper.
