# Reproduction materials: 

This repository accompanies the paper **Evaluation and Checkpoint Scheduling for Brief Accuracy Collapse in Small Transformer Training**.

The notebook is written for researchers who have not seen the original experimental workspace. It explains the research question, task, model configuration, event definitions, replay methodology, metrics, interpretation and limitations before presenting code. It also distinguishes calculations recomputed from raw trajectories from summaries loaded from archived diagnostic CSVs.

## Start here

This is a focused reproduction package for the analyses supported by the nine archived WD=1.0 trajectories. It is suitable for publishing as a companion repository with the limitations below made visible; it is not a complete archive of every experiment or model checkpoint in the paper.

Open `Training_Dynamics_and_Reliability_Analysis.ipynb` and run it from top to bottom from the repository root. The primary trajectory-based analyses run using the archived WD=1.0 trajectories included in this repository. Optional checkpoint-level analyses require additional `.pt` files that are not included; these sections are clearly identified in the notebook. The notebook includes a section map and expected outputs.

### Local Jupyter

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

Open the notebook and run all cells in order.

### Regression tests

From the repository root, run the Table 5 phase-offset regression tests:

```bash
python -m unittest discover -s tests -v
```

### Google Colab

1. Open `Training_Dynamics_and_Reliability_Analysis.ipynb` in Google Colab.
2. Clone the repository into the Colab runtime:

   ```python
   !git clone https://github.com/shreya0x123/post-grokking.git
   %cd post-grokking
   ```

3. Install the dependencies:

   ```python
   !pip install -r requirements.txt
   ```

4. Run the notebook cells in order, ensuring the working directory is the repository root.
## Source notebooks and additional experiments

Two original development notebooks are preserved under `archive/development_notebooks/` for provenance. They are not the canonical reproduction workflow: they contain exploratory experiments, intermediate code, repeated/debugging cells and some settings that differ from the manuscript. The shorter notebook includes gradient-norm, skip-on-spike and clipping experiments; these are preserved as exploratory records and are not silently mixed into the paper's reported results. The longer notebook is a chronological research-development record and is not intended to run top-to-bottom. See `SOURCE_NOTEBOOK_AUDIT.md` for the integration decision and evidence labels.

For the manuscript's reported analyses, start with `Training_Dynamics_and_Reliability_Analysis.ipynb`.

## What is included

- `Training_Dynamics_and_Reliability_Analysis.ipynb` — reader-friendly reproduction notebook with context and interpretation.
- `archive/development_notebooks/` — unchanged source notebooks retained for provenance; not canonical reproduction notebooks.
- `SOURCE_NOTEBOOK_AUDIT.md` — explains which source material belongs to the paper workflow and which remains exploratory.
- `replay_tables.py` — phase-aware replay with one-alert-to-earliest-episode matching for Tables 3–4, and checkpoint exposure for Table 5 using **all** `s` phase offsets (not a 50-offset cap).
- `loss_monitoring_audit.py` — explicit audit of the paper's 50-step pre-onset training-loss comparison against quiet windows. It reports the stated arithmetic-mean baseline and a median-baseline sensitivity; see the scope notes below.
- `unified_collapse.py` — canonical 97-output-class Transformer, data generation, training and event detection.
- `analysis.py` — optional parameter-transplant, output-layer retraining and Fourier analysis. These analyses require selected `.pt` model checkpoint files, which are not included in this repository. Archived diagnostic results are provided separately in `mech_all_events.csv`.
- `ckpt_wd1.0_seed0/` … `ckpt_wd1.0_seed8/` — per-step `log.npy` trajectories and `summary.json` event summaries for the nine primary runs.
- `mech_all_events.csv` — saved event-level intervention and Fourier diagnostics for 14 abrupt events.
- `fresh_probe_per_event_original_run.csv` — saved fresh-probe values from the original run; initialization was not fixed per event.
- `checkpoint_manifest.csv` — selected PRE/FAIL/QUIET/POST checkpoint locations used for checkpoint-level analysis.
- `table3_replay.csv`, `table4_detector.csv`, `table5_checkpoint.csv` — archived reference outputs; the replay script regenerates them from the nine trajectories. Table 5 evaluates every phase offset; at `s=100` it contains 900 run–offset pairs and reports 25.7% with at least one degraded save (mean within-pair degraded-save share 0.69%).
- `Kamath_Brief_Accuracy_Collapse_Transformers.pdf` — the latest 12-page manuscript version associated with this package.

## Scientific scope and evidence levels

The primary replay analyses are recomputed from nine WD=1.0 per-step trajectories. These logs contain step, training accuracy, held-out test accuracy and training loss. The notebook independently recalculates abrupt events and threshold-based episodes, then calls `replay_tables.py` to reproduce the phase-aware evaluation replay, detector comparison and checkpoint-exposure simulation. For Table 5, every phase offset `0, ..., s−1` is evaluated, giving `9s` run–offset schedules for the nine trajectories.

The notebook's primary trajectory-based analyses, including event detection, evaluation replay, detector comparison and checkpoint-exposure simulation, can be run using the nine archived WD=1.0 trajectories included in this repository. The intervention and Fourier summaries are loaded from `mech_all_events.csv` and do not require model checkpoints. Optional checkpoint-level analyses require the selected `.pt` model checkpoint files, which are not included in this repository. Consequently, those analyses cannot be freshly recomputed from this package alone.

The repository contains only the nine primary WD=1.0 trajectories. It does not contain the raw logs for the complete weight-decay sweep (0.01, 0.1, 0.5 and 0.75); therefore it cannot independently regenerate the paper's full weight-decay comparison table.

## Optional full training rerun

To rerun one primary seed from the repository root:

```bash
python unified_collapse.py --seed 0 --wd 1.0 --steps 6000 --out reproduction_outputs/new_seed0
```

Repeat for seeds 0–8, using a distinct `--out` directory for each seed. The example writes to `reproduction_outputs/new_seed0` so it does not overwrite the archived reference logs. Different software versions and hardware can produce small numerical differences; bitwise-identical training is not promised.

## Interpretation and limitations

- The main experiment is one synthetic task (modular addition modulo 97) and one two-layer Transformer configuration.
- The replay is retrospective and in-sample: the same held-out trajectories define episodes and provide the monitored accuracy. It is not a live deployed monitor and does not use an independent validation stream.
- Phase offsets are repeated simulations on the same nine trajectories, not independent runs.
- Checkpoint exposure is measured for unconditional periodic saving. The notebook does not test validation-gated saving, best-checkpoint selection or infrastructure recovery.
- In Table 5, the run–offset exposure and saved-checkpoint fraction are different quantities. The implementation reports the mean of within-pair collapsed-checkpoint fractions for the latter.
- The full weight-decay sweep is not independently reproducible from this focused bundle.
- The loss-monitoring audit implements the written arithmetic-mean quiet-window baseline and reproduces the manuscript's reported median pre-onset/quiet ratio of 0.468 (range 0.274–1.557) to rounding. A separate median-baseline sensitivity gives 0.618 (range 0.385–2.189); this is not the paper's primary statistic.
- The CSV diagnostics are archived outputs, not a substitute for the selected model checkpoints.
- Intervention transplants are diagnostic and correlational; they do not establish a complete causal mechanism.
- The Fourier comparison measures similarity of the specified power spectra, not equivalence or difference of the underlying computation.
- The fresh linear-probe outputs are archived from the original run; the per-event initialization was not explicitly fixed.

Please consult the manuscript for the full methods, references and limitations. `REPRODUCIBILITY_SCOPE.md` records the checks performed and the remaining boundaries of this bundle. The repository has no license yet; add a license only after all authors agree on the permitted reuse terms. `CITATION.cff` provides basic software citation metadata.
