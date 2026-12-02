"""Audit the manuscript's 50-step pre-onset training-loss comparison.

The manuscript describes quiet windows as non-overlapping 50-step windows from
post-grokking stretches where held-out accuracy is at least 99%, with windows
that overlap an abrupt collapse event excluded. This script implements that
rule as follows:

* A run's post-grokking region begins at its first test-accuracy value >= 0.99.
* Quiet spans are contiguous steps with test accuracy >= 0.99, excluding each
  abrupt event from onset through recovered_step (inclusive).
* Within each quiet span, consecutive non-overlapping 50-step windows are
  anchored at the beginning of that span. Incomplete tail windows are dropped.
* Each event's pre-onset loss is the mean over [onset - 50, onset).
* The manuscript's stated baseline-mean interpretation uses the arithmetic
  mean of the quiet-window means; a median-baseline sensitivity is also
  reported because the manuscript's reported median ratio (~0.62) is closer to
  that interpretation in this bundle.

This is an auditable implementation of the written method, not proof that it
matches the original analysis script. Compare its outputs with the manuscript
before claiming exact reproduction.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WINDOW = 50
QUIET_THRESHOLD = 0.99


def spans(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive [start, end] spans of True values."""
    mask = np.asarray(mask, dtype=bool)
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def audit_run(run_dir: Path, window: int = WINDOW) -> tuple[list[dict], dict]:
    log_path = run_dir / "log.npy"
    summary_path = run_dir / "summary.json"
    if not log_path.exists() or not summary_path.exists():
        raise FileNotFoundError(f"Expected log.npy and summary.json in {run_dir}")

    log = np.load(log_path)
    if log.ndim != 2 or log.shape[1] < 4:
        raise ValueError(f"Unexpected log shape {log.shape} in {log_path}")
    steps = log[:, 0].astype(int)
    test = log[:, 2].astype(float)
    loss = log[:, 3].astype(float)
    if len(steps) == 0 or not np.all(np.diff(steps) == 1):
        raise ValueError(f"Steps must be consecutive integers in {log_path}")

    grok = np.flatnonzero(test >= QUIET_THRESHOLD)
    if not len(grok):
        raise ValueError(f"No >=99% test-accuracy step in {log_path}")
    grok_step = int(steps[grok[0]])

    metadata = json.loads(summary_path.read_text())
    events = metadata.get("events", [])
    quiet = (steps >= grok_step) & (test >= QUIET_THRESHOLD)
    for event in events:
        onset = int(event["onset"])
        recovered = event.get("recovered_step")
        end = int(recovered) if recovered is not None else onset
        quiet &= ~((steps >= onset) & (steps <= end))

    quiet_means: list[float] = []
    quiet_windows: list[dict] = []
    for start_idx, end_idx in spans(quiet):
        # Anchor non-overlapping windows at the beginning of each contiguous quiet span.
        for start in range(start_idx, end_idx - window + 2, window):
            stop = start + window
            vals = loss[start:stop]
            if len(vals) != window:
                continue
            mean_loss = float(vals.mean())
            quiet_means.append(mean_loss)
            quiet_windows.append({
                "seed": int(metadata["seed"]),
                "window_start_step": int(steps[start]),
                "window_end_step_exclusive": int(steps[stop - 1] + 1),
                "quiet_window_mean_loss": mean_loss,
            })

    if not quiet_means:
        raise ValueError(f"No full {window}-step quiet windows in {run_dir}")
    baseline_mean = float(np.mean(quiet_means))
    baseline_median = float(np.median(quiet_means))
    threshold_95 = float(np.percentile(quiet_means, 95))

    event_rows: list[dict] = []
    seed = int(metadata["seed"])
    for event_no, event in enumerate(events, start=1):
        onset = int(event["onset"])
        start = onset - window
        if start < 0:
            raise ValueError(f"Event {onset} lacks {window} pre-onset steps in {run_dir}")
        # Log rows are consecutive and begin at step 0, so step values are row indices.
        pre = loss[start:onset]
        if len(pre) != window:
            raise ValueError(f"Incomplete pre-onset window for seed {seed}, onset {onset}")
        pre_mean = float(pre.mean())
        event_rows.append({
            "seed": seed,
            "event_number": event_no,
            "onset_step": onset,
            "pre_onset_window_start": start,
            "pre_onset_window_end_exclusive": onset,
            "pre_onset_mean_loss": pre_mean,
            "quiet_window_count": len(quiet_means),
            "quiet_baseline_mean": baseline_mean,
            "quiet_baseline_median_sensitivity": baseline_median,
            "quiet_window_mean_95th_percentile": threshold_95,
            "ratio_to_quiet_baseline_mean": pre_mean / baseline_mean,
            "ratio_to_quiet_baseline_median": pre_mean / baseline_median,
            "exceeds_quiet_window_95th_percentile": bool(pre_mean > threshold_95),
        })

    run_summary = {
        "seed": seed,
        "grokking_step": grok_step,
        "quiet_window_count": len(quiet_means),
        "quiet_baseline_mean": baseline_mean,
        "quiet_baseline_median": baseline_median,
        "quiet_window_mean_95th_percentile": threshold_95,
    }
    return event_rows, {"run": run_summary, "quiet_windows": quiet_windows}


def run_audit(root: Path = ROOT, output_dir: Path | None = None):
    """Return (event-level audit, summary audit); optionally write CSV outputs."""
    root = Path(root)
    event_rows: list[dict] = []
    run_rows: list[dict] = []
    quiet_rows: list[dict] = []
    for seed in range(9):
        run_dir = root / f"ckpt_wd1.0_seed{seed}"
        rows, details = audit_run(run_dir)
        event_rows.extend(rows)
        run_rows.append(details["run"])
        quiet_rows.extend(details["quiet_windows"])

    events_df = pd.DataFrame(event_rows).sort_values(["seed", "onset_step"])
    runs_df = pd.DataFrame(run_rows).sort_values("seed")
    quiet_df = pd.DataFrame(quiet_rows).sort_values(["seed", "window_start_step"])

    summary_rows = []
    for label, col in (
        ("ratio_to_quiet_baseline_mean", "ratio_to_quiet_baseline_mean"),
        ("ratio_to_quiet_baseline_median_sensitivity", "ratio_to_quiet_baseline_median"),
    ):
        values = events_df[col].to_numpy(dtype=float)
        summary_rows.append({
            "ratio_definition": label,
            "events": len(values),
            "median_ratio": float(np.median(values)),
            "minimum_ratio": float(np.min(values)),
            "maximum_ratio": float(np.max(values)),
            "events_above_quiet_window_95th_percentile": int(
                events_df["exceeds_quiet_window_95th_percentile"].sum()
            ),
        })
    summary_df = pd.DataFrame(summary_rows)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        events_df.to_csv(output_dir / "loss_monitoring_event_audit.csv", index=False)
        summary_df.to_csv(output_dir / "loss_monitoring_summary_audit.csv", index=False)
        runs_df.to_csv(output_dir / "loss_monitoring_run_baselines_audit.csv", index=False)
        quiet_df.to_csv(output_dir / "loss_monitoring_quiet_windows_audit.csv", index=False)
    return events_df, summary_df, runs_df, quiet_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root containing ckpt_wd1.0_seed*/")
    parser.add_argument("--out", type=Path, default=ROOT / "loss_monitoring_audit_outputs")
    args = parser.parse_args()
    events, summary, runs, quiet = run_audit(args.root, args.out)
    print("Event-level audit:")
    print(events.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nSummary:")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nWrote audit CSVs to: {args.out}")
    print("\nCompare these values with the manuscript before claiming exact reproduction.")


if __name__ == "__main__":
    main()
