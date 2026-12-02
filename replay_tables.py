"""Corrected phase-pooled replay with one-alert-to-first-episode matching.

Each individual alert is assigned to at most one episode: the earliest episode
that it matches. For an episode with multiple assigned alerts, its earliest alert
is used for delay. The rule implements the manuscript's stated convention that
an alert spanning multiple episodes is credited only to the first.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KS = (1, 2, 5, 10, 25, 50, 100)


def spans(mask):
    dd = np.diff(np.r_[0, np.asarray(mask, dtype=int), 0])
    starts = np.where(dd == 1)[0]
    ends = np.where(dd == -1)[0] - 1
    return list(zip(starts, ends))


def load_runs():
    runs = []
    for seed in range(9):
        path = ROOT / f"ckpt_wd1.0_seed{seed}" / "log.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing per-step log: {path}")
        a = np.load(path)
        if a.ndim != 2 or a.shape[1] < 4:
            raise ValueError(f"Unexpected log shape {a.shape}: {path}")
        test, loss = a[:, 2].astype(float), a[:, 3].astype(float)
        grok_idx = np.where(test >= 0.99)[0]
        if not len(grok_idx):
            raise ValueError(f"Seed {seed} never reaches 99% test accuracy")
        g = int(grok_idx[0])
        episodes = spans(np.r_[np.zeros(g, dtype=bool), test[g:] < 0.70])
        runs.append((seed, test, loss, g, episodes))
    return runs


def assign_interval_alerts(alerts, episodes):
    """Map each [alert_start, alert_end] span to earliest matching episode."""
    assigned = [[] for _ in episodes]
    unmatched = 0
    for ai, (bs, be) in enumerate(alerts):
        candidates = [ei for ei, (s, e) in enumerate(episodes)
                      if bs <= e and be >= s - 5]
        if candidates:
            ei = min(candidates, key=lambda j: episodes[j][0])
            assigned[ei].append((bs, be, ai))
        else:
            unmatched += 1
    return assigned, unmatched


def assign_point_alerts(alerts, episodes):
    """Map each point alert to earliest episode it can match."""
    assigned = [[] for _ in episodes]
    unmatched = 0
    for ai, alert in enumerate(alerts):
        candidates = [ei for ei, (s, e) in enumerate(episodes)
                      if alert >= s - 5 and alert <= e]
        if candidates:
            ei = min(candidates, key=lambda j: episodes[j][0])
            assigned[ei].append((int(alert), ai))
        else:
            unmatched += 1
    return assigned, unmatched


def table3(runs):
    rows = []
    for k in KS:
        for thr in (0.70, 0.90, 0.95):
            detected = total = unmatched = observed_steps = 0
            delays = []
            for seed, test, loss, g, episodes in runs:
                n = len(test)
                for phase in range(k):
                    idx = np.arange(phase, n, k)
                    obs = test[idx]
                    arm_candidates = np.where(obs >= 0.99)[0]
                    if not len(arm_candidates):
                        continue
                    j = int(arm_candidates[0])
                    idx, obs = idx[j:], obs[j:]
                    breaches = spans(obs < thr)
                    alerts = [(int(idx[s]), int(idx[e])) for s, e in breaches]
                    assigned, un = assign_interval_alerts(alerts, episodes)
                    unmatched += un
                    observed_steps += n - int(idx[0])
                    total += len(episodes)
                    for ei, hits in enumerate(assigned):
                        if hits:
                            detected += 1
                            # Earliest alert assigned to this episode.
                            bs = min(x[0] for x in hits)
                            delays.append(bs - int(episodes[ei][0]))
            rows.append({
                "interval_k": k,
                "threshold": int(thr * 100),
                "detection_percent": 100 * detected / total if total else np.nan,
                "median_delay_steps": float(np.median(delays)) if delays else np.nan,
                "unmatched_alerts_per_1000_steps": 1000 * unmatched / observed_steps if observed_steps else np.nan,
                "episode_phase_instances": total,
            })
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "table3_replay.csv", index=False)
    return df


def alert_times(kind, idx, acc, loss, k):
    if kind == "drop30":
        i = np.where((acc[:-1] >= 0.99) & (acc[:-1] - acc[1:] >= 0.30))[0] + 1
        return idx[i]
    if kind in ("below70", "below90"):
        thr = 0.70 if kind == "below70" else 0.90
        s = [x[0] for x in spans(acc < thr)]
        return idx[np.asarray(s, dtype=int)]
    if kind == "cusum":
        S, alarmed, out = 0.0, False, []
        for i, a in enumerate(acc):
            S = max(0.0, S + (1.0 - a) - 0.02)
            if S > 0.5 and not alarmed:
                out.append(int(idx[i]))
                alarmed = True
            if alarmed and a >= 0.99:
                S, alarmed = 0.0, False
        return np.asarray(out, dtype=int)
    if kind == "loss3x":
        w = max(5, 200 // k)
        med = pd.Series(loss).rolling(w, min_periods=w).median().shift(1).to_numpy()
        s = [x[0] for x in spans(np.nan_to_num(loss / med, nan=0.0) > 3)]
        return idx[np.asarray(s, dtype=int)]
    raise ValueError(kind)


def table4(runs):
    rows = []
    for kind in ("drop30", "below70", "below90", "cusum", "loss3x"):
        for k in (1, 10):
            detected = total = unmatched = steps = 0
            delays = []
            for seed, test, loss, g, episodes in runs:
                for phase in range(k):
                    idx = np.arange(phase, len(test), k)
                    obs, observed_loss = test[idx], loss[idx]
                    arm_candidates = np.where(obs >= 0.99)[0]
                    if not len(arm_candidates):
                        continue
                    j = int(arm_candidates[0])
                    idx, obs, observed_loss = idx[j:], obs[j:], observed_loss[j:]
                    alerts = alert_times(kind, idx, obs, observed_loss, k)
                    assigned, un = assign_point_alerts(alerts, episodes)
                    unmatched += un
                    steps += len(test) - int(idx[0])
                    total += len(episodes)
                    for ei, hits in enumerate(assigned):
                        if hits:
                            detected += 1
                            al = min(x[0] for x in hits)
                            delays.append(al - int(episodes[ei][0]))
            rows.append({
                "detector": kind,
                "interval_k": k,
                "detection_percent": 100 * detected / total if total else np.nan,
                "median_delay_steps": float(np.median(delays)) if delays else np.nan,
                "unmatched_alerts_per_1000_steps": 1000 * unmatched / steps if steps else np.nan,
                "episode_phase_instances": total,
            })
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "table4_detector.csv", index=False)
    return df


def table5(runs):
    """Simulate every phase offset (0, ..., interval - 1) for each run.

    This yields 9 * interval run-offset schedules for the nine primary runs.
    """
    rows = []
    for interval in (1, 10, 50, 100, 250, 500, 1000):
        any_collapsed = pairs = 0
        collapsed_shares = []
        for seed, test, loss, g, episodes in runs:
            for phase in range(interval):
                saved = np.arange(g + phase, len(test), interval)
                if not len(saved):
                    continue
                collapsed = test[saved] < 0.70
                any_collapsed += int(collapsed.any())
                pairs += 1
                collapsed_shares.append(float(collapsed.mean()))
        rows.append({
            "save_interval": interval,
            "run_offset_pairs_with_collapsed_checkpoint_percent": 100 * any_collapsed / pairs,
            "saved_checkpoints_collapsed_percent": 100 * float(np.mean(collapsed_shares)),
            "run_offset_pairs": pairs,
        })
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "table5_checkpoint.csv", index=False)
    return df


if __name__ == "__main__":
    runs = load_runs()
    print("Loaded", len(runs), "runs; episode counts:", [len(eps) for _, _, _, _, eps in runs])
    for name, df in (("TABLE 3 CORRECTED", table3(runs)), ("TABLE 4 CORRECTED", table4(runs)), ("TABLE 5", table5(runs))):
        print("\n" + name)
        print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
