"""Run:  python analysis.py mech   (transplants + readout + Fourier on ALL saved events)
        python analysis.py ctrl   (numerical control: CE computed in float64)
Needs unified_collapse.py in the same folder and ckpt_wd1.0_seed*/ from the 9-seed run."""
import glob, itertools, json, os, sys, copy
import numpy as np, pandas as pd, torch, torch.nn as nn
from unified_collapse import Net, data, acc, detect, P, D, H, dev

HD = D // H
sd_of = lambda p: torch.load(p, map_location=dev)
def model_from(sd):
    m = Net().to(dev); m.load_state_dict(sd); return m.eval()
def take(fail, pre, pred):                       # FAIL weights, but PRE where pred(key)
    return {k: (pre[k] if pred(k) else fail[k]).clone() for k in fail}
ATT = lambda l: (lambda k: k.startswith(f"enc.layers.{l}.self_attn"))
FFN = lambda l: (lambda k: k.startswith(f"enc.layers.{l}.linear"))

def head_swap(fail, pre, l, h):                  # one head: its Q,K,V rows + out-proj columns
    sd = {k: v.clone() for k, v in fail.items()}; p = f"enc.layers.{l}.self_attn."
    for j in range(3):
        r = slice(j * D + h * HD, j * D + (h + 1) * HD)
        sd[p + "in_proj_weight"][r] = pre[p + "in_proj_weight"][r]
        sd[p + "in_proj_bias"][r] = pre[p + "in_proj_bias"][r]
    c = slice(h * HD, (h + 1) * HD)
    sd[p + "out_proj.weight"][:, c] = pre[p + "out_proj.weight"][:, c]
    return sd

@torch.no_grad()
def fpower(sd, X):                               # addition-family (k,k) power, k=1..48
    h = model_from(sd).feats(X).view(P, P, D)
    ps = (torch.fft.fft2(h, dim=(0, 1)).abs() ** 2).sum(-1)
    return np.array([ps[k, k].item() for k in range(1, 49)])
def jac(a, b, k=10):
    A, B = set(np.argsort(a)[-k:]), set(np.argsort(b)[-k:]); return len(A & B) / len(A | B)
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

def readout_retrain(fail_sd, seed, steps=2000):
    """Retrain only out_proj on frozen FAIL representations.

    The optimizer settings match Section 3.4 of the current manuscript:
    AdamW, learning rate 1e-2, weight_decay=0, for 2,000 steps.
    The selected model-weight checkpoints are not included in the lightweight
    repository bundle, so this analysis cannot be rerun from that bundle alone.
    """
    xtr, ytr, xte, yte, *_ = data(seed); m = model_from(fail_sd)
    with torch.no_grad(): htr, hte = m.feats(xtr), m.feats(xte)
    head = copy.deepcopy(m.out_proj); o = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=0)
    for _ in range(steps):
        o.zero_grad(); nn.functional.cross_entropy(head(htr), ytr).backward(); o.step()
    with torch.no_grad(): return (head(hte).argmax(-1) == yte).float().mean().item()

def find_events(pattern="ckpt_wd1.0_seed*"):
    out = []
    for d in sorted(glob.glob(pattern)):
        if not os.path.exists(f"{d}/summary.json"): continue
        s = json.load(open(f"{d}/summary.json"))
        for e in s["events"]:
            o, rs = e["onset"], e["recovered_step"]
            ex = lambda t: os.path.exists(f"{d}/step_{t}.pt")
            rec = next((rs + k for k in (20, 10, 0) if rs and ex(rs + k)), None)
            if ex(o - 20) and ex(o) and ex(o - 49):
                out.append(dict(d=d, seed=s["seed"], onset=o, rec=rec))
            else: print("skip (checkpoints missing):", d, o)
    return out

def mech():
    rows = []
    for e in find_events():
        d, seed, o = e["d"], e["seed"], e["onset"]
        xtr, ytr, xte, yte, X, Y = data(seed)
        pre, fail = sd_of(f"{d}/step_{o-20}.pt"), sd_of(f"{d}/step_{o}.pt")
        ev = lambda sd: acc(model_from(sd), xte, yte)          # TEST accuracy everywhere
        r = dict(d=d, seed=seed, onset=o, pre=ev(pre), fail=ev(fail))
        r["pre_readout_only"] = ev(take(fail, pre, lambda k: k.startswith("out_proj")))
        r["att_both"] = ev(take(fail, pre, lambda k: ATT(0)(k) or ATT(1)(k)))
        r["ffn_both"] = ev(take(fail, pre, lambda k: FFN(0)(k) or FFN(1)(k)))
        r["encoder"] = ev(take(fail, pre, lambda k: not k.startswith("out_proj")))
        for a0, a1, f0, f1 in itertools.product([0, 1], repeat=4):   # 2^4 factorial
            pr = lambda k: (a0 and ATT(0)(k)) or (a1 and ATT(1)(k)) or (f0 and FFN(0)(k)) or (f1 and FFN(1)(k))
            r[f"A{a0}{a1}_F{f0}{f1}"] = ev(take(fail, pre, pr))
        hs = {(l, h): ev(head_swap(fail, pre, l, h)) for l in range(2) for h in range(H)}
        bh = max(hs, key=hs.get); r["best_head"], r["best_head_id"] = hs[bh], str(bh)
        r["readout_retrain"] = readout_retrain(fail, seed)
        pp, pf = fpower(pre, X), fpower(fail, X)
        r["J_fail"], r["C_fail"] = jac(pp, pf), cos(pp, pf)
        pb = fpower(sd_of(f"{d}/step_{o-49}.pt"), X)               # quiet-drift baseline
        r["J_base"], r["C_base"] = jac(pp, pb), cos(pp, pb)
        if e["rec"]:
            pr_ = fpower(sd_of(f"{d}/step_{e['rec']}.pt"), X)
            r["acc_rec"] = ev(sd_of(f"{d}/step_{e['rec']}.pt"))
            r["J_rec"], r["C_rec"] = jac(pp, pr_), cos(pp, pr_)
        rows.append(r); print(d, o, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)})
    df = pd.DataFrame(rows); df.to_csv("mech_all_events.csv", index=False)
    cols = ["pre", "fail", "pre_readout_only", "att_both", "ffn_both", "encoder", "best_head",
            "readout_retrain", "acc_rec", "J_base", "J_fail", "J_rec", "C_base", "C_fail", "C_rec"]
    print(f"\n=== {len(df)} events, {df.seed.nunique()} runs (TEST accuracy; mean [min,max]) ===")
    for c in cols:
        if c in df: print(f"{c:18s} {df[c].mean():.3f} [{df[c].min():.3f}, {df[c].max():.3f}]")
    print("att_both > ffn_both in", int((df.att_both > df.ffn_both).sum()), "of", len(df), "events")
    print("best single head < att_both in", int((df.best_head < df.att_both).sum()), "of", len(df))

def ctrl(seeds=(0, 1, 2), wd=1.0, steps=6000, mode="ce64"):
    """mode ce64: logits cast to float64 before cross-entropy (cheap). mode full64: whole model float64 (slow on T4)."""
    for seed in seeds:
        torch.manual_seed(seed); xtr, ytr, xte, yte, *_ = data(seed)
        m = Net().to(dev); m = m.double() if mode == "full64" else m
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd, betas=(0.9, 0.999)); log = []
        for t in range(steps):
            m.train(); opt.zero_grad(); lg = m(xtr)
            nn.functional.cross_entropy(lg.double() if mode == "ce64" else lg, ytr).backward(); opt.step()
            log.append(acc(m, xte, yte))
        ev = detect(list(range(steps)), log)
        base = json.load(open(f"ckpt_wd{wd}_seed{seed}/summary.json"))["events"]
        print(f"seed {seed} [{mode}] control events: {[(e['onset'], round(e['min_acc'], 2), e['recovered_step']) for e in ev]}")
        print(f"seed {seed} [baseline fp32] events: {[(e['onset'], round(e['min_acc'], 2), e['recovered_step']) for e in base]}")

if __name__ == "__main__":
    {"mech": mech, "ctrl": ctrl}[sys.argv[1]]()
