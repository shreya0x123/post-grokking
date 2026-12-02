"""One codebase: 97-way output everywhere (train, detect, probe, swap, transplant).
Usage:  python unified_collapse.py --seed 6 --wd 1.0 --steps 6000
"""
import argparse, collections, copy, json, os
import numpy as np, torch, torch.nn as nn

P, D, H, L, FF = 97, 128, 4, 2, 512
PLUS, EQ, VOCAB = P, P + 1, P + 2          # 99 INPUT tokens, but only 97 OUTPUT classes
dev = "cuda" if torch.cuda.is_available() else "cpu"

class Net(nn.Module):
    def __init__(s, dropout=0.1):          # dropout rate reported in the manuscript
        super().__init__()
        s.tok = nn.Embedding(VOCAB, D)
        s.pos = nn.Parameter(torch.randn(4, D) / D**0.5)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            D, H, FF, dropout=dropout, activation="gelu", batch_first=True), L)
        s.out_proj = nn.Linear(D, P)       # 97 classes
    def feats(s, x): return s.enc(s.tok(x) + s.pos)[:, -1]
    def forward(s, x): return s.out_proj(s.feats(x))

def data(seed, frac=0.3):
    g = torch.Generator().manual_seed(seed)
    X = torch.tensor([[a, PLUS, b, EQ] for a in range(P) for b in range(P)])
    Y = torch.tensor([(a + b) % P for a in range(P) for b in range(P)])
    idx = torch.randperm(P * P, generator=g); n = int(frac * P * P)
    tr, te = idx[:n], idx[n:]
    return [t.to(dev) for t in (X[tr], Y[tr], X[te], Y[te], X, Y)]

@torch.no_grad()
def acc(m, x, y):
    m.eval(); return (m(x).argmax(-1) == y).float().mean().item()

def detect(steps, test_acc, drop=0.30, hi=0.99, rec_within=200):
    """Single rule for ALL seeds. Returns list of events."""
    ev, i = [], 1
    while i < len(steps):
        if test_acc[i-1] >= hi and test_acc[i-1] - test_acc[i] >= drop:
            j = i; rec = None
            while j < len(steps) and steps[j] - steps[i] <= rec_within:
                if test_acc[j] >= hi: rec = steps[j]; break
                j += 1
            end = j if rec else min(j, len(steps) - 1)
            ev.append(dict(onset=steps[i], min_acc=min(test_acc[i:end+1]), recovered_step=rec))
            i = end + 1
        else: i += 1
    return ev

def train(seed, wd, steps, out, lr=1e-3, ring=50, after=100, dropout=0.1):
    torch.manual_seed(seed)
    xtr, ytr, xte, yte, X, Y = data(seed)
    m = Net(dropout).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.999))
    buf = collections.deque(maxlen=ring); log = []; save_until = -1
    os.makedirs(out, exist_ok=True)
    for t in range(steps):
        m.train(); opt.zero_grad()
        loss = nn.functional.cross_entropy(m(xtr), ytr); loss.backward(); opt.step()
        # log EVERY step, same density for every seed
        te, tr = acc(m, xte, yte), acc(m, xtr, ytr)
        log.append((t, tr, te, loss.item()))
        sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        buf.append((t, sd))
        if t > 0 and log[-2][2] >= .99 and log[-2][2] - te >= .30 and t > save_until:
            for s_, d in buf: torch.save(d, f"{out}/step_{s_}.pt")   # PRE window
            save_until = t + after
        elif t <= save_until:
            torch.save(sd, f"{out}/step_{t}.pt")                     # POST window
    a = np.array(log)
    ev = detect(a[:, 0].astype(int).tolist(), a[:, 2].tolist())
    json.dump(dict(seed=seed, wd=wd, events=ev, n_events=len(ev)), open(f"{out}/summary.json", "w"), indent=1)
    np.save(f"{out}/log.npy", a)
    return ev

# ---------- mechanistic tests (same Net, 97 classes, TRAIN-ONLY probe fit) ----------
def load(path):
    m = Net().to(dev); m.load_state_dict(torch.load(path, map_location=dev)); return m.eval()

def fit_readout(h_tr, y_tr, steps=5000, lr=1e-2):
    r = nn.Linear(D, P).to(dev); o = torch.optim.AdamW(r.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        o.zero_grad(); nn.functional.cross_entropy(r(h_tr), y_tr).backward(); o.step()
    return r

@torch.no_grad()
def _h(m, x): return m.feats(x)

def readout_tests(pre_path, fail_path, seed):
    xtr, ytr, xte, yte, *_ = data(seed)
    pre, fail = load(pre_path), load(fail_path)
    res = {"fail_test": acc(fail, xte, yte)}
    sw = copy.deepcopy(fail); sw.out_proj.load_state_dict(pre.out_proj.state_dict())
    res["fail+pre_readout_test"] = acc(sw, xte, yte)
    r = fit_readout(_h(fail, xtr), ytr)                      # probe: train reps only
    with torch.no_grad(): res["fail_new_probe_test"] = (r(_h(fail, xte)).argmax(-1) == yte).float().mean().item()
    # same probe on PRE as control
    r2 = fit_readout(_h(pre, xtr), ytr)
    with torch.no_grad(): res["pre_new_probe_test"] = (r2(_h(pre, xte)).argmax(-1) == yte).float().mean().item()
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=6); ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--out", default=None)
    ap.add_argument("--dropout", type=float, default=0.1)
    a = ap.parse_args(); out = a.out or f"ckpt_wd{a.wd}_seed{a.seed}"
    ev = train(a.seed, a.wd, a.steps, out, dropout=a.dropout); print(json.dumps(ev, indent=1))
    for e in ev:   # run the probe on every transient event found, not just one
        o = e["onset"]
        try: print(o, readout_tests(f"{out}/step_{o-20}.pt", f"{out}/step_{o}.pt", a.seed))
        except FileNotFoundError: print(o, "checkpoint window missing")
