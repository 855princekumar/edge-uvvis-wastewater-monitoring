#!/usr/bin/env python3
"""CNN training audit (revision for Next Chemical Engineering, reviewer comment on CNN training).

Question: is the gap between PLS and the compact 1D-CNN caused by sub-optimal training (fixed 60 epochs,
no early stopping) or by the model family and the data size?

All variants use the same data, preprocessing (Savitzky-Golay + SNV, 215 channels), outer folds
(random 5-fold, seed 42; time-blocked 5-fold = contiguous periods) and training-fold standardisation
as the published results. Targets are standardised with training-fold statistics.

Variants (all hyperparameters chosen on an inner validation split of the training fold only:
random 20% under random CV, the most recent 20% of the training period under blocked CV):
  published   : the published compact CNN (global average pooling head), Adam lr 1e-3, weight decay 1e-4,
                dropout 0.2, batch 32, fixed 60 epochs (reproduces the paper)
  es          : the same network and settings, with early stopping (max 300 epochs, patience 30 on the
                inner validation MSE); the selected epoch count is used to refit on the full training fold
  es_search   : the same network family, early stopping and a random search of 12 settings
                (lr, weight decay, dropout, width, batch size)
  pos_search  : a compact CNN whose head keeps wavelength position (flatten instead of global average
                pooling), early stopping and a random search of 8 settings
  linear_nn   : a single dense layer (215 -> 1) trained by Adam with early stopping and weight decay
                selected from 6 settings; a gradient-trained linear model, as a capacity reference
Final models are refitted on the full outer training fold with three seeds (42, 43, 44); fold metrics are
the mean over seeds. PLS is refitted per fold with the pipeline's fit_pls (inner CV for latent variables).

Usage (repo root):
  python validation/cnn_training_audit.py data/raw/extracted results/validation_nxcen --target nh4 --scheme blocked
"""
import argparse, itertools, json, logging, sys, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_experiment as RE

SPACE = {"lr": (3e-4, 1e-3, 3e-3), "wd": (1e-5, 1e-4, 1e-3, 1e-2), "dropout": (0.0, 0.2, 0.5),
         "width": (1, 2), "batch": (16, 32)}
_ALL = [dict(zip(SPACE, v)) for v in itertools.product(*SPACE.values())]
_rng = np.random.default_rng(0)
GAP_SEARCH = [_ALL[i] for i in _rng.choice(len(_ALL), 12, replace=False)]
POS_SEARCH = [_ALL[i] for i in _rng.choice(len(_ALL), 8, replace=False)]
LIN_SEARCH = [{"lr": lr, "wd": wd, "dropout": 0.0, "width": 1, "batch": 32} for lr in (1e-3, 3e-3) for wd in (1e-4, 1e-3, 1e-2)]
PUBLISHED = {"lr": 1e-3, "wd": 1e-4, "dropout": 0.2, "width": 1, "batch": 32}
MAX_EP, PATIENCE, SEEDS = 300, 30, (42, 43, 44)


def build(kind, n_in, cfg, seed):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    w = lambda c: int(c * cfg["width"])
    if kind == "gap":    # published architecture (global average pooling)
        return nn.Sequential(nn.Conv1d(1, w(16), 7, padding=3), nn.ReLU(), nn.BatchNorm1d(w(16)), nn.MaxPool1d(2),
                             nn.Conv1d(w(16), w(32), 5, padding=2), nn.ReLU(), nn.BatchNorm1d(w(32)), nn.MaxPool1d(2),
                             nn.Conv1d(w(32), w(64), 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
                             nn.Flatten(), nn.Linear(w(64), 32), nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(32, 1))
    if kind == "pos":    # position-preserving head
        L = (n_in // 2) // 2
        return nn.Sequential(nn.Conv1d(1, w(8), 7, padding=3), nn.ReLU(), nn.BatchNorm1d(w(8)), nn.MaxPool1d(2),
                             nn.Conv1d(w(8), w(16), 5, padding=2), nn.ReLU(), nn.BatchNorm1d(w(16)), nn.MaxPool1d(2),
                             nn.Conv1d(w(16), 8, 3, padding=1), nn.ReLU(),
                             nn.Flatten(), nn.Linear(8 * L, 32), nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(32, 1))
    if kind == "lin":
        return nn.Sequential(nn.Flatten(), nn.Linear(n_in, 1))
    raise ValueError(kind)


def train(kind, Xtr, ytr, cfg, seed, epochs, Xval=None, yval=None):
    """Train; with validation data, early-stop and return (model, best_epoch, best_val_mse)."""
    import torch, torch.nn as nn
    net = build(kind, Xtr.shape[1], cfg, seed)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); lossf = nn.MSELoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32).unsqueeze(1); yt = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    if Xval is not None:
        Xv = torch.tensor(Xval, dtype=torch.float32).unsqueeze(1); yv = torch.tensor(yval, dtype=torch.float32).unsqueeze(1)
    n, bs = len(yt), min(cfg["batch"], len(yt)); g = torch.Generator().manual_seed(seed)
    best, best_ep, best_state, wait = np.inf, 0, None, 0
    for ep in range(1, epochs + 1):
        net.train(); perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            opt.zero_grad(); lossf(net(Xt[idx]), yt[idx]).backward(); opt.step()
        if Xval is not None:
            net.eval()
            with torch.no_grad(): v = float(lossf(net(Xv), yv))
            if v < best - 1e-6:
                best, best_ep, wait = v, ep, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE: break
    if Xval is not None and best_state is not None: net.load_state_dict(best_state)
    return net, best_ep, best


def predict(net, X):
    import torch
    net.eval()
    with torch.no_grad(): return net(torch.tensor(X, dtype=torch.float32).unsqueeze(1)).numpy().ravel()


def n_params(kind, n_in, cfg):
    return int(sum(p.numel() for p in build(kind, n_in, cfg, 0).parameters()))


def run_variant(kind, search, Xi, yi, Xiv, yiv, Xtr, ytr_s, Xva, ys, early):
    """Select a setting on the inner split, refit on the full training fold with three seeds."""
    if early:
        scored = []
        for cfg in search:
            _, ep, v = train(kind, Xi, yi, cfg, 42, MAX_EP, Xiv, yiv)
            scored.append((v, ep, cfg))
        v, ep, cfg = min(scored, key=lambda t: t[0]); ep = max(ep, 5)
    else:
        cfg, ep, v = search[0], 60, float("nan")
    preds = []
    for s in SEEDS:
        net, _, _ = train(kind, Xtr, ytr_s, cfg, s, ep)
        preds.append(ys.inverse_transform(predict(net, Xva).reshape(-1, 1)).ravel())
    return preds, {"cfg": cfg, "epochs": int(ep), "inner_val_mse": float(v)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("data_root"); ap.add_argument("out_dir")
    ap.add_argument("--target", required=True); ap.add_argument("--scheme", choices=("random", "blocked"), required=True)
    ap.add_argument("--variants", default="published,es,es_search,pos_search,linear_nn")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    import torch; torch.set_num_threads(a.threads)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    la = argparse.Namespace(targets=a.target, target=None, join_tol="5min", smooth=True, snv=True, spectral_only=True)
    runs = RE.load_eawag(Path(a.data_root), la, logging.getLogger("x"))
    assert len(runs) == 1, [r["target"] for r in runs]
    tname = runs[0]["target"]; X = RE.preprocess(runs[0]["X"], la); y = np.asarray(runs[0]["y"], float)
    variants = a.variants.split(","); blocked = a.scheme == "blocked"
    spec = {"published": ("gap", [PUBLISHED], False), "es": ("gap", [PUBLISHED], True), "es_search": ("gap", GAP_SEARCH, True),
            "pos_search": ("pos", POS_SEARCH, True), "linear_nn": ("lin", LIN_SEARCH, True)}
    kf = KFold(5, shuffle=False) if blocked else KFold(5, shuffle=True, random_state=42)
    res = {"target": tname, "scheme": a.scheme, "n": int(len(y)), "n_channels": int(X.shape[1]), "max_epochs": MAX_EP,
           "patience": PATIENCE, "seeds": SEEDS, "gap_search": GAP_SEARCH, "pos_search": POS_SEARCH, "lin_search": LIN_SEARCH,
           "params": {"published_gap_w1": n_params("gap", X.shape[1], PUBLISHED), "pos_w1": n_params("pos", X.shape[1], PUBLISHED),
                      "pos_w2": n_params("pos", X.shape[1], {**PUBLISHED, "width": 2}), "gap_w2": n_params("gap", X.shape[1], {**PUBLISHED, "width": 2}),
                      "linear": n_params("lin", X.shape[1], PUBLISHED)}, "folds": []}
    t0 = time.time()
    for fi, (tr, va) in enumerate(kf.split(X)):
        sc = StandardScaler().fit(X[tr]); Xtr, Xva = sc.transform(X[tr]), sc.transform(X[va])
        ys = StandardScaler().fit(y[tr].reshape(-1, 1)); ytr_s = ys.transform(y[tr].reshape(-1, 1)).ravel()
        ntr = len(tr); cut = int(0.8 * ntr)
        if blocked: itr, iva = np.arange(cut), np.arange(cut, ntr)
        else: perm = np.random.default_rng(fi).permutation(ntr); itr, iva = perm[:cut], perm[cut:]
        isc = StandardScaler().fit(X[tr][itr]); Xi, Xiv = isc.transform(X[tr][itr]), isc.transform(X[tr][iva])
        iys = StandardScaler().fit(y[tr][itr].reshape(-1, 1))
        yi, yiv = iys.transform(y[tr][itr].reshape(-1, 1)).ravel(), iys.transform(y[tr][iva].reshape(-1, 1)).ravel()
        p, nc = RE.fit_pls(Xtr, y[tr], 42, blocked=blocked)
        fold = {"fold": fi + 1, "n_val": int(len(va)), "pls_lv": int(nc), "PLS": RE.metrics(y[va], p.predict(Xva).ravel())}
        for vname in variants:
            kind, search, early = spec[vname]
            preds, info = run_variant(kind, search, Xi, yi, Xiv, yiv, Xtr, ytr_s, Xva, ys, early)
            per_seed = [RE.metrics(y[va], pr) for pr in preds]
            fold[vname] = {k: float(np.mean([m[k] for m in per_seed])) for k in ("R2", "RMSE", "MAE", "RPD")}
            fold[vname]["R2_seeds"] = [m["R2"] for m in per_seed]
            fold[vname]["ensemble"] = RE.metrics(y[va], np.mean(preds, 0))
            fold[vname]["selected"] = info
            print(tname, a.scheme, fi + 1, vname, f"R2={fold[vname]['R2']:.3f} PLS={fold['PLS']['R2']:.3f}", info, f"{time.time() - t0:.0f}s", flush=True)
        res["folds"].append(fold)
        json.dump(res, open(out / f"cnn_audit_{a.target}_{a.scheme}.json", "w"), indent=1)
    summ = {}
    for m in ["PLS"] + variants:
        summ[m] = {k: {"mean": float(np.mean([f[m][k] for f in res["folds"]])), "sd": float(np.std([f[m][k] for f in res["folds"]]))}
                   for k in ("R2", "RMSE", "MAE", "RPD")}
        if m != "PLS": summ[m]["folds_pls_better"] = int(sum(f["PLS"]["R2"] > f[m]["R2"] for f in res["folds"]))
    res["summary"] = summ; res["runtime_s"] = time.time() - t0
    json.dump(res, open(out / f"cnn_audit_{a.target}_{a.scheme}.json", "w"), indent=1)
    print("done", json.dumps({k: round(v["R2"]["mean"], 3) for k, v in summ.items()}), f"{res['runtime_s']:.0f}s")
