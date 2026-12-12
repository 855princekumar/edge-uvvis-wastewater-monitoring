#!/usr/bin/env python3
"""Fig. 2 of the revised manuscript: laboratory ammonium and out-of-period predictions under time-blocked
five-fold cross-validation (smoothed + SNV, 215 channels). PLS (pipeline fit_pls, blocked inner CV) and the
published 1D-CNN configuration (train_predict_nn, 60 epochs, seed 42), exactly as in run_experiment.py.
Writes the figure (PNG 600 dpi and vector PDF) and the predictions (CSV) to the output folder.
Usage (repo root): python figures/fig_blocked_timeseries.py data/raw/extracted figures/out
"""
import argparse, logging, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_experiment as RE

if __name__ == "__main__":
    data_root, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    replot = "--replot" in sys.argv and (out / "fig2_blocked_predictions.csv").exists()
    if replot:
        d = pd.read_csv(out / "fig2_blocked_predictions.csv", parse_dates=["timestamp"])
        t, fold, y, pls, cnn = pd.DatetimeIndex(d.timestamp), d.period.to_numpy(), d.lab_nh4_mg_N_L.to_numpy(), d.pls_pred.to_numpy(), d.cnn_pred.to_numpy()
    else:
        import torch; torch.set_num_threads(2)
    if not replot:
     a = argparse.Namespace(targets="nh4", target=None, join_tol="5min", smooth=True, snv=True, spectral_only=True)
     r = RE.load_eawag(Path(data_root), a, logging.getLogger("x"))[0]
     X, y, t = RE.preprocess(r["X"], a), np.asarray(r["y"], float), pd.to_datetime(r["t"])
     pls, cnn, fold = np.zeros_like(y), np.zeros_like(y), np.zeros(len(y), int)
     for fi, (tr, va) in enumerate(KFold(5, shuffle=False).split(X)):
         sc = StandardScaler().fit(X[tr]); Xtr, Xva = sc.transform(X[tr]), sc.transform(X[va])
         p, _ = RE.fit_pls(Xtr, y[tr], 42, blocked=True); pls[va] = p.predict(Xva).ravel()
         cnn[va] = RE.train_predict_nn(Xtr, y[tr], Xva, "cnn1d", 60, 42, None); fold[va] = fi + 1
     pd.DataFrame({"timestamp": t, "period": fold, "lab_nh4_mg_N_L": y, "pls_pred": pls, "cnn_pred": cnn}).to_csv(out / "fig2_blocked_predictions.csv", index=False)
 
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#333333", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ymax = max(y.max(), pls.max(), cnn.max()) * 1.18
    lines = []
    for k in range(1, 6):
        m = fold == k; t0, t1 = t[m].min(), t[m].max()
        if k % 2: ax.axvspan(t0, t1, color="#f3f3f3", zorder=0, lw=0)
        r2p, r2c = r2_score(y[m], pls[m]), r2_score(y[m], cnn[m])
        ax.text(t0 + (t1 - t0) / 2, ymax * 0.985, f"Period {k}\nPLS R² {r2p:.2f}\nCNN R² {r2c:.2f}", ha="center", va="top", fontsize=6.8, color=INK)
        lines.append((k, r2p, r2c))
    ax.scatter(t, y, s=9, color=INK, alpha=0.75, lw=0, label="Laboratory ammonium", zorder=3)
    gap = np.r_[False, np.diff(t.values).astype("timedelta64[h]").astype(float) > 12]   # break lines between sampling campaigns
    brk = lambda v: np.where(gap, np.nan, v)
    ax.plot(t, brk(pls), color=BLUE, lw=0.9, label="PLS, out-of-period prediction", zorder=4)
    ax.plot(t, brk(cnn), color=ORANGE, lw=0.9, ls=(0, (3, 1.5)), label="1D-CNN, out-of-period prediction", zorder=4)
    ax.set_ylim(0, ymax); ax.set_ylabel("Ammonium (mg N/L)"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=7.5, markerscale=1.5)
    fig.tight_layout()
    fig.savefig(out / "fig2_blocked_timeseries.png", dpi=600); fig.savefig(out / "fig2_blocked_timeseries.pdf")
    print("period R2 (PLS, CNN):", [(k, round(a_, 3), round(b_, 3)) for k, a_, b_ in lines])
    print("pooled-fold mean R2 PLS %.3f CNN %.3f" % (np.mean([l[1] for l in lines]), np.mean([l[2] for l in lines])))
