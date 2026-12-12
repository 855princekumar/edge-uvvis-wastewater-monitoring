"""Independent check of the archived results against the raw Eawag files.

Rebuilds the matched spectra/laboratory sets and the time-blocked PLS predictions with its own code
(it imports nothing from this repository) and compares them with the archived outputs: the SHA-256 of
2_data.zip (compare with the hash published by Eawag), channel count and range, matched sample counts,
PLS fold R2 of every audit file, and the timestamps, laboratory values and PLS predictions in
results/validation_nxcen/fig2_blocked_predictions.csv.
"""
import sys, json, hashlib, glob, numpy as np, pandas as pd
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace('\\', '/'); RAW = REPO + '/data/raw/extracted/2_data'
out = {}
h = hashlib.sha256(open(REPO + '/2_data.zip', 'rb').read()).hexdigest(); out['zip_sha256'] = h
hdr = pd.read_csv(RAW + '/3_sensor_data/flume_scan_absorbance.csv', nrows=0).columns
cols = [c for c in hdr if c.startswith('scan_absorbance')]
wl = np.array([float(c[len('scan_absorbance'):].split('_')[0]) / 10 for c in cols])
o = np.argsort(wl); wl = wl[o]; cols = [cols[i] for i in o]
out['channels'] = len(cols); out['wl_range'] = [wl.min(), wl.max()]
sp = pd.read_csv(RAW + '/3_sensor_data/flume_scan_absorbance.csv', usecols=['timestamp_iso', 'valid_data'] + cols)
out['spectra_rows'] = len(sp); sp = sp[sp.valid_data == 1]; out['spectra_valid'] = len(sp)
sp['timestamp_iso'] = pd.to_datetime(sp.timestamp_iso); sp = sp.sort_values('timestamp_iso')
lab = pd.read_csv(RAW + '/5_laboratory_reference_measurements/laboratory_measurements.csv')
lab['timestamp_iso'] = pd.to_datetime(lab.timestamp_iso)
def prep(X):
    X = savgol_filter(X, 11, 2, axis=1); return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
def pls_cv(X, y, outer):
    pred = np.full(len(y), np.nan); folds = []
    for tr, te in outer.split(X):
        best, bnc = -1e18, 2
        for nc in range(2, 21):
            sc = [r2_score(y[tr][v], PLSRegression(nc).fit(X[tr][t], y[tr][t]).predict(X[tr][v]).ravel())
                  for t, v in KFold(5, shuffle=False).split(X[tr])]
            if np.mean(sc) > best: best, bnc = np.mean(sc), nc
        p = PLSRegression(bnc).fit(X[tr], y[tr]).predict(X[te]).ravel(); pred[te] = p
        folds.append(round(r2_score(y[te], p), 3))
    return pred, folds
res = {}
for tgt in ['lab_nh4_mg_l', 'lab_po4_mg_l', 'lab_doc_mg_l']:
    sub = lab[['timestamp_iso', tgt]].dropna().sort_values('timestamp_iso')
    m = pd.merge_asof(sub, sp[['timestamp_iso'] + cols], on='timestamp_iso', direction='nearest',
                      tolerance=pd.Timedelta('5min')).dropna(subset=cols)
    X = prep(m[cols].to_numpy(float)); y = m[tgt].to_numpy(float)
    pred, folds = pls_cv(X, y, KFold(5, shuffle=False))
    res[tgt] = dict(n_lab=len(sub), n_matched=len(m), span=[str(m.timestamp_iso.iloc[0]), str(m.timestamp_iso.iloc[-1])],
                    blocked_fold_r2=folds, blocked_mean=round(float(np.mean(folds)), 3),
                    pooled_r2=round(r2_score(y, pred), 3), pooled_rmse=round(float(np.sqrt(mean_squared_error(y, pred))), 3))
    if tgt == 'lab_nh4_mg_l':
        f2 = pd.read_csv(REPO + '/results/validation_nxcen/fig2_blocked_predictions.csv', parse_dates=['timestamp'])
        res['fig2_csv'] = dict(rows=len(f2), timestamps_equal=bool((f2.timestamp.values == m.timestamp_iso.values).all()),
            lab_values_equal=bool(np.allclose(f2.lab_nh4_mg_N_L.values, y)),
            pls_pred_max_abs_diff=float(np.max(np.abs(f2.pls_pred.values - pred))),
            cnn_pooled_r2=round(r2_score(y, f2.cnn_pred.values), 3))
out['targets'] = res
# compare with the committed audit JSONs (PLS folds stored by the audit script)
aud = {}
for f in sorted(glob.glob(REPO + '/results/validation_nxcen/cnn_audit_*.json')):
    a = json.load(open(f)); k = f.replace('\\', '/').split('cnn_audit_')[1][:-5]
    aud[k] = {'pls_folds': [round(fd['PLS']['R2'], 3) for fd in a['folds']], 'n': a['n'], 'n_channels': a['n_channels']}
    # internal consistency: every summary mean equals the mean of its fold values
    bad = []
    for mdl, sm in a['summary'].items():
        vals = [fd[mdl]['R2'] for fd in a['folds'] if mdl in fd]
        if vals and abs(np.mean(vals) - sm['R2']['mean']) > 1e-9: bad.append(mdl)
    aud[k]['summary_mismatches'] = bad
out['audit_pls_folds'] = aud
print(json.dumps(out, indent=1, default=float))
json.dump(out, open(REPO + '/results/validation_nxcen/independent_raw_check.json', 'w'), indent=1, default=float)
