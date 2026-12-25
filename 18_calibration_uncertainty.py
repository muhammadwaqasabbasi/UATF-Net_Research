"""
Calibration (raw/temperature/Platt) and uncertainty decomposition of UATF-Net.

Extracted verbatim from the project Colab notebook (cells 144).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 144 =====================
# =====================================================================
# STUDY 1 - closing analysis: calibration and uncertainty of UATF-Net (Part II, Step 3C, B6) for VF prediction
# CPU. Reads the SAVED Step 3C predictions only: no retraining, no new thresholds on test, no model change.
# Closes the gap "uncertainty-aware is claimed but not evaluated" in Study 1.
#
#   0 reproduce the reported headline (mean within-patient AUROC of B6_UATF_Ensemble on test patients)
#   1 calibration       raw vs temperature-scaled (T fitted per fold on VALIDATION windows): ECE, adaptive ECE,
#                       Brier, calibration slope / intercept
#   2 uncertainty       total / aleatoric / epistemic from the 5 members, raw ensemble variance, normalised variance
#                       (variance / p(1-p)), MC Dropout variance
#                       a) confound check: does the uncertainty simply encode the class? (AUROC vs label)
#                       b) does it flag errors? (AUROC vs errors at the saved validation threshold; risk-coverage)
#                       c) deferral: within-patient AUROC and share of pre-VF windows deferred, cut-offs from validation
# Patient-level bootstrap (2,000) over test patients. Every result is reported; this cell is labelled post hoc.
# =====================================================================
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

ROOT = Path('/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II')
STEP3C = ROOT / 'experiments' / 'step3C_model_development_v3'
OUT = ROOT / 'experiments' / 'step3G_uncertainty_calibration_v1'; OUT.mkdir(parents=True, exist_ok=True)
FOLDS, MEMBERS, KEY = [1, 2, 3, 4, 5], 5, ['patient_id', 'start_idx']
DEFER = [0.0, 0.10, 0.20]

PLAN = {'step': 'Study 1 closing analysis: calibration and uncertainty of UATF-Net (B6)', 'status': 'post hoc, saved predictions only',
        'temperature': 'one per fold, fitted on that fold validation windows (5-member NLL)',
        'platt': 'logistic recalibration of the ensemble logit, one per fold, fitted on validation windows',
        'uncertainty': 'binary entropy split (total, aleatoric, epistemic) from members; ensemble variance; variance / p(1-p); MC Dropout variance',
        'errors': 'at the threshold saved by Step 3C (chosen on validation)',
        'deferral': 'cut-off = validation quantile per fold; primary metric mean within-patient AUROC on the remaining test windows',
        'bootstrap': '2,000 resamples of test patients'}
plan_file = OUT / 'plan.json'
if plan_file.exists():
    saved = json.load(open(plan_file)); saved.pop('written_at', None)
    assert saved == PLAN, 'Plan changed after it was written'
else:
    json.dump({**PLAN, 'written_at': time.strftime('%Y-%m-%d %H:%M:%S')}, open(plan_file, 'w'), indent=2)

def read(fold, model, split):
    d = pd.read_csv(STEP3C / f'F{fold}' / 'predictions' / f'{model}_{split}_predictions.csv')
    return d.sort_values(KEY).reset_index(drop=True)

clip = lambda p: np.clip(p, 1e-6, 1 - 1e-6); logit = lambda p: np.log(clip(p) / (1 - clip(p))); sig = lambda z: 1 / (1 + np.exp(-z))
H = lambda p: -(clip(p) * np.log(clip(p)) + (1 - clip(p)) * np.log(1 - clip(p)))
def fit_T(members, y):
    L = logit(members)
    f = lambda lt: -np.mean(y * np.log(clip(sig(L / np.exp(lt)).mean(0))) + (1 - y) * np.log(1 - clip(sig(L / np.exp(lt)).mean(0))))
    return float(np.exp(minimize_scalar(f, bounds=(-3, 3), method='bounded').x))

# ---------------- assemble one table: test windows of all folds ----------------
tables, temps = [], {}
for f in FOLDS:
    parts = {}
    for split in ['validation', 'test']:
        ens = read(f, 'B6_UATF_Ensemble', split)
        mem = np.stack([read(f, f'B6_UATF_M{k}', split)['probability'].values for k in range(1, MEMBERS + 1)])
        for k in range(1, MEMBERS + 1):
            assert (read(f, f'B6_UATF_M{k}', split)[KEY].values == ens[KEY].values).all(), f'F{f} member {k} rows differ'
        mc = read(f, 'B6_UATF_MCDropout', split)
        assert (mc[KEY].values == ens[KEY].values).all()
        parts[split] = (ens, mem, mc)
    ens_v, mem_v, _ = parts['validation']; ens_t, mem_t, mc_t = parts['test']
    T = fit_T(mem_v, ens_v['label'].values); temps[f'F{f}'] = round(T, 3)
    pm_t, pm_v = sig(logit(mem_t) / T), sig(logit(mem_v) / T)
    p_cal = pm_t.mean(0); p_cal_v = pm_v.mean(0)
    t = ens_t[KEY + ['label', 'probability', 'threshold', 'ensemble_variance', 'lead_time_min']].copy()
    t['fold'] = f; t['p_cal'] = p_cal
    # Platt scaling (slope + intercept on the logit), fitted on validation: corrects the prevalence offset that the
    # patient/class-balanced training sampler creates, which temperature scaling alone cannot remove
    platt = LogisticRegression(C=1e6).fit(logit(ens_v['probability'].values).reshape(-1, 1), ens_v['label'].values)
    t['p_platt'] = platt.predict_proba(logit(t['probability'].values).reshape(-1, 1))[:, 1]
    t['total'] = H(p_cal); t['aleatoric'] = H(pm_t).mean(0); t['epistemic'] = np.clip(t['total'] - t['aleatoric'], 0, None)
    t['variance_normalised'] = t['ensemble_variance'] / np.clip(t['probability'] * (1 - t['probability']), 1e-4, None)
    t['mc_variance'] = mc_t['mc_dropout_variance'].values
    # validation quantities for cut-offs (same definitions)
    v = pd.DataFrame({'total': H(p_cal_v), 'aleatoric': H(pm_v).mean(0)}); v['epistemic'] = np.clip(v['total'] - v['aleatoric'], 0, None)
    v['ensemble_variance'] = ens_v['ensemble_variance'].values
    v['variance_normalised'] = v['ensemble_variance'] / np.clip(ens_v['probability'] * (1 - ens_v['probability']), 1e-4, None)
    v['mc_variance'] = parts['validation'][2]['mc_dropout_variance'].values
    for u in ['total', 'aleatoric', 'epistemic', 'ensemble_variance', 'variance_normalised', 'mc_variance']:
        for q in DEFER[1:]:
            t[f'cut_{u}_{int(q * 100)}'] = np.quantile(v[u], 1 - q)
    tables.append(t)
D = pd.concat(tables, ignore_index=True)
y, pids = D['label'].values, D['patient_id'].values
print(f'Test windows: {len(D)} | pre-VF windows: {int(y.sum())} | test patients: {D.patient_id.nunique()} | temperatures: {temps}')

def patient_aucs(score, mask=None):
    vals = {}
    for p in np.unique(pids):
        m = (pids == p) if mask is None else (pids == p) & mask
        if m.sum() and len(np.unique(y[m])) == 2:
            vals[p] = roc_auc_score(y[m], score[m])
    return vals
def within_patient_auc(score, mask=None):
    v = patient_aucs(score, mask); return (float(np.mean(list(v.values()))) if v else np.nan), len(v)
def patient_ci(vals, n_boot=2000):
    a = np.array(list(vals.values())); r = np.random.default_rng(1)
    if len(a) < 2:
        return ''
    b = [a[r.integers(0, len(a), len(a))].mean() for _ in range(n_boot)]
    return f'{np.percentile(b, 2.5):.3f}-{np.percentile(b, 97.5):.3f}'

rng = np.random.default_rng(0); uniq = np.unique(pids); rows_by = {p: np.where(pids == p)[0] for p in uniq}
BOOT = [np.concatenate([rows_by[p] for p in rng.choice(uniq, len(uniq))]) for _ in range(2000)]
def boot_ci(fn):
    v = [fn(r) for r in BOOT]; v = [x for x in v if np.isfinite(x)]
    return f'{np.percentile(v, 2.5):.3f}-{np.percentile(v, 97.5):.3f}'

# ---------------- 0: headline ----------------
head, n_pat = within_patient_auc(D['probability'].values)
head_ci = patient_ci(patient_aucs(D['probability'].values))
print(f'\n=== 0. Headline check: mean within-patient AUROC (B6_UATF_Ensemble, test) = {head:.3f} over {n_pat} patients, 95% CI {head_ci} (reported: 0.723) ===')

# ---------------- 1: calibration ----------------
def ece(t, s, bins=10, adaptive=False):
    edges = np.quantile(s, np.linspace(0, 1, bins + 1)) if adaptive else np.linspace(0, 1, bins + 1)
    b = np.clip(np.searchsorted(edges, s, side='right') - 1, 0, bins - 1); tot = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            tot += m.mean() * abs(t[m].mean() - s[m].mean())
    return tot
def cal_slope(t, s):
    lr = LogisticRegression(C=1e6).fit(logit(s).reshape(-1, 1), t); return float(lr.coef_[0, 0]), float(lr.intercept_[0])
rows = []
for name, col in [('raw ensemble', 'probability'), ('temperature-scaled (validation)', 'p_cal'), ('Platt-scaled (validation)', 'p_platt')]:
    s = D[col].values; slope, icpt = cal_slope(y, s)
    rows.append({'probabilities': name, 'ECE': ece(y, s), 'ECE_CI': boot_ci(lambda r: ece(y[r], D[col].values[r])),
                 'adaptive ECE': ece(y, s, adaptive=True), 'Brier': float(np.mean((s - y) ** 2)),
                 'Brier (predict prevalence)': float(np.mean((y.mean() - y) ** 2)), 'calibration slope': slope, 'calibration intercept': icpt,
                 'mean predicted': float(s.mean()), 'observed rate': float(y.mean())})
cal = pd.DataFrame(rows); cal.to_csv(OUT / 'calibration.csv', index=False)
pd.set_option('display.width', 230)
print('\n=== 1. Calibration on test windows (pooled over the 5 outer folds) ==='); print(cal.round(4).to_string(index=False))

# ---------------- 2: uncertainty ----------------
U = ['total', 'aleatoric', 'epistemic', 'ensemble_variance', 'variance_normalised', 'mc_variance']
err = ((D['probability'].values >= D['threshold'].values).astype(int) != y).astype(int)
rows = []
for u in U:
    s = D[u].values
    o = np.argsort(s); risk = np.cumsum(err[o]) / np.arange(1, len(err) + 1)
    rows.append({'uncertainty': u, 'AUROC vs label (confound; 0.5 = none)': roc_auc_score(y, s),
                 'mean pre-VF': float(s[y == 1].mean()), 'mean control': float(s[y == 0].mean()),
                 'AUROC vs errors': roc_auc_score(err, s) if 0 < err.sum() < len(err) else np.nan, 'AURC': float(risk.mean())})
uq = pd.DataFrame(rows); uq.to_csv(OUT / 'uncertainty_quality.csv', index=False)
print(f'\n=== 2a/b. Uncertainty on test windows (errors at the saved validation threshold; error rate {err.mean():.3f}) ===')
print(uq.round(3).to_string(index=False))

rows = []
for u in U:
    for q in DEFER:
        keep = np.ones(len(D), bool) if q == 0 else D[u].values <= D[f'cut_{u}_{int(q * 100)}'].values
        auc, n = within_patient_auc(D['probability'].values, keep)
        rows.append({'uncertainty': u, 'defer target': q, 'deferred': round(1 - keep.mean(), 3),
                     'pre-VF windows deferred': round(1 - keep[y == 1].mean(), 3), 'control windows deferred': round(1 - keep[y == 0].mean(), 3),
                     'within-patient AUROC (kept)': round(auc, 3), 'patients': n,
                     'CI': patient_ci(patient_aucs(D['probability'].values, keep))})
dq = pd.DataFrame(rows)
dq.to_csv(OUT / 'deferral_within_patient.csv', index=False)
print('\n=== 2c. Deferral (cut-offs from validation): within-patient AUROC on the windows decided automatically ===')
print(dq.to_string(index=False))

# event-level table for figures
D.drop(columns=[c for c in D.columns if c.startswith('cut_')]).to_csv(OUT / 'test_window_table.csv', index=False)
print('\nHow to read this:')
print('  1  calibration slope < 1 = over-confident, > 1 = under-confident; with ~6% pre-VF windows, compare Brier with the "predict prevalence" Brier')
print('  2a an uncertainty with AUROC vs label far from 0.5 mostly encodes the class (the earlier raw-variance problem)')
print('  2b AUROC vs errors > 0.5 = the uncertainty flags the model\'s mistakes')
print('  2c deferral is useful only if within-patient AUROC rises WITHOUT deferring a much larger share of pre-VF than control windows')
print('Saved to', OUT)
