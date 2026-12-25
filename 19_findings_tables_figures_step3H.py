"""
Step 3H: paper tables S1_T* and figures S1_F*.

Extracted verbatim from the project Colab notebook (cells 147).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 147 =====================
# =====================================================================
# STUDY 1 - findings extraction: what the saved Part II results genuinely support (figures + tables)
# CPU. Reads saved outputs only. Trains nothing, re-tunes nothing, never touches a label or a prediction.
#
# Protocol (one protocol only, never mixed with other pipelines):
#   UATF_VF_Prediction_Thesis_Part_II, Step 3C: 20 SDDB patients, 5 patient-wise outer folds, every test patient once;
#   positives = 5-min windows 10-30 min before VF onset, controls = distant windows of the SAME patients;
#   primary metric = mean within-patient AUROC (patients with both classes), 95% CI by patient bootstrap (2,000).
#   NOT included: the earlier Waqas_Thesis pipeline (different definitions), PRISM (matched-window subset), NSRDB
#   (no Part II NSRDB predictions exist). Literature numbers are shown only in a separate protocol table.
#
# "Best" is never chosen on test: single HRV features / leads are ranked on VALIDATION patients (direction too),
# then reported on test; test-ranked results are shown only as descriptive and labelled as such.
#
# Figures (each saved separately, PNG 300 dpi + PDF):
#   S1_F1 model ladder: single branches vs hybrid (within-patient AUROC, CI)       S1_F5 lead-time windows (10-15 ... 25-30 min)
#   S1_F2 paired difference of every model vs UATF-Net (ensemble)                   S1_F6 calibration (raw vs Platt)
#   S1_F3 single HRV features x ECG lead (validation-ranked, test AUROC)          S1_F7 uncertainty: error detection + deferral bias
#   S1_F4 patient-wise AUROC and variability                                       S1_F8 alarm level: event sensitivity vs false alarms/h
# Tables: CSV for every figure + findings_summary.csv (strong / not supported / against, decided by the CIs)
# =====================================================================
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')

ROOT = Path('/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II')
EXP = ROOT / 'experiments'
STEP3C, STEP3E, STEP3D, STEP3G = (EXP / n for n in ['step3C_model_development_v3', 'step3E_honest_selection_v1',
                                                    'step3D_alarm_evaluation_v1', 'step3G_uncertainty_calibration_v1'])
HRV_FILE = EXP / 'hrv_features_v1' / 'hrv_features_all_windows.csv'
OUT = EXP / 'step3H_study1_findings_v1'; FIG, TAB = OUT / 'figures', OUT / 'tables'
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
FOLDS, KEY = [1, 2, 3, 4, 5], ['patient_id', 'start_idx']
N_BOOT = 2000
MODELS = {'B1_HRV_RBF_SVM': 'HRV only: RBF-SVM', 'B2_HRV_RandomForest': 'HRV only: random forest', 'B4_HRV_MLP': 'HRV only: MLP',
          'B3_ECG_CNN': 'ECG only: CNN', 'B5_Concat_Single': 'Hybrid: concatenation (single)',
          'B5_Concat_Ensemble': 'Hybrid: concatenation (ensemble)', 'B6_UATF_Single': 'UATF-Net (single)',
          'B6_UATF_Ensemble': 'UATF-Net (ensemble, declared model)', 'B6_UATF_MCDropout': 'UATF-Net (MC Dropout)'}
REF = 'B6_UATF_Ensemble'
FEATURES = ['mean_rr_ms', 'sdnn_ms', 'rmssd_ms', 'mean_hr_bpm', 'sd1_ms', 'sd2_ms']

# ---------------- style (validated categorical palette; second encoding by marker/linestyle) ----------------
C1, C2, C3, C4 = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, GRID, MUTED = '#1f1f1f', '#e6e6e6', '#8a8a8a'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'legend.frameon': False, 'savefig.bbox': 'tight'})
FOOT = 'Part II protocol: 20 SDDB patients, 5 patient-wise folds, within-patient AUROC; 95% CI by patient bootstrap.'
def save(fig, name, note=FOOT):
    fig.text(0.0, -0.06, note, fontsize=6.5, color=MUTED, ha='left', va='top', transform=fig.transFigure)
    fig.savefig(FIG / f'{name}.png', dpi=300); fig.savefig(FIG / f'{name}.pdf'); plt.close(fig); print('  figure', name)
def table(df, name):
    df.to_csv(TAB / f'{name}.csv', index=False); print('  table ', name)

rng = np.random.default_rng(0)
def boot_mean(values):
    v = np.asarray(list(values), float); v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(N_BOOT)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

# ---------------- load test (and validation) predictions of every model ----------------
def read(fold, model, split):
    f = STEP3C / f'F{fold}' / 'predictions' / f'{model}_{split}_predictions.csv'
    return pd.read_csv(f).assign(fold=fold) if f.exists() else None
pred = {}
for m in MODELS:
    parts = [read(f, m, 'test') for f in FOLDS]
    if all(p is not None for p in parts):
        pred[m] = pd.concat(parts, ignore_index=True)
    else:
        print(f'  {m}: test predictions missing in some folds - left out')
assert REF in pred, 'UATF-Net ensemble predictions not found'

def per_patient(df, score='probability', mask=None):
    out = {}
    d = df if mask is None else df[mask]
    for p, g in d.groupby('patient_id'):
        if g['label'].nunique() == 2:
            out[p] = roc_auc_score(g['label'], g[score])
    return pd.Series(out, dtype=float)

PP = pd.DataFrame({m: per_patient(d) for m, d in pred.items()})
n_test = pred[REF]['patient_id'].nunique()
print(f'Test patients: {n_test} | with both classes (AUROC defined): {PP[REF].notna().sum()} | '
      f'windows: {len(pred[REF])} ({int(pred[REF].label.sum())} pre-VF)')

findings = []
def finding(area, statement, estimate, lo, hi, null=0.0, better='higher'):
    if not np.isfinite(lo):
        verdict = 'descriptive (no CI)'
    elif (lo > null and better == 'higher') or (hi < null and better == 'lower'):
        verdict = 'STRONG (CI excludes no effect)'
    elif (hi < null and better == 'higher') or (lo > null and better == 'lower'):
        verdict = 'AGAINST (CI excludes no effect, opposite direction)'
    else:
        verdict = 'NOT SUPPORTED (CI includes no effect)'
    findings.append({'area': area, 'statement': statement, 'estimate': round(estimate, 4), 'CI_low': round(lo, 4),
                     'CI_high': round(hi, 4), 'verdict': verdict})

# ================= F1 + F2: model ladder, single branch vs hybrid =================
rows = []
for m in pred:
    v = PP[m].dropna(); lo, hi = boot_mean(v)
    rows.append({'model': m, 'label': MODELS[m], 'patients': len(v), 'mean_within_patient_AUROC': v.mean(), 'CI_low': lo, 'CI_high': hi,
                 'median': v.median(), 'patients_below_0.5': int((v < 0.5).sum())})
    finding('discrimination', f'{MODELS[m]} within-patient AUROC above chance', v.mean(), lo, hi, null=0.5)
ladder = pd.DataFrame(rows); table(ladder.round(4), 'S1_T1_model_ladder')

fig, ax = plt.subplots(figsize=(5.8, 3.4))
order = ladder.sort_values('mean_within_patient_AUROC')
yy = np.arange(len(order))
cols = [C1 if m.startswith('B6') else (C4 if m.startswith('B5') else (C2 if m == 'B3_ECG_CNN' else C3)) for m in order['model']]
ax.errorbar(order['mean_within_patient_AUROC'], yy, xerr=[order['mean_within_patient_AUROC'] - order['CI_low'], order['CI_high'] - order['mean_within_patient_AUROC']],
            fmt='none', ecolor=MUTED, lw=1.2, capsize=2)
ax.scatter(order['mean_within_patient_AUROC'], yy, c=cols, s=36, zorder=3)
for y_, (_, r) in zip(yy, order.iterrows()):
    ax.text(r['CI_high'] + 0.008, y_, f"{r['mean_within_patient_AUROC']:.3f}  (n={r['patients']})", va='center', fontsize=7)
ax.axvline(0.5, color=MUTED, lw=0.9, ls='--'); ax.set_yticks(yy); ax.set_yticklabels(order['label']); ax.grid(axis='y', visible=False)
ax.set_xlabel('Mean within-patient AUROC on test patients (95% CI)')
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=l) for c, l in
                   [(C3, 'HRV branch only'), (C2, 'ECG branch only'), (C4, 'Hybrid, concatenation'), (C1, 'UATF-Net (gated hybrid)')]],
          loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7)
save(fig, 'S1_F1_model_ladder')

rows = []
for m in pred:
    if m == REF:
        continue
    d = (PP[REF] - PP[m]).dropna(); lo, hi = boot_mean(d)
    rows.append({'comparison': f'UATF-Net ensemble minus {MODELS[m]}', 'patients': len(d), 'mean_difference': d.mean(),
                 'CI_low': lo, 'CI_high': hi, 'UATF better in': int((d > 0).sum())})
    finding('hybrid vs branch', f'UATF-Net ensemble better than {MODELS[m]}', d.mean(), lo, hi)
pair = pd.DataFrame(rows); table(pair.round(4), 'S1_T2_paired_vs_UATF')
fig, ax = plt.subplots(figsize=(5.8, 3.2))
pair_s = pair.sort_values('mean_difference'); yy = np.arange(len(pair_s))
ax.errorbar(pair_s['mean_difference'], yy, xerr=[pair_s['mean_difference'] - pair_s['CI_low'], pair_s['CI_high'] - pair_s['mean_difference']],
            fmt='o', color=C1, ms=5, lw=1.3, capsize=2)
ax.axvline(0, color=MUTED, lw=0.9); ax.set_yticks(yy)
ax.set_yticklabels([c.replace('UATF-Net ensemble minus ', 'vs ') for c in pair_s['comparison']]); ax.grid(axis='y', visible=False)
ax.set_xlabel('Paired within-patient AUROC difference: UATF-Net ensemble minus model (95% CI)')
save(fig, 'S1_F2_paired_vs_UATF')

# ================= F3: single HRV features x ECG lead (validation-ranked) =================
hrv_rows, hrv_pp = [], {}
if HRV_FILE.exists():
    hv = pd.read_csv(HRV_FILE, usecols=lambda c: c in ['dataset', 'record_id', 'channel', 'start_idx'] + FEATURES)
    hv = hv[hv['dataset'].astype(str).str.upper() == 'SDDB']
    def windows(split):
        d = pd.concat([read(f, REF, split) for f in FOLDS], ignore_index=True)
        d['record_id'] = d['record_id'].astype(int); return d[['fold', 'patient_id', 'record_id', 'start_idx', 'label']]
    wv, wt = windows('validation'), windows('test')
    for ch in sorted(hv['channel'].unique()):
        h = hv[hv['channel'] == ch].drop(columns=['dataset', 'channel'])
        h['record_id'] = h['record_id'].astype(int)
        jv, jt = wv.merge(h, on=['record_id', 'start_idx'], how='left'), wt.merge(h, on=['record_id', 'start_idx'], how='left')
        match = jt[FEATURES[0]].notna().mean()
        for feat in FEATURES:
            val_by_fold, test_pp = {}, {}
            for f in FOLDS:
                v = jv[(jv['fold'] == f) & jv[feat].notna()]
                vals = [roc_auc_score(g['label'], g[feat]) for _, g in v.groupby('patient_id') if g['label'].nunique() == 2]
                sign = 1.0 if (np.mean(vals) if vals else 0.5) >= 0.5 else -1.0          # direction fixed on VALIDATION
                val_by_fold[f] = (np.mean(vals) - 0.5) * sign + 0.5 if vals else np.nan
                t = jt[(jt['fold'] == f) & jt[feat].notna()]
                for p, g in t.groupby('patient_id'):
                    if g['label'].nunique() == 2:
                        test_pp[p] = roc_auc_score(g['label'], sign * g[feat])
            tv = pd.Series(test_pp); lo, hi = boot_mean(tv); hrv_pp[(f'channel {ch}', feat)] = tv
            hrv_rows.append({'ECG_lead': f'channel {ch}', 'feature': feat, 'validation_AUROC (direction-fixed)': np.nanmean(list(val_by_fold.values())),
                             'test_AUROC': tv.mean(), 'CI_low': lo, 'CI_high': hi, 'test_patients': len(tv), 'window_match_rate': round(match, 3)})
    hrvt = pd.DataFrame(hrv_rows).sort_values('validation_AUROC (direction-fixed)', ascending=False)
    hrvt['ranked_best_on_validation'] = False; hrvt.iloc[0, hrvt.columns.get_loc('ranked_best_on_validation')] = True
    table(hrvt.round(4), 'S1_T3_single_hrv_feature_by_lead')
    best = hrvt.iloc[0]
    finding('single feature', f"Best single HRV feature on validation ({best['feature']}, {best['ECG_lead']}) above chance on test",
            best['test_AUROC'], best['CI_low'], best['CI_high'], null=0.5)
    dd = (PP[REF] - hrv_pp[(best['ECG_lead'], best['feature'])]).dropna(); lo_, hi_ = boot_mean(dd)
    finding('single feature vs hybrid', f"UATF-Net ensemble minus best single HRV feature ({best['feature']}, {best['ECG_lead']}), paired",
            float(dd.mean()), lo_, hi_)
    for lead in hrvt['ECG_lead'].unique():
        s = hrvt[hrvt['ECG_lead'] == lead]
        print(f"  {lead}: mean test AUROC over the 6 features {s['test_AUROC'].mean():.3f}; best (validation) {s.iloc[0]['feature']}")
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    leads = sorted(hrvt['ECG_lead'].unique()); x = np.arange(len(FEATURES)); w = 0.38
    for k, (lead, col, hatch) in enumerate(zip(leads, [C1, C2], [None, '//'])):
        s = hrvt[hrvt['ECG_lead'] == lead].set_index('feature').loc[FEATURES]
        ax.bar(x + (k - 0.5) * w, s['test_AUROC'] - 0.5, w * 0.95, bottom=0.5, color='white' if hatch else col, edgecolor=col, hatch=hatch, lw=1.2,
               label=f'ECG {lead}')
        ax.errorbar(x + (k - 0.5) * w, s['test_AUROC'], yerr=[s['test_AUROC'] - s['CI_low'], s['CI_high'] - s['test_AUROC']], fmt='none', ecolor=INK, lw=0.9, capsize=2)
    ref_auc = ladder.set_index('model').loc[REF, 'mean_within_patient_AUROC']
    ax.axhline(ref_auc, color=C1, lw=1.4, ls='-', label=f'UATF-Net ensemble ({ref_auc:.3f})'); ax.axhline(0.5, color=MUTED, lw=0.9, ls='--')
    ax.set_xticks(x); ax.set_xticklabels(['Mean RR', 'SDNN', 'RMSSD', 'Mean HR', 'SD1', 'SD2']); ax.grid(axis='x', visible=False)
    ax.set_ylabel('Within-patient AUROC on test (95% CI)'); ax.legend(fontsize=7, loc='upper right', ncol=1)
    save(fig, 'S1_F3_single_hrv_feature_by_lead', FOOT + ' Direction of each feature fixed on validation patients.')
else:
    print('  F3 skipped: HRV feature file not found at', HRV_FILE)

# ================= F4: patient-wise performance and variability =================
show = [m for m in [REF, 'B3_ECG_CNN', 'B4_HRV_MLP', 'B1_HRV_RBF_SVM'] if m in PP]
pw = PP[show].copy(); pw = pw.loc[pw[REF].sort_values().index]
counts = pred[REF].groupby('patient_id')['label'].agg(pre_VF='sum', windows='size')
pw_out = pw.join(counts); pw_out.index.name = 'patient_id'; table(pw_out.reset_index().round(4), 'S1_T4_patient_wise')
fig, ax = plt.subplots(figsize=(6.2, 4.2))
yy = np.arange(len(pw))
for m, col, mk in zip(show, [C1, C2, C3, C4], ['o', 's', '^', 'D']):
    ax.scatter(pw[m], yy, color=col, marker=mk, s=26 if m == REF else 16, zorder=3 if m == REF else 2, label=MODELS[m])
ax.axvline(0.5, color=MUTED, lw=0.9, ls='--'); ax.set_yticks(yy)
ax.set_yticklabels([f"{p} ({int(counts.loc[p, 'pre_VF'])}/{int(counts.loc[p, 'windows'])})" for p in pw.index], fontsize=7)
ax.grid(axis='y', visible=False); ax.set_xlabel('Within-patient AUROC (test)'); ax.legend(fontsize=7, loc='lower right')
save(fig, 'S1_F4_patient_wise', FOOT + ' Labels: patient (pre-VF windows / all windows). Patients sorted by UATF-Net AUROC.')
v = PP[REF].dropna()
finding('heterogeneity', 'Share of patients with UATF-Net AUROC above 0.5', float((v > 0.5).mean()), np.nan, np.nan)

# ================= F5: lead-time windows (which 5-min window before onset is predictable) =================
bins = [(10, 15), (15, 20), (20, 25), (25, 30.01)]
rows = []
for m in [REF, 'B3_ECG_CNN', 'B4_HRV_MLP']:
    if m not in pred:
        continue
    d = pred[m]
    for a, b in bins:
        mask = (d['label'] == 0) | d['lead_time_min'].between(a, b, inclusive='left')
        pp = per_patient(d, mask=mask); lo, hi = boot_mean(pp)
        rows.append({'model': m, 'lead_time_bin_min': f'{a}-{int(b)}', 'patients': len(pp), 'mean_within_patient_AUROC': pp.mean(), 'CI_low': lo, 'CI_high': hi})
lt = pd.DataFrame(rows); table(lt.round(4), 'S1_T5_lead_time_bins')
fig, ax = plt.subplots(figsize=(4.8, 3.3))
for m, col, ls, mk in zip([REF, 'B3_ECG_CNN', 'B4_HRV_MLP'], [C1, C2, C3], ['-', '--', ':'], ['o', 's', '^']):
    s = lt[lt['model'] == m]
    if len(s):
        xs = np.arange(len(s)) + {REF: -0.08, 'B3_ECG_CNN': 0.0, 'B4_HRV_MLP': 0.08}[m]
        ax.errorbar(xs, s['mean_within_patient_AUROC'], yerr=[s['mean_within_patient_AUROC'] - s['CI_low'], s['CI_high'] - s['mean_within_patient_AUROC']],
                    color=col, ls=ls, marker=mk, ms=4, lw=1.4, capsize=2, label=MODELS[m])
ax.axhline(0.5, color=MUTED, lw=0.9, ls='--'); ax.set_xticks(range(len(bins))); ax.set_xticklabels([f'{a}-{int(b)}' for a, b in bins])
ax.set_xlabel('Minutes before VF onset (pre-VF windows in this bin vs the same patients\' controls)'); ax.set_ylabel('Mean within-patient AUROC (95% CI)')
ax.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.02, 0.5))
save(fig, 'S1_F5_lead_time_bins')
s = lt[lt['model'] == REF]
if len(s) >= 2:
    finding('lead time', 'UATF-Net AUROC higher in the 10-15 min bin than in the 25-30 min bin (descriptive)',
            float(s.iloc[0]['mean_within_patient_AUROC'] - s.iloc[-1]['mean_within_patient_AUROC']), np.nan, np.nan)

# ================= F6 + F7: calibration and uncertainty (Step 3G) =================
if (STEP3G / 'test_window_table.csv').exists():
    tw = pd.read_csv(STEP3G / 'test_window_table.csv'); cal = pd.read_csv(STEP3G / 'calibration.csv')
    uq = pd.read_csv(STEP3G / 'uncertainty_quality.csv'); dq = pd.read_csv(STEP3G / 'deferral_within_patient.csv')
    table(cal.round(4), 'S1_T6_calibration'); table(uq.round(4), 'S1_T7_uncertainty'); table(dq, 'S1_T8_deferral')
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for col_, lab, c, ls in [('probability', 'Raw ensemble', C2, '--'), ('p_platt', 'Platt-scaled (validation)', C1, '-')]:
        s = tw[col_].values; yv = tw['label'].values; q = np.unique(np.quantile(s, np.linspace(0, 1, 11)))
        b = np.clip(np.searchsorted(q, s, side='right') - 1, 0, len(q) - 2)
        xs = [s[b == k].mean() for k in range(len(q) - 1) if (b == k).sum() >= 20]; ys = [yv[b == k].mean() for k in range(len(q) - 1) if (b == k).sum() >= 20]
        e = cal.set_index('probabilities').loc['raw ensemble' if col_ == 'probability' else 'Platt-scaled (validation)', 'ECE']
        ax.plot(xs, ys, color=c, ls=ls, marker='o', ms=3.5, lw=1.4, label=f'{lab} (ECE {e:.3f})')
    lim = max(tw['probability'].quantile(0.99), 0.2)
    ax.plot([0, lim], [0, lim], color=MUTED, lw=0.8); ax.set(xlim=(0, lim), ylim=(0, lim), xlabel='Predicted probability (equal-count bins)', ylabel='Observed pre-VF share')
    ax.legend(fontsize=7, loc='upper left')
    save(fig, 'S1_F6_calibration', FOOT + f" Observed pre-VF rate {tw['label'].mean():.3f}.")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2), gridspec_kw={'wspace': 0.75})
    names = {'total': 'Total', 'aleatoric': 'Aleatoric', 'epistemic': 'Epistemic', 'ensemble_variance': 'Ensemble variance',
             'variance_normalised': 'Normalised variance', 'mc_variance': 'MC Dropout variance'}
    u = uq.set_index('uncertainty').loc[list(names)]
    ax[0].barh(np.arange(len(u))[::-1], u['AUROC vs errors'] - 0.5, left=0.5, color=C1, height=0.6)
    for i, val in enumerate(u['AUROC vs errors']):
        ax[0].text(val + 0.005, len(u) - 1 - i, f'{val:.2f}', va='center', fontsize=7)
    ax[0].set_yticks(np.arange(len(u))[::-1]); ax[0].set_yticklabels(list(names.values())); ax[0].axvline(0.5, color=MUTED, lw=0.9, ls='--')
    ax[0].set_xlabel('AUROC for flagging the model\'s errors'); ax[0].grid(axis='y', visible=False)
    d20 = dq[dq['defer target'] == 0.2].set_index('uncertainty').loc[list(names)]
    yy = np.arange(len(d20))[::-1]
    ax[1].scatter(d20['pre-VF windows deferred'], yy, color=C2, marker='s', s=22, label='pre-VF windows deferred')
    ax[1].scatter(d20['control windows deferred'], yy, color=C3, marker='o', s=22, label='control windows deferred')
    ax[1].set_yticks(yy); ax[1].set_yticklabels(list(names.values())); ax[1].set_xlabel('Share deferred at a 20% target'); ax[1].legend(fontsize=7, loc='lower right')
    ax[1].grid(axis='y', visible=False)
    for a_, tag in zip(ax, 'ab'):
        a_.text(-0.42, 1.03, tag, transform=a_.transAxes, fontweight='bold')
    save(fig, 'S1_F7_uncertainty', FOOT + ' Errors at the validation threshold saved by Step 3C; deferral cut-offs from validation.')
    best_u = u['AUROC vs errors'].idxmax()
    finding('uncertainty', f'{names[best_u]} uncertainty flags errors (AUROC vs errors above 0.5)', float(u.loc[best_u, 'AUROC vs errors']), np.nan, np.nan)
    finding('uncertainty', 'Deferral raises within-patient AUROC (best case, 20%)',
            float(dq[dq['defer target'] == 0.2]['within-patient AUROC (kept)'].max() - dq[dq['defer target'] == 0.0]['within-patient AUROC (kept)'].iloc[0]),
            np.nan, np.nan)
else:
    print('  F6/F7 skipped: run the Step 3G (S1c) cell first')

# ================= F8: alarm level (Step 3D) =================
agg_file = STEP3D / 'test_alarm_metrics_aggregate.csv'
if agg_file.exists():
    ag = pd.read_csv(agg_file); table(ag.round(4), 'S1_T9_alarm_level')
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for m, col, mk, ls in [('B6_UATF_Ensemble', C1, 'o', '-'), ('B6_UATF_MCDropout', C3, '^', ':'), ('B5_Concat_Ensemble', C4, 's', '--')]:
        s = ag[ag['model'] == m].sort_values('pooled_false_alarms_per_hour')
        if len(s):
            ax.plot(s['pooled_false_alarms_per_hour'], s['pooled_event_sensitivity'], color=col, marker=mk, ls=ls, lw=1.4, ms=5, label=MODELS[m])
            if m == 'B6_UATF_Ensemble':
                for j, (_, r) in enumerate(s.iterrows()):
                    ax.annotate(f"{int(r['total_detected_events'])}/{int(r['total_positive_events'])} events, lead {r['median_fold_median_lead_min']:.0f} min",
                                (r['pooled_false_alarms_per_hour'], r['pooled_event_sensitivity']), textcoords='offset points',
                                xytext=(8, 6 if j % 2 else -12), fontsize=6.5, color=INK)
    ax.set(xlabel='False alarms per monitored hour (test)', ylabel='Event sensitivity (VF events warned 10-30 min ahead)')
    ax.legend(fontsize=7, loc='upper left')
    hours = ag['total_observed_negative_hours'].iloc[0]
    save(fig, 'S1_F8_alarm_level', f'Step 3D: thresholds chosen on validation for each false-alarm budget; 30-min refractory; '
                                    f'{int(ag["total_positive_events"].iloc[0])} VF events, {hours:.0f} h of observed SDDB negative monitoring. Exploratory budgets.')
else:
    print('  F8 skipped: run the Step 3D cell (S1d) first')

# ================= literature: protocol table only (no head-to-head claims) =================
lit = pd.DataFrame([
    {'study': 'Panjaitan et al., Medicina 2023', 'data': 'SDDB + NSRDB and other PhysioNet groups', 'evaluation': 'group classification (diseased vs normal records)',
     'reported': 'accuracy 99.30%, sensitivity 97%, specificity 99.60%', 'comparable_to_this_work': 'no - between-database contrast'},
    {'study': 'Gao & Liao, Electronics 2024', 'data': 'SDDB (+ NSRDB as control)', 'evaluation': 'segment classification within 30 min before SCD onset',
     'reported': 'accuracy 93.22%; 95.43% with NSRDB as control', 'comparable_to_this_work': 'no - accuracy on pooled segments, NSRDB contrast'},
    {'study': 'Hierarchical feature fusion, Symmetry 2025', 'data': 'SDDB + NSRDB', 'evaluation': 'inter-patient', 'reported': 'see paper',
     'comparable_to_this_work': 'partly - inter-patient, but NSRDB contrast'},
    {'study': 'This work, Part II (UATF-Net)', 'data': 'SDDB only', 'evaluation': 'within-patient AUROC, patient-wise folds, same-patient controls',
     'reported': f"{ladder.set_index('model').loc[REF, 'mean_within_patient_AUROC']:.3f} "
                 f"({ladder.set_index('model').loc[REF, 'CI_low']:.3f}-{ladder.set_index('model').loc[REF, 'CI_high']:.3f})",
     'comparable_to_this_work': 'reference'}])
table(lit, 'S1_T10_literature_protocols')

fs = pd.DataFrame(findings); table(fs, 'S1_findings_summary')
pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 90)
print('\n=== Findings, decided by the confidence intervals (no result was altered or selected on test) ===')
print(fs.to_string(index=False))
print('\nSaved to', OUT)
