"""
E2: paired bootstrap + Wilcoxon with Holm correction (Table 2).

Extracted verbatim from the project Colab notebook (cells 157).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 157 =====================
# =====================================================================
# STUDY 1 - E2: multiplicity-adjusted model comparisons (Table 2), saved predictions only
#   per-patient within-patient AUROC for every model -> paired difference vs UATF-Net ensemble
#   two p-values per comparison: paired patient bootstrap (10,000) and exact Wilcoxon signed-rank
#   Holm correction across the 8 comparisons (family = Table 2). Nothing is retrained.
# =====================================================================
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

STEP3C = Path('/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II/experiments/step3C_model_development_v3')
OUT = STEP3C.parent / 'step3K_multiplicity_v1'; OUT.mkdir(exist_ok=True)
REF = 'B6_UATF_Ensemble'
MODELS = {'B1_HRV_RBF_SVM': 'HRV only: Gaussian SVM', 'B2_HRV_RandomForest': 'HRV only: random forest',
          'B4_HRV_MLP': 'HRV only: MLP', 'B3_ECG_CNN': 'ECG only: CNN',
          'B5_Concat_Single': 'Concatenation (single)', 'B5_Concat_Ensemble': 'Concatenation (ensemble)',
          'B6_UATF_Single': 'UATF-Net (single)', 'B6_UATF_MCDropout': 'UATF-Net (MC dropout)'}

# ---------- 1. per-patient within-patient AUROC for every model ----------
def per_patient(model):
    rows = []
    for fold in range(1, 6):
        f = STEP3C / f'F{fold}' / 'predictions' / f'{model}_test_predictions.csv'
        assert f.exists(), f'missing {f}'
        p = pd.read_csv(f)
        for pid, g in p.groupby('patient_id'):
            if g['label'].nunique() == 2:
                rows.append({'patient': pid, model: roc_auc_score(g['label'], g['probability'])})
    return pd.DataFrame(rows).set_index('patient')

auc = pd.concat([per_patient(m) for m in [REF] + list(MODELS)], axis=1)
print(f'Patients with both classes: {len(auc)} | UATF-Net mean within-patient AUROC = {auc[REF].mean():.4f} (Table 1: 0.7228)')

# ---------- 2. paired tests vs UATF-Net ensemble ----------
rng = np.random.default_rng(2026)
B = 10_000
rows = []
for model, label in MODELS.items():
    d = (auc[REF] - auc[model]).dropna().values
    idx = rng.integers(0, len(d), size=(B, len(d)))
    boot = d[idx].mean(axis=1)
    p_boot = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    p_boot = max(p_boot, 1 / B)                                   # resolution limit of the bootstrap
    p_wil = wilcoxon(d, alternative='two-sided', method='exact').pvalue if np.any(d != 0) else 1.0
    rows.append({'comparison': f'UATF-Net ensemble minus {label}', 'patients': len(d), 'mean_difference': d.mean(),
                 'CI_low': np.percentile(boot, 2.5), 'CI_high': np.percentile(boot, 97.5),
                 'UATF_better_in': int((d > 0).sum()), 'p_bootstrap': p_boot, 'p_wilcoxon': p_wil})
res = pd.DataFrame(rows)

# ---------- 3. Holm step-down correction over the 8 comparisons ----------
def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj
res['p_bootstrap_holm'] = holm(res['p_bootstrap'])
res['p_wilcoxon_holm'] = holm(res['p_wilcoxon'])
res['significant_after_Holm'] = (res['p_bootstrap_holm'] < 0.05) | (res['p_wilcoxon_holm'] < 0.05)
res.to_csv(OUT / 'S1_T2_paired_vs_UATF_holm.csv', index=False)

pd.set_option('display.width', 200)
print('\n' + res.round({'mean_difference': 3, 'CI_low': 3, 'CI_high': 3, 'p_bootstrap': 4, 'p_wilcoxon': 4,
                       'p_bootstrap_holm': 4, 'p_wilcoxon_holm': 4}).to_string(index=False))
print(f'\nSaved: {OUT / "S1_T2_paired_vs_UATF_holm.csv"}')
