"""
E1: placebo time-shift control.

Extracted verbatim from the project Colab notebook (cells 156).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 156 =====================
# ===== Study 1 - E1 placebo (time-shift) control, saved predictions only =====
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
STEP3C = Path('/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II/experiments/step3C_model_development_v3')
OUT = STEP3C.parent / 'step3J_placebo_v1'; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
def boot(v):
    v = np.asarray([x for x in v if np.isfinite(x)]); b = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return round(v.mean(), 3), round(np.percentile(b, 2.5), 3), round(np.percentile(b, 97.5), 3), len(v)
def auc(pos, neg):
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]) if len(pos) > 1 and len(neg) > 1 else np.nan

rows = []
for model in ['B6_UATF_Ensemble', 'B1_HRV_RBF_SVM']:
    for fold in range(1, 6):
        p = pd.read_csv(STEP3C / f'F{fold}' / 'predictions' / f'{model}_test_predictions.csv')
        if fold == 1 and model == 'B6_UATF_Ensemble':
            print('lead_time_min range by label:\n', p.groupby('label')['lead_time_min'].describe()[['min', 'max']])
        for pid, g in p.groupby('patient_id'):
            real = auc(g.loc[g.label == 1, 'probability'], g.loc[g.label == 0, 'probability'])
            ctrl = g[g.label == 0]
            placebo = auc(ctrl.loc[ctrl.lead_time_min.between(90, 110), 'probability'],   # same 20-min width as 10-30
                          ctrl.loc[ctrl.lead_time_min >= 130, 'probability'])             # same kind of gap as the real design
            rows.append({'model': model, 'fold': fold, 'patient': pid, 'real': real, 'placebo': placebo})
df = pd.DataFrame(rows); df.to_csv(OUT / 'placebo_per_patient.csv', index=False)
for model, g in df.groupby('model'):
    both = g.dropna(subset=['real', 'placebo'])
    print(f'\n{model}\n  real    {boot(g.real)}\n  placebo {boot(g.placebo)}\n  real - placebo (paired) {boot(both.real - both.placebo)}')
