"""
Step 3E: validation-only model selection.

Extracted verbatim from the project Colab notebook (cells 95).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 95 =====================
# Step 3E - Honest model selection: validation patients choose, test patients are used once
import os, json, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT = '/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II'
SOURCE = f'{PROJECT}/experiments/step3C_model_development_v3'
OUT = f'{PROJECT}/experiments/step3E_honest_selection_v1'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. Write the rules down before looking at test results ----------
PLAN = {
    'candidate_models': ['B1_HRV_RBF_SVM', 'B2_HRV_RandomForest', 'B3_ECG_CNN', 'B4_HRV_MLP',
                         'B5_Concat_Ensemble', 'B6_UATF_Ensemble', 'B6_UATF_MCDropout'],
    'rule_A': 'per fold, pick the candidate with the highest mean within-patient AUROC on VALIDATION patients',
    'rule_B': 'fixed average of all candidates on the logit scale (no choosing)',
    'primary': 'rule_A',
    'metric': 'mean within-patient AUROC on test patients, 2000-resample patient bootstrap',
    'forbidden': 'any choice that uses test labels',
}
plan_file = f'{OUT}/selection_plan.json'
if os.path.exists(plan_file):
    saved = json.load(open(plan_file)); saved.pop('written_at', None)
    assert saved == PLAN, 'Selection plan changed after it was written - not allowed'
else:
    json.dump({**PLAN, 'written_at': time.strftime('%Y-%m-%d %H:%M:%S')}, open(plan_file, 'w'), indent=2)
print('Plan locked:', plan_file)

KEY = ['patient_id', 'start_idx', 'end_idx', 'label']
MODELS = PLAN['candidate_models']

def load_split(fold, split):
    # one table per fold/split: one probability column per candidate model, rows matched by window
    table = None
    for model in MODELS:
        part = pd.read_csv(f'{SOURCE}/F{fold}/predictions/{model}_{split}_predictions.csv')[KEY + ['probability']]
        part = part.rename(columns={'probability': model})
        table = part if table is None else table.merge(part, on=KEY, how='inner')
    return table

def within_patient_auroc(table, column):
    scores = {}
    for patient, group in table.groupby('patient_id'):
        if group['label'].nunique() == 2:          # patients with only one class cannot be scored
            scores[patient] = roc_auc_score(group['label'], group[column])
    return pd.Series(scores)

def to_logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))

# ---------- 2. Apply the rules fold by fold ----------
results = {'rule_A_selected': [], 'rule_B_average': [], 'B6_UATF_Ensemble': []}
chosen = {}
for fold in range(1, 6):
    validation, test = load_split(fold, 'validation'), load_split(fold, 'test')
    validation_scores = {m: within_patient_auroc(validation, m).mean() for m in MODELS}
    winner = max(validation_scores, key=validation_scores.get)          # chosen on validation only
    chosen[fold] = {'model': winner, 'validation_auroc': round(validation_scores[winner], 3)}
    results['rule_A_selected'].append(within_patient_auroc(test, winner))
    test['average_logit'] = to_logit(test[MODELS].values).mean(axis=1)
    results['rule_B_average'].append(within_patient_auroc(test, 'average_logit'))
    results['B6_UATF_Ensemble'].append(within_patient_auroc(test, 'B6_UATF_Ensemble'))
print('Model chosen by validation patients in each fold:')
for fold, info in chosen.items():
    print(f'  F{fold}: {info["model"]} (validation AUROC {info["validation_auroc"]})')

# ---------- 3. Report with patient bootstrap ----------
rng = np.random.default_rng(0)
per_patient = pd.DataFrame({name: pd.concat(parts) for name, parts in results.items()})
rows = []
for name in per_patient.columns:
    values = per_patient[name].dropna().values
    boots = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(2000)]
    rows.append({'method': name, 'patients': len(values), 'within_patient_AUROC': round(values.mean(), 3),
                 'CI_low': round(np.percentile(boots, 2.5), 3), 'CI_high': round(np.percentile(boots, 97.5), 3),
                 'patients_below_0.5': int((values < 0.5).sum())})
summary = pd.DataFrame(rows)
print('\n=== Step 3E: honest selection (test patients used once) ===')
print(summary.to_string(index=False))

print('\nPaired difference vs UATF Ensemble:')
for name in ['rule_A_selected', 'rule_B_average']:
    diff = (per_patient[name] - per_patient['B6_UATF_Ensemble']).dropna().values
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    print(f'  {name}: {diff.mean():+.3f} (95% CI {np.percentile(boots, 2.5):+.3f} to {np.percentile(boots, 97.5):+.3f})'
          f' | better in {int((diff > 0).sum())}/{len(diff)} patients')

summary.to_csv(f'{OUT}/selection_summary.csv', index=False)
per_patient.round(4).to_csv(f'{OUT}/per_patient_auroc.csv')
json.dump(chosen, open(f'{OUT}/models_chosen_by_validation.json', 'w'), indent=2)
print('\nSaved to', OUT)
