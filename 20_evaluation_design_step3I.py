"""
Step 3I: Design A (within-patient) vs B (NSRDB controls) vs C (base-paper SDDB vs NSRDB).

Extracted verbatim from the project Colab notebook (cells 155).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 155 =====================
# =====================================================================
# STUDY 1 - Step 3I (v3): evaluation-design comparison - resumable, with progress
#   Design A  within-patient: saved pre-VF scores vs same-patient controls
#   Design B  same saved pre-VF scores vs NSRDB windows scored by the same frozen fold models
#   Design C  base-paper setting: Gaussian SVM on HRV trained+tested SDDB pre-VF vs NSRDB (record-disjoint)
# Each fold is saved when finished; re-running skips finished folds. Step 3C files are only read.
# =====================================================================
import json, re, ast, time, gc
from pathlib import Path
import numpy as np, pandas as pd, torch, joblib
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)

# ---------- 1. Step 3C definitions (loaded once per session) ----------
if 'S' not in globals() or S.get('CONFIG_HASH') != '33716d7e3ec731f2':
    log('Loading Step 3C definitions (first time takes ~2-3 min: local cache copy)')
    # Repository version: the Step 3C setup is read from scripts/phase3_models/14_model_development_step3C.py
    # (in the notebook it was read from cell 85 of 'UATF-Net .ipynb'; the code is identical).
    src = (Path(__file__).resolve().parents[1] / 'phase3_models' / '14_model_development_step3C.py').read_text() if '__file__' in globals() else ''.join(json.load(open('/content/drive/MyDrive/Colab Notebooks/UATF-Net .ipynb'))['cells'][85]['source'])
    lines = src.splitlines()
    setup = '\n'.join(lines[:next(i for i, l in enumerate(lines) if re.match(r'^for\s+fold\s+in', l))])
    kept = [ast.get_source_segment(setup, n) for n in ast.parse(setup).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            or not any(k in ast.get_source_segment(setup, n) for k in ('write_text', 'to_csv', 'json.dump(', '.unlink('))]
    S = {'__name__': 'step3c_definitions'}
    exec(compile('\n\n'.join(kept), 'step3C_setup', 'exec'), S)
assert S['CONFIG_HASH'] == '33716d7e3ec731f2'
DEVICE, STEP3C, FEATURES = S['DEVICE'], S['OUT_DIR'], S['FEATURES']
OUT = S['ROOT'] / 'experiments' / 'step3I_between_database_v1'
(OUT / 'folds').mkdir(parents=True, exist_ok=True)
log('Definitions ready | device', DEVICE)

# ---------- 2. NSRDB controls (fixed sample of 150 windows per record, same quality rule) ----------
nsr_file = OUT / 'nsrdb_sample.csv'
if nsr_file.exists():
    nsr = pd.read_csv(nsr_file)
else:
    nsr = S['normalise_keys'](pd.read_csv(S['MANIFEST_DIR'] / 'NSRDB_separate_control_paired_manifest.csv', low_memory=False))
    use_col = next((c for c in ('paired_use_for_model', 'use_for_model') if c in nsr.columns), None)
    if use_col:
        nsr = nsr[S['to_bool'](nsr[use_col])]
    if 'dataset' not in nsr.columns:
        nsr['dataset'] = 'NSRDB'
    nsr = pd.concat([g.sample(min(len(g), 150), random_state=0) for _, g in nsr.groupby('record_id')]).reset_index(drop=True)
    ok = [max(S['read_window'](getattr(r, f'ch{c}_ecg_npz_path'), int(r.start_idx), int(r.end_idx))[1].mean() for c in (0, 1))
          <= S['MAX_INVALID_FRACTION'] for r in nsr.itertuples(index=False)]
    nsr = nsr[np.array(ok)].reset_index(drop=True)
    nsr.to_csv(nsr_file, index=False)
nsr['label'] = 0
# keep record_id in the same type the HRV lookup was built with
nsr['record_id'] = nsr['record_id'].astype(type(S['load_fold_manifest'](1)['record_id'].iloc[0]))

def attach_hrv(df):
    raw = np.full((len(df), 2, len(FEATURES)), np.nan, np.float32); av = np.zeros((len(df), 2), bool); found = np.ones(len(df), bool)
    for i, r in enumerate(df[['dataset', 'record_id', 'start_idx', 'end_idx']].itertuples(index=False)):
        for ch in (0, 1):
            key = (r.dataset, r.record_id, ch, int(r.start_idx), int(r.end_idx))
            if key not in S['HRV_LOOKUP']:
                found[i] = False; continue
            if S['HRV_LOOKUP'][key] is not None:
                raw[i, ch] = S['HRV_LOOKUP'][key]; av[i, ch] = True
    return raw, av, found

nsr_raw, nsr_av, found = attach_hrv(nsr)
nsr, nsr_raw, nsr_av = nsr[found].reset_index(drop=True), nsr_raw[found], nsr_av[found]
records = sorted(nsr['record_id'].astype(str).unique())
nsr['nsr_group'] = nsr['record_id'].astype(str).map({r: i % 5 + 1 for i, r in enumerate(records)})
log(f'NSRDB controls: {len(nsr)} windows, {len(records)} records, HRV rows found {found.mean():.0%}')

# ---------- 3. scoring with visible progress ----------
def fold_stats(fold):
    s = json.load(open(STEP3C / f'F{fold}' / 'train_only_normalisation.json'))
    return {int(k): v for k, v in s['ecg'].items()}, {int(k): v for k, v in s['hrv'].items()}

@torch.no_grad()
def score_uatf(fold, df, raw, av, label):
    ecg_stats, hrv_stats = fold_stats(fold)
    z = S['hrv_transform'](raw, av, hrv_stats)
    ds = S['ECGHRVDataset'](df.reset_index(drop=True), z, av, ecg_stats)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    members = []
    for k in range(1, S['ENSEMBLE_SIZE'] + 1):
        saved = torch.load(STEP3C / f'F{fold}' / 'checkpoints' / f'B6_UATF_M{k}.pt', map_location=DEVICE, weights_only=False)
        model = S['ForecastModel']('uatf').to(DEVICE); model.load_state_dict(saved['model']); model.eval()
        out, done = [], 0
        for batch in loader:
            x, inv, hrv, avb, _ = S['to_device'](batch)
            out.append(torch.sigmoid(model(x, inv, hrv, avb)).cpu().numpy()); done += len(x)
            if done % 640 == 0 or done == len(ds):
                log(f'   F{fold} {label} member {k}/5: {done}/{len(ds)} windows')
        members.append(np.concatenate(out))
        del model, saved; torch.cuda.empty_cache()
    return np.mean(members, axis=0)

def hrv_matrix(z, av):
    return np.concatenate([z.reshape(len(z), -1), av.astype(np.float32)], axis=1)

def score_svm(fold, raw, av):
    _, hrv_stats = fold_stats(fold)
    clf = joblib.load(STEP3C / f'F{fold}' / 'checkpoints' / 'B1_HRV_RBF_SVM.joblib')
    return clf.predict_proba(hrv_matrix(S['hrv_transform'](raw, av, hrv_stats), av))[:, 1]

def saved_predictions(fold, model):
    p = pd.read_csv(STEP3C / f'F{fold}' / 'predictions' / f'{model}_test_predictions.csv')
    p['record_id'] = p['record_id'].astype(str)          # text key, same as the manifest side below
    p['start_idx'] = p['start_idx'].astype('int64')
    return p

def as_key(df):
    k = df[['record_id', 'start_idx']].copy()
    k['record_id'] = k['record_id'].astype(str); k['start_idx'] = k['start_idx'].astype('int64')
    return k

def auc(pos, neg):
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]) if len(pos) and len(neg) else np.nan

# ---------- 4. one fold at a time, saved when done ----------
for fold in S['FOLDS']:
    if (OUT / 'folds' / f'F{fold}_designs_A_B.csv').exists() and (OUT / 'folds' / f'F{fold}_design_C.json').exists():
        log(f'F{fold}: already done, skipped'); continue
    t0 = time.time(); log(f'===== F{fold} =====')
    df = S['load_fold_manifest'](fold)
    test = df[df['split'] == 'test'].reset_index(drop=True)

    # reproduction check (200 test windows) - must match the saved Step 3C predictions
    check = test.sample(min(200, len(test)), random_state=fold).reset_index(drop=True)
    raw_c, av_c = S['attach_raw_hrv'](check)
    for model, new in [('B6_UATF_Ensemble', score_uatf(fold, check, raw_c, av_c, 'check')),
                       ('B1_HRV_RBF_SVM', score_svm(fold, raw_c, av_c))]:
        merged = as_key(check).assign(new=new).merge(
            saved_predictions(fold, model)[['record_id', 'start_idx', 'probability']], on=['record_id', 'start_idx'])
        diff = float(np.abs(merged['new'] - merged['probability']).max())
        log(f'F{fold} {model}: reproduced {len(merged)}/{len(check)} saved predictions, max |difference| = {diff:.2e}')
        assert len(merged) == len(check) and diff < 1e-3, 'Cannot reproduce saved predictions - paste this output'

    # Designs A and B
    nsr_uatf = score_uatf(fold, nsr, nsr_raw, nsr_av, 'NSRDB')
    nsr_svm = score_svm(fold, nsr_raw, nsr_av)
    rows = []
    for model, file, nsr_scores in [('UATF-Net', 'B6_UATF_Ensemble', nsr_uatf), ('B1 Gaussian SVM', 'B1_HRV_RBF_SVM', nsr_svm)]:
        for pid, g in saved_predictions(fold, file).groupby('patient_id'):
            pre, own = g.loc[g['label'] == 1, 'probability'].values, g.loc[g['label'] == 0, 'probability'].values
            rows.append({'fold': fold, 'patient': pid, 'model': model, 'A_within_patient': auc(pre, own),
                         'B_controls_NSRDB': auc(pre, nsr_scores), 'pre_VF': len(pre), 'own_controls': len(own)})
    pd.DataFrame(rows).to_csv(OUT / 'folds' / f'F{fold}_designs_A_B.csv', index=False)

    # Design C (base-paper setting)
    _, hrv_stats = fold_stats(fold)
    C_value = float(json.load(open(STEP3C / f'F{fold}' / 'checkpoints' / 'B1_HRV_RBF_SVM_tuning.json'))['selected_parameter'].split('=')[1])
    X, Y = {}, {}
    for split in ('train', 'test'):
        pos = df[(df['split'] == split) & (df['label'] == 1)].reset_index(drop=True)
        raw_p, av_p = S['attach_raw_hrv'](pos)
        m = (nsr['nsr_group'].values != fold) if split == 'train' else (nsr['nsr_group'].values == fold)
        X[split] = np.r_[hrv_matrix(S['hrv_transform'](raw_p, av_p, hrv_stats), av_p),
                         hrv_matrix(S['hrv_transform'](nsr_raw[m], nsr_av[m], hrv_stats), nsr_av[m])]
        Y[split] = np.r_[np.ones(len(pos)), np.zeros(int(m.sum()))]
    svm = SVC(kernel='rbf', C=C_value, gamma='scale', probability=True, class_weight='balanced',
              random_state=S['SEED'] + fold).fit(X['train'], Y['train'])
    p = svm.predict_proba(X['test'])[:, 1]; pred = (p >= 0.5).astype(int); yt = Y['test']
    res = {'fold': fold, 'AUROC': float(roc_auc_score(yt, p)), 'accuracy': float((pred == yt).mean()),
           'sensitivity': float(pred[yt == 1].mean()), 'specificity': float(1 - pred[yt == 0].mean()),
           'test_pre_VF': int(yt.sum()), 'test_NSRDB': int((yt == 0).sum()), 'C': C_value}
    json.dump(res, open(OUT / 'folds' / f'F{fold}_design_C.json', 'w'), indent=2)
    log(f'F{fold} saved | Design C AUROC {res["AUROC"]:.3f} | {(time.time() - t0) / 60:.1f} min')
    gc.collect(); torch.cuda.empty_cache()

# ---------- 5. summary over all folds ----------
rng = np.random.default_rng(0)
def boot(values):
    v = np.asarray([x for x in values if np.isfinite(x)]); b = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return round(v.mean(), 4), round(np.percentile(b, 2.5), 4), round(np.percentile(b, 97.5), 4), len(v)

ab = pd.concat([pd.read_csv(f) for f in sorted((OUT / 'folds').glob('F*_designs_A_B.csv'))])
dc = pd.DataFrame([json.load(open(f)) for f in sorted((OUT / 'folds').glob('F*_design_C.json'))])
ab.to_csv(OUT / 'per_patient_designs_A_B.csv', index=False); dc.to_csv(OUT / 'design_C_per_fold.csv', index=False)
cols = ['model', 'design', 'mean_AUROC', 'CI_low', 'CI_high', 'n']
summary = []
for model, g in ab.groupby('model'):
    for d in ['A_within_patient', 'B_controls_NSRDB']:
        summary.append(dict(zip(cols, [model, d, *boot(g[d])])))
    both = g.dropna(subset=['A_within_patient', 'B_controls_NSRDB'])
    summary.append(dict(zip(cols, [model, 'B minus A (paired)', *boot(both['B_controls_NSRDB'] - both['A_within_patient'])])))
summary.append(dict(zip(cols, ['SVM trained SDDB vs NSRDB', 'C_base_paper_setting', *boot(dc['AUROC'])])))
summary = pd.DataFrame(summary); summary.to_csv(OUT / 'between_database_summary.csv', index=False)
print('\n' + '=' * 78); print(summary.to_string(index=False))
print('\nDesign C per fold:'); print(dc.round(3).to_string(index=False))
print('Design C mean accuracy / sensitivity / specificity:', dc[['accuracy', 'sensitivity', 'specificity']].mean().round(3).to_dict())
