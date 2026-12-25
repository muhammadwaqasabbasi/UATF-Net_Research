# =====================================================================
# STUDY 1 - Gate behaviour and model footprint of UATF-Net (reads saved checkpoints; trains nothing)
#
#  Part 1  What the quality gate does. For a fixed sample of test windows in every fold, each of the 5 saved
#          UATF-Net members is run under four input conditions and the mean gate value g (weight on the ECG
#          branch; 1 - g goes to HRV) is recorded:
#            original           the window as recorded
#            ECG 20% invalid    both leads marked invalid (and zeroed) over a contiguous 20% of the window
#            ECG 50% invalid    the same over 50%
#            HRV unavailable    HRV features set to 0 and both availability flags set to "not available"
#          If the gate is quality-aware, g should fall when the ECG is corrupted and rise when HRV is missing.
#          Natural variation is also reported (g against the window's own invalid fraction), but note that
#          windows with more than 1% invalid samples were excluded by design, so natural variation is small.
#  Part 2  Footprint: trainable parameters per member, and inference time for one 300-s window
#          (batch 1, median of 200 runs after 20 warm-up runs), on CPU and, if present, GPU.
#
# Reuses the Step 3C definitions exactly as Step 3I did. Writes only to experiments/step3M_gate_footprint_v1.
# =====================================================================
import json, re, ast, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr

def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)

# ---------- Step 3C definitions (same loader as Step 3I) ----------
if 'S' not in globals() or S.get('CONFIG_HASH') != '33716d7e3ec731f2':
    log('Loading Step 3C definitions (first time takes ~2-3 min)')
    src = ''.join(json.load(open('/content/drive/MyDrive/Colab Notebooks/UATF-Net .ipynb'))['cells'][85]['source'])
    lines = src.splitlines()
    setup = '\n'.join(lines[:next(i for i, l in enumerate(lines) if re.match(r'^for\s+fold\s+in', l))])
    kept = [ast.get_source_segment(setup, n) for n in ast.parse(setup).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            or not any(k in ast.get_source_segment(setup, n) for k in ('write_text', 'to_csv', 'json.dump(', '.unlink('))]
    S = {'__name__': 'step3c_definitions'}
    exec(compile('\n\n'.join(kept), 'step3C_setup', 'exec'), S)
assert S['CONFIG_HASH'] == '33716d7e3ec731f2'
DEVICE, STEP3C = S['DEVICE'], S['OUT_DIR']
OUT = S['ROOT'] / 'experiments' / 'step3M_gate_footprint_v1'; OUT.mkdir(parents=True, exist_ok=True)
N_PER_FOLD = 600

def fold_stats(fold):
    s = json.load(open(STEP3C / f'F{fold}' / 'train_only_normalisation.json'))
    return {int(k): v for k, v in s['ecg'].items()}, {int(k): v for k, v in s['hrv'].items()}

def load_member(fold, k):
    saved = torch.load(STEP3C / f'F{fold}' / 'checkpoints' / f'B6_UATF_M{k}.pt', map_location=DEVICE, weights_only=False)
    m = S['ForecastModel']('uatf').to(DEVICE); m.load_state_dict(saved['model']); m.eval()
    return m

def corrupt_ecg(x, inv, share):
    x2, inv2 = x.clone(), inv.clone()
    L = x.shape[-1]; a = int(L * (1 - share) / 2); b = a + int(L * share)
    x2[..., a:b] = 0; inv2[..., a:b] = True
    return x2, inv2

# ---------- Part 1: gate under controlled input changes ----------
rows = []
with torch.no_grad():
    for fold in S['FOLDS']:
        df = S['load_fold_manifest'](fold)
        test = df[df['split'] == 'test']
        sample = test.sample(min(N_PER_FOLD, len(test)), random_state=fold).reset_index(drop=True)
        raw, av = S['attach_raw_hrv'](sample)
        ecg_stats, hrv_stats = fold_stats(fold)
        ds = S['ECGHRVDataset'](sample, S['hrv_transform'](raw, av, hrv_stats), av, ecg_stats)
        loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
        per_member = []
        for k in range(1, S['ENSEMBLE_SIZE'] + 1):
            model = load_member(fold, k)
            res = {c: [] for c in ('original', 'ECG 20% invalid', 'ECG 50% invalid', 'HRV unavailable')}
            nat_inv, nat_hrv = [], []
            for batch in loader:
                x, inv, hrv, avb, _ = S['to_device'](batch)
                conds = {'original': (x, inv, hrv, avb),
                         'ECG 20% invalid': (*corrupt_ecg(x, inv, 0.2), hrv, avb),
                         'ECG 50% invalid': (*corrupt_ecg(x, inv, 0.5), hrv, avb),
                         'HRV unavailable': (x, inv, torch.zeros_like(hrv), torch.zeros_like(avb))}
                for c, (xx, ii, hh, aa) in conds.items():
                    _, g = model(xx, ii, hh, aa, return_gate=True)
                    res[c].append(g.mean(dim=1).cpu().numpy())
                if k == 1:
                    nat_inv.append(inv.float().mean(dim=-1).max(dim=1).values.cpu().numpy())
                    nat_hrv.append(avb.float().sum(dim=1).cpu().numpy())
            per_member.append({c: np.concatenate(v) for c, v in res.items()})
            if k == 1:
                inv_frac, hrv_avail = np.concatenate(nat_inv), np.concatenate(nat_hrv)
            del model; torch.cuda.empty_cache()
        g = {c: np.mean([m[c] for m in per_member], axis=0) for c in per_member[0]}   # ensemble-mean gate per window
        for i in range(len(sample)):
            rows.append({'fold': fold, 'patient': sample.loc[i, 'patient_id'], 'label': int(sample.loc[i, 'label']),
                         'invalid_fraction': float(inv_frac[i]), 'hrv_leads_available': int(hrv_avail[i]),
                         **{f'g_{c}': float(g[c][i]) for c in g}})
        log(f'F{fold}: {len(sample)} windows done')

G = pd.DataFrame(rows); G.to_csv(OUT / 'gate_per_window.csv', index=False)
rng = np.random.default_rng(0)
def pboot(v, groups):   # mean and 95% CI by resampling patients
    d = pd.DataFrame({'v': v, 'p': groups}); pm = d.groupby('p')['v'].mean().values
    b = [rng.choice(pm, len(pm)).mean() for _ in range(2000)]
    return f"{pm.mean():.3f} ({np.percentile(b, 2.5):.3f} to {np.percentile(b, 97.5):.3f})"

summary = [{'condition': 'original', 'mean ECG weight g (patient CI)': pboot(G['g_original'], G['patient']),
            'change vs original (patient CI)': '-', 'windows moving in expected direction': '-'}]
for c, sign in [('ECG 20% invalid', -1), ('ECG 50% invalid', -1), ('HRV unavailable', +1)]:
    d = G[f'g_{c}'] - G['g_original']
    summary.append({'condition': c, 'mean ECG weight g (patient CI)': pboot(G[f'g_{c}'], G['patient']),
                    'change vs original (patient CI)': pboot(d, G['patient']),
                    'windows moving in expected direction': f"{(np.sign(d) == sign).mean():.1%}"})
summary = pd.DataFrame(summary); summary.to_csv(OUT / 'gate_summary.csv', index=False)
rho, p = spearmanr(G['invalid_fraction'], G['g_original'])
print('\n=== Part 1: gate (ECG weight) under controlled input changes ===')
print(f"windows: {len(G)} from {G['patient'].nunique()} test patients (pre-VF {int(G['label'].sum())})")
print(summary.to_string(index=False))
print(f"\nNatural variation: invalid fraction in sampled windows ranges {G['invalid_fraction'].min():.4f}-{G['invalid_fraction'].max():.4f}; "
      f"Spearman rho(g, invalid fraction) = {rho:.3f} (p = {p:.3g})")
print('windows by HRV leads available:', G['hrv_leads_available'].value_counts().sort_index().to_dict())
print('mean g by HRV leads available:', G.groupby('hrv_leads_available')['g_original'].mean().round(3).to_dict())

# ---------- Part 2: parameters and latency ----------
print('\n=== Part 2: footprint ===')
m = S['ForecastModel']('uatf')
n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
print(f'Trainable parameters per member: {n_params:,} ({5 * n_params:,} for the 5-member ensemble)')
batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)))
def time_it(device):
    mm = S['ForecastModel']('uatf').to(device).eval()
    x, inv, hrv, avb, _ = S['to_device'](batch)
    x, inv, hrv, avb = (t.to(device) for t in (x, inv, hrv, avb))
    ts = []
    with torch.no_grad():
        for i in range(220):
            if device == 'cuda': torch.cuda.synchronize()
            t0 = time.perf_counter(); mm(x, inv, hrv, avb)
            if device == 'cuda': torch.cuda.synchronize()
            if i >= 20: ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))
cpu_ms = time_it('cpu')
print(f'CPU ({torch.get_num_threads()} threads): {cpu_ms:.2f} ms per member per 300-s window; {5 * cpu_ms:.1f} ms for the ensemble')
if torch.cuda.is_available():
    gpu_ms = time_it('cuda')
    print(f'GPU ({torch.cuda.get_device_name(0)}): {gpu_ms:.2f} ms per member; {5 * gpu_ms:.1f} ms for the ensemble')
print('(model forward pass only; preprocessing and HRV extraction not included. Window update interval: 60 s.)')
json.dump({'params_per_member': n_params, 'cpu_ms_per_member': cpu_ms,
           'gpu_ms_per_member': gpu_ms if torch.cuda.is_available() else None}, open(OUT / 'footprint.json', 'w'), indent=2)
print('\nSaved to', OUT)
