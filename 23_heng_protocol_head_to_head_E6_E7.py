# =====================================================================
# STUDY 1 - E6 + E7: head-to-head with Heng et al. 2025 on THEIR protocol, plus a placebo check of that protocol
#
# Heng et al. (EURASIP JASP 2025, doi 10.1186/s13634-025-01250-7), as published:
#   38 records = 20 SDDB (VF onset reference) + 18 NSRDB (2-hour mark as reference), first ECG channel only
#   91 non-overlapping 1-min segments per record ending at the reference (3,458 segments)
#   4th-order Butterworth 1-30 Hz, Hamilton-Tompkins R peaks, HRV per 1-min segment
#   leave-one-record-out (38 folds); each fold trains on the 4th-minute segment of the other 37 records
#   final model: hurst_rs + sd2 + rmssd, Gaussian SVM; trailing moving average of the SVM output (5/10/15 min),
#   alarm at 0.5; a record is "positive" if any smoothed output reaches 0.5
#   headline (10-min smoothing): sensitivity 100%, specificity 77.78% (14/18), accuracy 89.47%, earliest 77.0 min
#
# Pre-registered here, BEFORE any result is seen (written to prereg.json first):
#   H0  Heng replica            hurst_rs+sd2+rmssd, Gaussian SVM (kernel scale 1.7), trained on 4th-minute segments
#   H1  our HRV pipeline        same protocol and decision rule; trained on ALL 91 segments of the 37 training records,
#                               15 HRV features (Heng's 9 + ours), XQRS peaks (validated in Step 2A), class-weighted RF
#   H2  hybrid ECG+HRV (opt.)   UATF-style gated fusion adapted to 1-min ECG, same training data as H1, fixed 15 epochs
#   Primary endpoint: record-level accuracy at the 10-min smoothing window (Heng's headline setting), threshold 0.5.
#   Secondary: sensitivity, specificity, earliest alarm, segment-level AUROC, results for 5 and 15 min.
#   Paired test H1 vs H0 and H2 vs H0: exact McNemar on the 38 records. Nothing is tuned on held-out records.
#   E7 placebo: SDDB records with >= 271 min before VF also get a 91-min block ending 180 min before VF, scored by the
#   model that did not see that record. If the alarm rate there is >= 80% of the rate on the real pre-VF block,
#   the protocol is judged to detect the disease state rather than imminent VF.
#
# Reads raw PhysioNet WFDB files only. Writes to experiments/step3L_heng_protocol_v1. Touches no earlier step.
# =====================================================================
import os, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import wfdb
from wfdb.processing import xqrs_detect
from scipy.signal import butter, sosfilt, resample_poly
from scipy.stats import binomtest
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
try:
    import neurokit2 as nk
except ImportError:
    os.system('pip -q install neurokit2'); import neurokit2 as nk

RUN_HYBRID = True          # H2 needs a GPU runtime; set False to run H0/H1/E7 only
SEED = 2026
PROJECT = Path('/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II')
SDDB, NSRDB = PROJECT / 'datasets' / 'SDDB', PROJECT / 'datasets' / 'NSRDB'
OUT = PROJECT / 'experiments' / 'step3L_heng_protocol_v1'; OUT.mkdir(parents=True, exist_ok=True)
N_SEG, SEG_S, LEAD_IN_S = 91, 60, 120
SMOOTH = [5, 10, 15]; PRIMARY_W = 10; THR = 0.5
HENG_FEATS = ['hurst_rs', 'sd2', 'rmssd']
OUR_FEATS = ['mean_rr', 'mean_hr', 'rr_std', 'rr_cv', 'rmssd', 'pnn50', 'sd1', 'sd2', 'sd_ratio', 'dfa_alpha1',
             'hurst_rs', 'rr_iqr', 'n_beats', 'rr_reject_frac', 'mad_rr']
PLACEBO_END_MIN = 180

def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)

prereg = dict(protocol='Heng et al. 2025, leave-one-record-out, 91 x 1-min segments, first channel',
              primary='record-level accuracy, 10-min trailing moving average, threshold 0.5',
              models={'H0': 'hurst_rs+sd2+rmssd, Gaussian SVM, kernel scale 1.7, standardised, 4th-minute training',
                      'H1': f'{len(OUR_FEATS)} HRV features, XQRS peaks, RF (500 trees, min_samples_leaf 5, balanced), all 91 segments',
                      'H2': 'gated ECG(1-min, 128 Hz)+HRV fusion, AdamW 1e-3, 15 epochs fixed, balanced loss' if RUN_HYBRID else 'not run'},
              paired_test='exact McNemar on per-record correctness vs H0',
              placebo=f'SDDB block ending {PLACEBO_END_MIN} min before VF, records with >= {PLACEBO_END_MIN + N_SEG} min history',
              placebo_rule='alarm rate on placebo >= 0.8 x alarm rate on real block -> protocol detects disease state',
              seed=SEED, written=time.strftime('%Y-%m-%d %H:%M:%S'))
if not (OUT / 'prereg.json').exists():
    json.dump(prereg, open(OUT / 'prereg.json', 'w'), indent=2)
log('pre-registration:', OUT / 'prereg.json')

# ---------- 1. HRV features for a series of RR intervals (seconds) ----------
def dfa_alpha1(rr):
    if len(rr) < 20: return np.nan
    y = np.cumsum(rr - rr.mean()); F, ns = [], np.arange(4, 17)
    for n in ns:
        k = len(y) // n
        if k < 2: return np.nan
        seg = y[:k * n].reshape(k, n); t = np.arange(n)
        res = [s - np.polyval(np.polyfit(t, s, 1), t) for s in seg]
        F.append(np.sqrt(np.mean(np.square(res))))
    F = np.asarray(F)
    return np.polyfit(np.log(ns), np.log(F), 1)[0] if np.all(F > 0) else np.nan

def hurst_rs(rr):
    if len(rr) < 32: return np.nan
    sizes = np.unique(np.floor(np.logspace(np.log10(8), np.log10(len(rr) // 2), 8)).astype(int)); rs = []
    for n in sizes:
        vals = []
        for i in range(len(rr) // n):
            s = rr[i * n:(i + 1) * n]; z = np.cumsum(s - s.mean()); sd = s.std()
            if sd > 0: vals.append((z.max() - z.min()) / sd)
        rs.append(np.mean(vals) if vals else np.nan)
    rs = np.asarray(rs); ok = np.isfinite(rs) & (rs > 0)
    return np.polyfit(np.log(sizes[ok]), np.log(rs[ok]), 1)[0] if ok.sum() >= 3 else np.nan

def hrv_features(rr_all):
    rr_all = np.asarray(rr_all, float)
    keep = (rr_all > 0.25) & (rr_all < 2.5); rr = rr_all[keep]
    f = dict(n_beats=len(rr), rr_reject_frac=1 - keep.mean() if len(rr_all) else np.nan)
    if len(rr) < 10:
        return {**{k: np.nan for k in OUR_FEATS}, **f}
    d = np.diff(rr); sd1 = np.sqrt(0.5) * d.std(); sd2 = np.sqrt(max(2 * rr.std() ** 2 - 0.5 * d.std() ** 2, 0))
    f.update(mean_rr=rr.mean(), mean_hr=60 / rr.mean(), rr_std=rr.std(), rr_cv=rr.std() / rr.mean(),
             rmssd=np.sqrt(np.mean(d ** 2)), pnn50=np.mean(np.abs(d) > 0.05), sd1=sd1, sd2=sd2,
             sd_ratio=sd1 / sd2 if sd2 > 0 else np.nan, dfa_alpha1=dfa_alpha1(rr), hurst_rs=hurst_rs(rr),
             rr_iqr=np.subtract(*np.percentile(rr, [75, 25])), mad_rr=np.median(np.abs(rr - np.median(rr))))
    return f

# ---------- 2. one 91-min block -> 91 segments of features (+ 1-min ECG at 128 Hz for H2) ----------
SOS_CACHE = {}
def bandpass(x, fs):
    if fs not in SOS_CACHE: SOS_CACHE[fs] = butter(4, [1, 30], btype='band', fs=fs, output='sos')
    return sosfilt(SOS_CACHE[fs], x)          # causal: no information from after the reference point

def r_peaks(x, fs, method):
    if method == 'hamilton':
        return np.asarray(nk.ecg_peaks(x, sampling_rate=fs, method='hamilton2002')[1]['ECG_R_Peaks'], int)
    return np.asarray(xqrs_detect(x, fs=fs, verbose=False), int)

def block(path, ref_sample, fs, tag):
    start = ref_sample - N_SEG * SEG_S * fs
    if start < 0: raise ValueError('not enough history')
    pad = int(min(LEAD_IN_S * fs, start))     # sddb/37 has only 91.2 min before VF, so its lead-in is shorter
    sig = wfdb.rdrecord(str(path), channels=[0], sampfrom=int(start - pad), sampto=int(ref_sample)).p_signal[:, 0]
    sig = np.nan_to_num(sig); x = bandpass(sig, fs)
    rows, ecg = [], []
    peaks = {m: r_peaks(x, fs, m) for m in ('hamilton', 'xqrs')}
    for k in range(N_SEG):
        a, b = pad + k * SEG_S * fs, pad + (k + 1) * SEG_S * fs
        row = dict(tag=tag, seg=k, minute_before=N_SEG - k)
        for m, p in peaks.items():
            pk = p[(p >= a) & (p < b)]
            feats = hrv_features(np.diff(pk) / fs)
            row.update({f'{m}__{n}': v for n, v in feats.items()})
        rows.append(row)
        seg = x[a:b]; seg = resample_poly(seg, 64, 125) if fs == 250 else seg
        seg = (seg - np.median(seg)) / (np.percentile(seg, 75) - np.percentile(seg, 25) + 1e-6)
        ecg.append(np.clip(seg, -20, 20).astype(np.float32)[:7680])
    return pd.DataFrame(rows), np.stack(ecg)

cache = OUT / 'segments.parquet'; ecg_cache = OUT / 'ecg_1min_128hz.npy'
if cache.exists() and ecg_cache.exists():
    seg_df = pd.read_parquet(cache); ECG = np.load(ecg_cache); log('loaded cached segments', seg_df.shape)
else:
    man = pd.read_csv(PROJECT / 'metadata' / 'vf_onset_manifest.csv')
    frames, ecgs = [], []
    for _, r in man.iterrows():
        rec = str(int(r['record'])); fs = int(r['fs']); onset = int(r['vf_onset_sample'])
        df, e = block(SDDB / rec, onset, fs, 'real'); df['record'] = f'sddb_{rec}'; df['label'] = 1
        frames.append(df); ecgs.append(e)
        if r['vf_onset_min'] >= PLACEBO_END_MIN + N_SEG:
            df, e = block(SDDB / rec, onset - PLACEBO_END_MIN * 60 * fs, fs, 'placebo'); df['record'] = f'sddb_{rec}'; df['label'] = 1
            frames.append(df); ecgs.append(e)
        log('SDDB', rec, 'done')
    for hea in sorted(NSRDB.glob('*.hea')):
        rec = hea.stem; fs = wfdb.rdheader(str(NSRDB / rec)).fs
        df, e = block(NSRDB / rec, int(2 * 3600 * fs), int(fs), 'real'); df['record'] = f'nsrdb_{rec}'; df['label'] = 0
        frames.append(df); ecgs.append(e); log('NSRDB', rec, 'done')
    seg_df = pd.concat(frames, ignore_index=True); ECG = np.concatenate(ecgs)
    seg_df.to_parquet(cache); np.save(ecg_cache, ECG)
real = seg_df['tag'].eq('real')
log('records:', seg_df.loc[real, 'record'].nunique(), '| real segments:', int(real.sum()),
    '| placebo segments:', int((~real).sum()), '(expected 38 records, 3458 real segments)')
assert seg_df.loc[real, 'record'].nunique() == 38 and int(real.sum()) == 3458

# ---------- 3. leave-one-record-out ----------
records = sorted(seg_df.loc[real, 'record'].unique())
def Xy(df, feats, method):
    cols = [f'{method}__{c}' for c in feats]; return df[cols].to_numpy(float), df['label'].to_numpy(int)

def fit_h0(tr):
    t = tr[tr['minute_before'].eq(4)]; X, y = Xy(t, HENG_FEATS, 'hamilton')
    med = np.nanmedian(X, 0); X = np.where(np.isfinite(X), X, med)
    m = make_pipeline(StandardScaler(), SVC(kernel='rbf', gamma=1 / 1.7 ** 2, probability=True, random_state=SEED)).fit(X, y)
    return lambda d: m.predict_proba(np.where(np.isfinite(Xy(d, HENG_FEATS, 'hamilton')[0]), Xy(d, HENG_FEATS, 'hamilton')[0], med))[:, 1]

def fit_h1(tr):
    X, y = Xy(tr, OUR_FEATS, 'xqrs'); med = np.nanmedian(X, 0); X = np.where(np.isfinite(X), X, med)
    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, class_weight='balanced', n_jobs=-1, random_state=SEED).fit(X, y)
    return lambda d: m.predict_proba(np.where(np.isfinite(Xy(d, OUR_FEATS, 'xqrs')[0]), Xy(d, OUR_FEATS, 'xqrs')[0], med))[:, 1]

def fit_h2(tr):
    import torch, torch.nn as nn
    torch.manual_seed(SEED); np.random.seed(SEED); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    X, y = Xy(tr, OUR_FEATS, 'xqrs'); med = np.nanmedian(X, 0); avail = np.isfinite(X).all(1).astype(np.float32)
    X = np.where(np.isfinite(X), X, med); mu, sd = X.mean(0), X.std(0) + 1e-6; Xn = np.clip((X - mu) / sd, -5, 5)
    E = ECG[tr.index.to_numpy()]
    class Net(nn.Module):
        def __init__(s, nf):
            super().__init__()
            s.ecg = nn.Sequential(nn.Conv1d(1, 32, 15, 4, 7), nn.GroupNorm(4, 32), nn.GELU(), nn.MaxPool1d(2),
                                  nn.Conv1d(32, 64, 9, 2, 4), nn.GroupNorm(8, 64), nn.GELU(), nn.MaxPool1d(2),
                                  nn.Conv1d(64, 128, 7, 2, 3), nn.GroupNorm(8, 128), nn.GELU(),
                                  nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, 128), nn.GELU())
            s.hrv = nn.Sequential(nn.Linear(nf, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25),
                                  nn.Linear(64, 128), nn.LayerNorm(128), nn.GELU())
            s.gate = nn.Sequential(nn.Linear(257, 128), nn.Sigmoid())
            s.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))
        def forward(s, e, h, a):
            ze, zh = s.ecg(e), s.hrv(h); g = s.gate(torch.cat([ze, zh, a], 1)); return s.head(g * ze + (1 - g) * zh).squeeze(1)
    net = Net(Xn.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    pw = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32, device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw); rng = np.random.default_rng(SEED)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    for ep in range(15):
        net.train()
        for b in np.array_split(rng.permutation(len(y)), max(len(y) // 64, 1)):
            opt.zero_grad(); out = net(T(E[b][:, None]), T(Xn[b]), T(avail[b][:, None]))
            lossf(out, T(y[b])).backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
    net.eval()
    def predict(d):
        Xd = Xy(d, OUR_FEATS, 'xqrs')[0]; ad = np.isfinite(Xd).all(1).astype(np.float32)
        Xd = np.clip((np.where(np.isfinite(Xd), Xd, med) - mu) / sd, -5, 5)
        with torch.no_grad():
            return torch.sigmoid(net(T(ECG[d.index.to_numpy()][:, None]), T(Xd), T(ad[:, None]))).cpu().numpy()
    return predict

MODELS = {'H0_Heng_replica': fit_h0, 'H1_our_HRV_RF': fit_h1}
if RUN_HYBRID: MODELS['H2_hybrid_ECG_HRV'] = fit_h2

pred_file = OUT / 'segment_predictions.csv'
done = pd.read_csv(pred_file) if pred_file.exists() else pd.DataFrame()
for name, fit in MODELS.items():
    for i, rec in enumerate(records):
        if len(done) and ((done['model'] == name) & (done['record'] == rec)).any(): continue
        tr = seg_df[real & seg_df['record'].ne(rec)]; te = seg_df[seg_df['record'].eq(rec)]   # test = real (+ placebo) blocks
        p = fit(tr)(te)
        out = te[['record', 'tag', 'seg', 'minute_before', 'label']].assign(model=name, prob=p)
        done = pd.concat([done, out], ignore_index=True); done.to_csv(pred_file, index=False)
        if (i + 1) % 10 == 0: log(name, f'{i + 1}/38 folds')
    log(name, 'finished')

# ---------- 4. record-level evaluation, exactly as Heng scored it ----------
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * (c - h), 1), round(100 * (c + h), 1)

def record_alarm(g, w):
    p = g.sort_values('seg')['prob'].to_numpy(); s = pd.Series(p).rolling(w).mean().to_numpy()   # trailing, first value at seg w-1
    hit = np.where(s >= THR)[0]
    return (len(hit) > 0), (N_SEG - hit[0] if len(hit) else np.nan), (N_SEG - (w - 1))

rows, per_rec = [], []
for name in MODELS:
    d = done[done['model'] == name]
    for w in SMOOTH:
        recs = []
        for rec, g in d[d['tag'] == 'real'].groupby('record'):
            alarm, earliest, first_possible = record_alarm(g, w)
            recs.append(dict(model=name, w=w, record=rec, label=int(g['label'].iloc[0]), alarm=alarm, earliest_min=earliest,
                             at_first_possible=(earliest == first_possible) if alarm else np.nan))
        r = pd.DataFrame(recs); per_rec.append(r)
        pos, neg = r[r.label == 1], r[r.label == 0]; tp, tn = int(pos.alarm.sum()), int((~neg.alarm.astype(bool)).sum())
        rows.append(dict(model=name, smoothing_min=w, sensitivity=f'{tp}/{len(pos)} = {100 * tp / len(pos):.1f}% {wilson(tp, len(pos))}',
                         specificity=f'{tn}/{len(neg)} = {100 * tn / len(neg):.1f}% {wilson(tn, len(neg))}',
                         accuracy=f'{tp + tn}/38 = {100 * (tp + tn) / 38:.2f}% {wilson(tp + tn, 38)}',
                         acc_value=round(100 * (tp + tn) / 38, 2),
                         earliest_mean_sd=f"{pos.loc[pos.alarm, 'earliest_min'].mean():.1f} ({pos.loc[pos.alarm, 'earliest_min'].std():.1f})",
                         share_alarm_at_first_possible_minute=f"{int(pos.loc[pos.alarm, 'at_first_possible'].sum())}/{int(pos.alarm.sum())}",
                         segment_AUROC=round(roc_auc_score(d.loc[d.tag == 'real', 'label'], d.loc[d.tag == 'real', 'prob']), 3)))
res = pd.DataFrame(rows); per_rec = pd.concat(per_rec)
res.to_csv(OUT / 'E6_record_level_results.csv', index=False); per_rec.to_csv(OUT / 'E6_per_record.csv', index=False)
print('\n=== E6: Heng protocol, record level (Heng reported 10-min: sens 100%, spec 77.78%, acc 89.47%, earliest 77.0 min) ===')
print(res.drop(columns='acc_value').to_string(index=False))

print('\n=== Paired exact McNemar vs H0 (10-min smoothing, per-record correctness) ===')
base = per_rec[(per_rec.model == 'H0_Heng_replica') & (per_rec.w == PRIMARY_W)].set_index('record')
base_ok = base['alarm'].astype(bool) == base['label'].astype(bool)
mc = []
for name in MODELS:
    if name == 'H0_Heng_replica': continue
    o = per_rec[(per_rec.model == name) & (per_rec.w == PRIMARY_W)].set_index('record').loc[base.index]
    ok = o['alarm'].astype(bool) == o['label'].astype(bool); b, c = int((ok & ~base_ok).sum()), int((~ok & base_ok).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    mc.append(dict(model=name, correct=int(ok.sum()), H0_correct=int(base_ok.sum()), only_model_right=b, only_H0_right=c, exact_p=round(p, 3)))
mc = pd.DataFrame(mc); mc.to_csv(OUT / 'E6_mcnemar.csv', index=False); print(mc.to_string(index=False))

# ---------- 5. E7: placebo blocks 180 min earlier, same models, same rule ----------
print(f'\n=== E7 placebo: SDDB blocks ending {PLACEBO_END_MIN} min before VF (records held out of their own model) ===')
pl = []
for name in MODELS:
    d = done[done['model'] == name]
    for w in [PRIMARY_W]:
        prec = sorted(d.loc[d.tag == 'placebo', 'record'].unique())
        real_alarm = [record_alarm(d[(d.record == r) & (d.tag == 'real')], w)[0] for r in prec]
        plac_alarm = [record_alarm(d[(d.record == r) & (d.tag == 'placebo')], w)[0] for r in prec]
        ra, pa = np.mean(real_alarm), np.mean(plac_alarm)
        pl.append(dict(model=name, smoothing_min=w, records=len(prec), alarm_rate_real=f'{sum(real_alarm)}/{len(prec)}',
                       alarm_rate_placebo=f'{sum(plac_alarm)}/{len(prec)}',
                       verdict='detects disease state (pre-registered rule)' if ra > 0 and pa >= 0.8 * ra else 'placebo lower than real'))
pl = pd.DataFrame(pl); pl.to_csv(OUT / 'E7_placebo.csv', index=False); print(pl.to_string(index=False))
print('\nSaved to', OUT)
