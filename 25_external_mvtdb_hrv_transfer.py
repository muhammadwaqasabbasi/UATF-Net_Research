# =====================================================================
# STUDY 1 - External transfer test of the HRV component on mvtdb
# (Spontaneous Ventricular Tachyarrhythmia Database, PhysioNet)
#
# Run in Google Colab with Drive mounted (same project folder as Step 3C).
# Trains nothing. Uses the FROZEN Step 3C fold models and their saved
# train-only HRV normalisation. The analysis plan is fixed below and is
# saved to disk before any prediction is made.
# =====================================================================

import os
import re
import json
import glob
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon

# ---------------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------------

ROOT = Path(os.environ.get(
    "UATF_ROOT",
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
))
STEP3C_DIR = ROOT / "experiments" / "step3C_model_development_v3"
OUT_DIR = ROOT / "experiments" / "external_mvtdb_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path(os.environ.get("MVTDB_DIR", "/content/mvtdb"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]
FEATURES = ["mean_rr_ms", "sdnn_ms", "rmssd_ms", "mean_hr_bpm", "sd1_ms", "sd2_ms"]
LOG_FEATURES = ["sdnn_ms", "rmssd_ms", "sd1_ms", "sd2_ms"]
HRV_CLIP = 5.0
MIN_RR = 30
WINDOW_S = 300.0
EXCLUDE_BEFORE_DETECTION_S = 60.0
N_BOOT = 2000
SEED = 2026

# ---------------------------------------------------------------------
# 2. Analysis plan (fixed before any prediction; saved first)
# ---------------------------------------------------------------------

PLAN = {
    "purpose": "External transfer test of the HRV component of Study 1 on an independent database (mvtdb). "
               "UATF-Net itself cannot be tested because mvtdb has RR intervals only (no ECG).",
    "data": "mvtdb v1.0: pairs of ICD RR-interval series; event series end at ICD detection of VT/VF; "
            "baseline (mr) series from the same patient at device interrogation.",
    "models": "Frozen Step 3C fold models, no retraining: B4_HRV_MLP (primary), B1_HRV_RBF_SVM, "
              "B2_HRV_RandomForest. Prediction = mean probability over the 5 fold models, each with its "
              "own saved train-only HRV normalisation.",
    "features": "Same six HRV features and formulas as Step 2F (mean RR, SDNN, RMSSD, mean HR, SD1, SD2), "
                "no RR deletion; window kept only if >= 30 RR intervals.",
    "channels": "Primary: the single RR series is used for both channels (RR does not depend on the ECG lead). "
                "Sensitivity: channel 1 marked unavailable.",
    "windows": "Primary: the earliest 300 s of each event series (longest available time before detection) "
               "against the earliest 300 s of its baseline series. Secondary: 300 s ending 60 s before "
               "detection (the last 60 s are excluded so that no tachyarrhythmia beat is used).",
    "primary_set": "All VF pairs, averaged within patient first.",
    "secondary_sets": "VT pairs; VF and VT pairs together.",
    "primary_metric": "Within-patient concordance: share of pairs in which the event window scores higher "
                      "than the same patient's baseline window (ties 0.5), averaged per patient, then over "
                      "patients; 95% CI from a patient-level bootstrap (2000 resamples); Wilcoxon signed-rank "
                      "test on patient-averaged score differences.",
    "secondary_metric": "Pooled AUROC over all windows of the set (between- and within-patient), patient bootstrap CI.",
    "reporting": "All results are reported as they come out, whatever their direction.",
}
(OUT_DIR / "analysis_plan.json").write_text(json.dumps(PLAN, indent=2))
print("Analysis plan saved:", OUT_DIR / "analysis_plan.json")

# ---------------------------------------------------------------------
# 3. Download mvtdb (2.6 MB)
# ---------------------------------------------------------------------

subprocess.run(
    ["wget", "-q", "-r", "-N", "-c", "-np", "-nH", "--cut-dirs=3",
     "-P", str(DATA_DIR), "https://physionet.org/files/mvtdb/1.0/"],
    check=False,
)

pattern = re.compile(r"^(\d{4})\.(vf|vt|mr)(\w)$")
series = {}
for path in glob.glob(str(DATA_DIR / "**" / "*"), recursive=True):
    name = os.path.basename(path)
    match = pattern.match(name)
    if not match or not os.path.isfile(path):
        continue
    values = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            tokens = line.split()
            if not tokens:
                continue
            try:
                values.append(float(tokens[0]))   # one RR interval (ms) per line
            except ValueError:
                pass                              # skip any text line
    if values:
        series[name] = np.array(values, dtype=np.float64)

print("RR series read:", len(series))

# ---------------------------------------------------------------------
# 4. Pair each event series with its baseline (rules from the mvtdb page)
#    vtN <-> mrN ; vfN <-> mrN, except that the first VF of a patient who
#    also has VT uses the baseline 'mra' when that file exists.
# ---------------------------------------------------------------------

pairs = []
for name in sorted(series):
    patient, kind, number = pattern.match(name).groups()
    if kind == "mr":
        continue
    baseline = f"{patient}.mr{number}"
    has_vt = any(n.startswith(f"{patient}.vt") for n in series)
    if kind == "vf" and number == "1" and has_vt and f"{patient}.mra" in series:
        baseline = f"{patient}.mra"
    if baseline not in series:
        print("No baseline found for", name, "- pair skipped")
        continue
    pairs.append({"patient": patient, "event_type": kind.upper(),
                  "event_file": name, "baseline_file": baseline})

pairs = pd.DataFrame(pairs)
print("Pairs:", len(pairs), "| VF:", (pairs.event_type == "VF").sum(),
      "| VT:", (pairs.event_type == "VT").sum(),
      "| patients:", pairs.patient.nunique())

# ---------------------------------------------------------------------
# 5. HRV features (same formulas as Step 2F)
# ---------------------------------------------------------------------

def calculate_hrv(rr):
    rr = rr[np.isfinite(rr)]
    out = {f: np.nan for f in FEATURES}
    out["n_rr"] = len(rr)
    if len(rr) < 3:
        return out
    diff = np.diff(rr)
    out["mean_rr_ms"] = float(np.mean(rr))
    out["mean_hr_bpm"] = float(60000.0 / np.mean(rr))
    out["sdnn_ms"] = float(np.std(rr, ddof=1))
    out["rmssd_ms"] = float(np.sqrt(np.mean(diff ** 2)))
    var_diff = np.var(diff, ddof=1)
    var_rr = np.var(rr, ddof=1)
    out["sd1_ms"] = float(np.sqrt(0.5 * var_diff))
    out["sd2_ms"] = float(np.sqrt(max(2.0 * var_rr - 0.5 * var_diff, 0.0)))
    return out


def earliest_window(rr):
    end_times = np.cumsum(rr) / 1000.0
    keep = end_times <= WINDOW_S
    total = end_times[-1]
    return rr[keep], total - WINDOW_S


def late_window(rr):
    end_times = np.cumsum(rr) / 1000.0
    total = end_times[-1]
    stop = total - EXCLUDE_BEFORE_DETECTION_S
    keep = (end_times > stop - WINDOW_S) & (end_times <= stop)
    return rr[keep], EXCLUDE_BEFORE_DETECTION_S


rows = []
for p in pairs.itertuples(index=False):
    for window_name in ["primary_earliest", "secondary_late"]:
        for role, file_name in [("event", p.event_file), ("baseline", p.baseline_file)]:
            rr = series[file_name]
            if role == "event" and window_name == "secondary_late":
                rr_w, seconds_before = late_window(rr)
            else:
                rr_w, seconds_before = earliest_window(rr)
            features = calculate_hrv(rr_w)
            rows.append({
                "patient": p.patient, "event_type": p.event_type,
                "pair": p.event_file, "window": window_name, "role": role,
                "label": 1 if role == "event" else 0,
                "seconds_before_detection": seconds_before if role == "event" else np.nan,
                **features,
            })

windows = pd.DataFrame(rows)
valid = (windows["n_rr"] >= MIN_RR) & windows[FEATURES].notna().all(axis=1)
print("Windows:", len(windows), "| valid (>= 30 RR, finite features):", int(valid.sum()))
windows = windows[valid].reset_index(drop=True)

# keep only pairs where both windows are valid
complete = windows.groupby(["pair", "window"])["role"].nunique().reset_index()
complete = complete[complete["role"] == 2][["pair", "window"]]
windows = windows.merge(complete, on=["pair", "window"]).reset_index(drop=True)

# ---------------------------------------------------------------------
# 6. Frozen fold models
# ---------------------------------------------------------------------

class HRVOnlyModel(nn.Module):
    """Same layers and parameter names as ForecastModel('hrv') in Step 3C."""

    def __init__(self):
        super().__init__()
        self.hrv_encoder = nn.Module()
        self.hrv_encoder.net = nn.Sequential(
            nn.Linear(2 * len(FEATURES) + 2, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, hrv, available):
        z = torch.cat([hrv.flatten(1), available.float()], dim=1)
        return self.head(self.hrv_encoder.net(z)).squeeze(1)


LOG_IDX = [FEATURES.index(f) for f in LOG_FEATURES]


def model_input(df, stats, second_channel_available):
    raw = df[FEATURES].to_numpy(np.float64)
    raw = np.stack([raw, raw], axis=1)                       # same RR series for both channels
    available = np.ones((len(df), 2), bool)
    if not second_channel_available:
        available[:, 1] = False
    x = raw.copy()
    x[..., LOG_IDX] = np.log(np.clip(x[..., LOG_IDX], 1e-3, None))
    z = np.zeros_like(x, dtype=np.float32)
    for ch in (0, 1):
        for j, feature in enumerate(FEATURES):
            s = stats[str(ch)][feature]
            z[:, ch, j] = np.clip(np.nan_to_num((x[:, ch, j] - s["mean"]) / s["std"]), -HRV_CLIP, HRV_CLIP)
    z[~available] = 0.0
    return z, available


def predict_all_folds(df, second_channel_available=True):
    out = {"B4_HRV_MLP": [], "B1_HRV_RBF_SVM": [], "B2_HRV_RandomForest": []}
    for fold in FOLDS:
        fold_dir = STEP3C_DIR / f"F{fold}"
        stats = json.loads((fold_dir / "train_only_normalisation.json").read_text())["hrv"]
        z, available = model_input(df, stats, second_channel_available)
        flat = np.concatenate([z.reshape(len(z), -1), available.astype(np.float32)], axis=1)

        for name in ["B1_HRV_RBF_SVM", "B2_HRV_RandomForest"]:
            clf = joblib.load(fold_dir / "checkpoints" / f"{name}.joblib")
            out[name].append(clf.predict_proba(flat)[:, 1])

        mlp = HRVOnlyModel()
        saved = torch.load(fold_dir / "checkpoints" / "B4_HRV_MLP.pt", map_location="cpu", weights_only=False)
        mlp.load_state_dict(saved["model"], strict=True)
        mlp.eval()
        with torch.no_grad():
            logits = mlp(torch.from_numpy(z), torch.from_numpy(available))
        out["B4_HRV_MLP"].append(torch.sigmoid(logits).numpy())
    return {name: np.mean(np.stack(v), axis=0) for name, v in out.items()}


# ---------------------------------------------------------------------
# 7. Metrics
# ---------------------------------------------------------------------

rng = np.random.default_rng(SEED)


def patient_concordance(df, score_col):
    wide = df.pivot_table(index=["patient", "pair"], columns="role", values=score_col).dropna()
    wide["conc"] = np.where(wide["event"] > wide["baseline"], 1.0,
                            np.where(wide["event"] == wide["baseline"], 0.5, 0.0))
    wide["diff"] = wide["event"] - wide["baseline"]
    per_patient = wide.groupby(level="patient")[["conc", "diff"]].mean()
    return per_patient


def summarise(df, score_col):
    per_patient = patient_concordance(df, score_col)
    patients = per_patient.index.to_numpy()
    estimate = per_patient["conc"].mean()
    boot = [per_patient.loc[rng.choice(patients, len(patients), replace=True), "conc"].mean()
            for _ in range(N_BOOT)]
    try:
        p_value = wilcoxon(per_patient["diff"]).pvalue
    except ValueError:
        p_value = np.nan

    pooled = roc_auc_score(df["label"], df[score_col])
    boot_auc = []
    by_patient = {p: (g["label"].to_numpy(), g[score_col].to_numpy()) for p, g in df.groupby("patient")}
    for _ in range(N_BOOT):
        chosen = rng.choice(patients, len(patients), replace=True)
        labels = np.concatenate([by_patient[p][0] for p in chosen])
        scores = np.concatenate([by_patient[p][1] for p in chosen])
        if len(np.unique(labels)) == 2:
            boot_auc.append(roc_auc_score(labels, scores))
    return {
        "patients": int(len(patients)),
        "pairs": int(df["pair"].nunique()),
        "within_patient_concordance": round(float(estimate), 3),
        "concordance_ci": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
        "wilcoxon_p": None if np.isnan(p_value) else round(float(p_value), 4),
        "pooled_auroc": round(float(pooled), 3),
        "pooled_auroc_ci": [round(float(np.percentile(boot_auc, 2.5)), 3), round(float(np.percentile(boot_auc, 97.5)), 3)],
    }


# ---------------------------------------------------------------------
# 8. Run
# ---------------------------------------------------------------------

results = []
prediction_tables = []
for setting, second_ch in [("both_channels", True), ("channel1_unavailable", False)]:
    for window_name in ["primary_earliest", "secondary_late"]:
        df = windows[windows["window"] == window_name].reset_index(drop=True).copy()
        scores = predict_all_folds(df, second_channel_available=second_ch)
        for name, p in scores.items():
            df[name] = p
        df["setting"] = setting
        prediction_tables.append(df)
        for event_set, mask in [("VF", df["event_type"] == "VF"),
                                ("VT", df["event_type"] == "VT"),
                                ("VF+VT", df["event_type"].isin(["VF", "VT"]))]:
            sub = df[mask]
            if sub.empty:
                continue
            for name in scores:
                results.append({"setting": setting, "window": window_name, "event_set": event_set,
                                "model": name, **summarise(sub, name)})

pd.concat(prediction_tables).to_csv(OUT_DIR / "mvtdb_window_predictions.csv", index=False)
results = pd.DataFrame(results)
results.to_csv(OUT_DIR / "mvtdb_results.csv", index=False)

# simple descriptive check: how often each feature is higher before the event (primary window)
prim = windows[windows["window"] == "primary_earliest"]
direction = []
for event_set in ["VF", "VT"]:
    sub = prim[prim["event_type"] == event_set]
    wide = sub.pivot_table(index="pair", columns="role", values=FEATURES)
    for feature in FEATURES:
        higher = (wide[(feature, "event")] > wide[(feature, "baseline")]).mean()
        direction.append({"event_set": event_set, "feature": feature,
                          "share_pairs_higher_before_event": round(float(higher), 3)})
pd.DataFrame(direction).to_csv(OUT_DIR / "mvtdb_feature_direction.csv", index=False)

print("\nSeconds from the end of the primary event window to detection (median, IQR):",
      prim.loc[prim.role == "event", "seconds_before_detection"].describe()[["50%", "25%", "75%"]].round(0).to_dict())

pd.set_option("display.width", 220)
print("\nPRIMARY RESULT (VF pairs, earliest window, both channels):")
print(results[(results.setting == "both_channels") & (results.window == "primary_earliest")
              & (results.event_set == "VF")].to_string(index=False))
print("\nALL RESULTS:")
print(results.to_string(index=False))
print("\nFeature direction (primary window):")
print(pd.DataFrame(direction).to_string(index=False))
print("\nSaved to:", OUT_DIR)
