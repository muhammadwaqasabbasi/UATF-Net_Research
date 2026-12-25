"""
Step 3C: B1-B6 baselines and UATF-Net (B6), 5 outer folds, ensembles, MC dropout.

Extracted verbatim from the project Colab notebook (cells 85).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 85 =====================

# =====================================================================
# STEP 3C — CONSOLIDATED MODEL DEVELOPMENT PIPELINE (v3)
# UATF-VF | Frozen V3 | Five patient-wise outer folds
#
# Models:
# B1 HRV + RBF SVM
# B2 HRV + Random Forest
# B3 ECG-only 1D CNN
# B4 HRV-only MLP (window-level features)
# B5 ECG-HRV concatenation: single + 5-member ensemble
# B6 Quality-aware gated fusion: single + 5-member ensemble
# MC Dropout on B6 member 1
#
# Important:
# - Nested NPY cache paths are preserved when copying to local disk.
# - Patient/class-balanced sampling is applied to neural models.
# - Patient/class-balanced sample weights are applied to classical models.
# - Validation and test predictions are saved.
# - Raw ensemble-member and MC Dropout outputs are saved.
# - Checkpoints are skipped only when a matching completion marker exists.
# - Fold completion markers are configuration-specific.
# - Test data are not used for training, tuning, threshold selection,
#   calibration, or alarm-rule selection.
#
# Scope: window-level model development only.
# Event-level evaluation and clinical alarm logic are a later stage.
# =====================================================================

import os, json, time, math, random, shutil, warnings, hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    brier_score_loss
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =====================================================================
# 1. CONFIGURATION
# =====================================================================


ROOT = Path( "/content/drive/MyDrive/""UATF_VF_Prediction_Thesis_Part_II"
)

MANIFEST_DIR = ROOT / "experiments/step3A_model_manifests_v3"
CACHE_DIR = ROOT / "experiments/step3B_npy_cache_v1"
CACHE_MANIFEST = CACHE_DIR / "step3B_npy_cache_manifest.csv"
HRV_FILE = ROOT / "experiments/hrv_features_v1/hrv_features_all_windows.csv"

LOCAL_CACHE = Path("/content/step3B_npy_cache_local_v3")
OUT_DIR = ROOT / "experiments/step3C_model_development_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]
SPLITS = ["train", "validation", "test"]

FEATURES = [
    "mean_rr_ms", "sdnn_ms", "rmssd_ms",
    "mean_hr_bpm", "sd1_ms", "sd2_ms"
]
LOG_FEATURES = ["sdnn_ms", "rmssd_ms", "sd1_ms", "sd2_ms"]
HRV_CLIP = 5.0

FS = 128
WINDOW_SAMPLES = 38400
MIN_RR = 30
MAX_INVALID_FRACTION = 0.01

BATCH_SIZE = 32
EPOCHS = 20
PATIENCE = 5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.25

ENSEMBLE_SIZE = 5
MC_DROPOUT_PASSES = 20

NUM_WORKERS = 0
ECG_STATS_MAX_WINDOWS = 3000

USE_BALANCED_SAMPLER = True
USE_SQI_IN_GATE = True

SVM_C_GRID = [0.1, 1.0, 10.0]
RF_LEAF_GRID = [1, 5, 20]

SEED = 2026
RESUME = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Configuration signature prevents reuse of incompatible checkpoints.
CONFIG = {
    "version": "v3",
    "folds": FOLDS,
    "features": FEATURES,
    "log_features": LOG_FEATURES,
    "hrv_clip": HRV_CLIP,
    "window_samples": WINDOW_SAMPLES,
    "min_rr": MIN_RR,
    "max_invalid_fraction": MAX_INVALID_FRACTION,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "patience": PATIENCE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "dropout": DROPOUT,
    "ensemble_size": ENSEMBLE_SIZE,
    "mc_dropout_passes": MC_DROPOUT_PASSES,
    "balanced_sampler": USE_BALANCED_SAMPLER,
    "sqi_in_gate": USE_SQI_IN_GATE,
    "svm_c_grid": SVM_C_GRID,
    "rf_leaf_grid": RF_LEAF_GRID,
    "seed": SEED
}

CONFIG_JSON = json.dumps(CONFIG, sort_keys=True)
CONFIG_HASH = hashlib.sha256(CONFIG_JSON.encode()).hexdigest()[:16]

print("=" * 78)
print("STEP 3C v3 — CONSOLIDATED MODEL DEVELOPMENT")
print("=" * 78)
print("Device:", DEVICE)
print("Configuration:", CONFIG_HASH)
print("Output:", OUT_DIR)

for p in [ROOT, MANIFEST_DIR, CACHE_MANIFEST, HRV_FILE]:
    assert p.exists(), f"Missing required path: {p}"

# =====================================================================
# 2. REPRODUCIBILITY
# =====================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

# =====================================================================
# 3. NPY CACHE — PRESERVE NESTED DATASET FOLDERS
# =====================================================================

cache_df = pd.read_csv(CACHE_MANIFEST)

for c in ["source_npz_path", "signal_npy_path", "invalid_mask_npy_path"]:
    assert c in cache_df.columns, f"Cache manifest missing column: {c}"


def cache_relative_path(raw_path):
    """
    Recover the path relative to CACHE_DIR while preserving nested
    SDDB_128Hz / NSRDB_128Hz directories.
    """
    p = Path(str(raw_path))

    parts = list(p.parts)
    for dataset_folder in ("SDDB_128Hz", "NSRDB_128Hz"):
        if dataset_folder in parts:
            i = parts.index(dataset_folder)
            return Path(*parts[i:])

    if not p.is_absolute():
        if p.parts and p.parts[0] in ("SDDB_128Hz", "NSRDB_128Hz"):
            return p

    try:
        return p.relative_to(CACHE_DIR)
    except ValueError:
        raise ValueError(
            f"Cannot resolve cache-relative path: {raw_path}. "
            "Expected a path containing SDDB_128Hz or NSRDB_128Hz."
        )


# Resolve every source file and its paired NPY arrays.
CACHE_BY_SOURCE_NAME = {}
REQUIRED_NPY = set()

for _, r in cache_df.iterrows():
    source_name = Path(str(r["source_npz_path"])).name

    assert source_name not in CACHE_BY_SOURCE_NAME, (
        f"Duplicate source NPZ basename: {source_name}"
    )

    signal_rel = cache_relative_path(r["signal_npy_path"])
    mask_rel = cache_relative_path(r["invalid_mask_npy_path"])

    signal_src = CACHE_DIR / signal_rel
    mask_src = CACHE_DIR / mask_rel

    assert signal_src.exists(), f"Missing signal NPY: {signal_src}"
    assert mask_src.exists(), f"Missing mask NPY: {mask_src}"

    CACHE_BY_SOURCE_NAME[source_name] = (signal_rel, mask_rel)
    REQUIRED_NPY.add(signal_rel)
    REQUIRED_NPY.add(mask_rel)


# Copy only manifest-referenced NPY files, preserving their directory tree.
LOCAL_CACHE.mkdir(parents=True, exist_ok=True)

total_bytes = 0
for rel in sorted(REQUIRED_NPY):
    src = CACHE_DIR / rel
    dst = LOCAL_CACHE / rel
    dst.parent.mkdir(parents=True, exist_ok=True)

    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dst)

    assert dst.exists() and dst.stat().st_size == src.stat().st_size, (
        f"Local cache copy failed: {rel}"
    )
    total_bytes += dst.stat().st_size

print(
    f"Local cache verified: {len(REQUIRED_NPY)} NPY files, "
    f"{total_bytes / 1e9:.3f} GB"
)


def cache_paths(source_npz):
    name = Path(str(source_npz)).name
    if name not in CACHE_BY_SOURCE_NAME:
        raise KeyError(f"Source NPZ not in cache manifest: {source_npz}")

    signal_rel, mask_rel = CACHE_BY_SOURCE_NAME[name]
    return str(LOCAL_CACHE / signal_rel), str(LOCAL_CACHE / mask_rel)


_MEMMAPS = {}


def memmap(path):
    if path not in _MEMMAPS:
        _MEMMAPS[path] = np.load(path, mmap_mode="r", allow_pickle=False)
    return _MEMMAPS[path]


def read_window(source_npz, start, end):
    signal_path, mask_path = cache_paths(source_npz)
    sig = memmap(signal_path)
    mask = memmap(mask_path)

    if len(sig) != len(mask):
        raise ValueError(f"Signal/mask length mismatch: {signal_path}")

    if start < 0 or end > len(sig) or end <= start:
        raise IndexError(f"Invalid window bounds {start}:{end} for {signal_path}")

    # Slice before conversion; flatten in case arrays have singleton dimensions.
    x = np.asarray(sig[start:end]).reshape(-1).astype(np.float32)
    m = np.asarray(mask[start:end]).reshape(-1).astype(bool)

    if len(x) != end - start or len(m) != end - start:
        raise ValueError(f"Unexpected window shape in {signal_path}")

    return x, m


# =====================================================================
# 4. HRV TABLE
# =====================================================================

def normalise_keys(df):
    df = df.copy()
    df["dataset"] = df["dataset"].astype(str).str.strip().str.upper()
    df["record_id"] = (
        df["record_id"].astype(str).str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    df["start_idx"] = pd.to_numeric(df["start_idx"]).astype(np.int64)
    df["end_idx"] = pd.to_numeric(df["end_idx"]).astype(np.int64)
    return df


hrv_df = normalise_keys(pd.read_csv(HRV_FILE, low_memory=False))

HRV_KEYS = ["dataset", "record_id", "channel", "start_idx", "end_idx"]
missing = [
    c for c in HRV_KEYS + ["n_rr"] + FEATURES
    if c not in hrv_df.columns
]
assert not missing, f"Missing HRV columns: {missing}"

hrv_df["channel"] = pd.to_numeric(hrv_df["channel"]).astype(int)
hrv_df["n_rr"] = pd.to_numeric(hrv_df["n_rr"], errors="coerce")

for c in FEATURES:
    hrv_df[c] = pd.to_numeric(hrv_df[c], errors="coerce")

hrv_df["available"] = (
    (hrv_df["n_rr"] >= MIN_RR)
    & np.isfinite(hrv_df[FEATURES].to_numpy(float)).all(axis=1)
)

assert not hrv_df.duplicated(HRV_KEYS).any(), "Duplicate HRV keys."

HRV_LOOKUP = {}
for r in hrv_df[HRV_KEYS + ["available"] + FEATURES].itertuples(index=False):
    key = (
        r.dataset, r.record_id, int(r.channel),
        int(r.start_idx), int(r.end_idx)
    )
    HRV_LOOKUP[key] = (
        np.asarray([getattr(r, f) for f in FEATURES], np.float32)
        if r.available else None
    )

print(
    f"HRV rows: {len(hrv_df):,} | "
    f"available rows: {int(hrv_df['available'].sum()):,}"
)


# =====================================================================
# 5. FOLD MANIFESTS
# =====================================================================

def to_bool(series):
    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )


def load_fold_manifest(fold):
    path = MANIFEST_DIR / f"F{fold}_paired_manifest.csv"
    assert path.exists(), f"Missing manifest: {path}"

    df = normalise_keys(pd.read_csv(path, low_memory=False))

    use_col = (
        "paired_use_for_model"
        if "paired_use_for_model" in df.columns
        else "use_for_model"
    )

    required = [
        "patient_id", "label", "split", use_col,
        "ch0_ecg_npz_path", "ch1_ecg_npz_path"
    ]
    missing = [c for c in required if c not in df.columns]
    assert not missing, f"F{fold} manifest missing: {missing}"

    df = df[to_bool(df[use_col])].copy()

    df["split"] = (
        df["split"].astype(str).str.strip().str.lower()
        .replace({"val": "validation", "valid": "validation",
                  "eval": "test", "evaluation": "test"})
    )
    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)

    assert set(df["split"]).issubset(SPLITS)
    assert set(df["label"]).issubset({0, 1})

    return df.reset_index(drop=True)


def attach_raw_hrv(df):
    n = len(df)
    raw = np.full((n, 2, len(FEATURES)), np.nan, np.float32)
    available = np.zeros((n, 2), bool)
    unmatched = 0

    for i, r in enumerate(
        df[["dataset", "record_id", "start_idx", "end_idx"]]
        .itertuples(index=False)
    ):
        for ch in (0, 1):
            key = (
                r.dataset, r.record_id, ch,
                int(r.start_idx), int(r.end_idx)
            )
            if key not in HRV_LOOKUP:
                unmatched += 1
                continue

            value = HRV_LOOKUP[key]
            if value is not None:
                raw[i, ch] = value
                available[i, ch] = True

    assert unmatched == 0, (
        f"{unmatched} channel-windows have no matching HRV row."
    )
    return raw, available


# =====================================================================
# 6. TRAIN-ONLY NORMALISATION
# =====================================================================

LOG_IDX = [FEATURES.index(f) for f in LOG_FEATURES]


def hrv_pre(raw):
    x = raw.astype(np.float64).copy()
    x[..., LOG_IDX] = np.log(
        np.clip(x[..., LOG_IDX], 1e-3, None)
    )
    return x


def fit_hrv_stats(raw, available):
    x = hrv_pre(raw)
    stats = {}

    for ch in (0, 1):
        stats[ch] = {}
        for j, feature in enumerate(FEATURES):
            values = x[available[:, ch], ch, j]
            values = values[np.isfinite(values)]

            assert len(values) > 0, (
                f"No training HRV values for channel {ch}, {feature}"
            )

            sd = float(np.std(values))
            stats[ch][feature] = {
                "mean": float(np.mean(values)),
                "std": sd if sd > 1e-8 else 1.0,
                "n": int(len(values))
            }

    return stats


def hrv_transform(raw, available, stats):
    x = hrv_pre(raw)
    out = np.zeros_like(x, dtype=np.float32)

    for ch in (0, 1):
        for j, feature in enumerate(FEATURES):
            s = stats[ch][feature]
            z = (x[:, ch, j] - s["mean"]) / s["std"]
            out[:, ch, j] = np.clip(
                np.nan_to_num(z, nan=0.0), -HRV_CLIP, HRV_CLIP
            )

    # Explicit missingness is preserved by the availability mask.
    out[~available] = 0.0
    return out


def fit_ecg_stats(df, seed):
    """
    Train-only ECG statistics.
    Sample windows approximately equally across training patients,
    rather than allowing patients with many windows to dominate.
    """
    rng = np.random.default_rng(seed)

    patient_groups = [
        g.index.to_numpy()
        for _, g in df.groupby("patient_id", sort=True)
    ]

    n_patients = len(patient_groups)
    quota = max(1, ECG_STATS_MAX_WINDOWS // max(n_patients, 1))

    selected = []
    for indices in patient_groups:
        take = min(len(indices), quota)
        selected.extend(
            rng.choice(indices, size=take, replace=False).tolist()
        )

    if len(selected) < min(ECG_STATS_MAX_WINDOWS, len(df)):
        remaining = np.setdiff1d(df.index.to_numpy(), np.asarray(selected))
        extra = min(
            ECG_STATS_MAX_WINDOWS - len(selected),
            len(remaining)
        )
        if extra > 0:
            selected.extend(
                rng.choice(remaining, size=extra, replace=False).tolist()
            )

    sums = np.zeros(2, np.float64)
    squares = np.zeros(2, np.float64)
    counts = np.zeros(2, np.int64)

    for i in selected:
        r = df.loc[i]

        for ch in (0, 1):
            x, m = read_window(
                r[f"ch{ch}_ecg_npz_path"],
                int(r["start_idx"]),
                int(r["end_idx"])
            )

            valid = x[~m].astype(np.float64)
            sums[ch] += valid.sum()
            squares[ch] += np.square(valid).sum()
            counts[ch] += len(valid)

    stats = {}
    for ch in (0, 1):
        assert counts[ch] > 0
        mean = sums[ch] / counts[ch]
        variance = max(squares[ch] / counts[ch] - mean ** 2, 1e-12)

        stats[ch] = {
            "mean": float(mean),
            "std": float(max(math.sqrt(variance), 1e-6)),
            "valid_samples": int(counts[ch]),
            "windows_used": int(len(selected))
        }

    return stats


# =====================================================================
# 7. DATASET AND PATIENT-CLASS BALANCING
# =====================================================================

class ECGHRVDataset(Dataset):
    def __init__(self, df, hrv_z, hrv_available, ecg_stats, load_ecg=True):
        self.df = df.reset_index(drop=True)
        self.start = self.df["start_idx"].to_numpy(np.int64)
        self.end = self.df["end_idx"].to_numpy(np.int64)

        assert np.all(self.end - self.start == WINDOW_SAMPLES)

        self.src = [
            self.df[f"ch{ch}_ecg_npz_path"].to_numpy()
            for ch in (0, 1)
        ]

        self.label = self.df["label"].to_numpy(np.float32)
        self.hrv = hrv_z.astype(np.float32)
        self.hrv_available = hrv_available.astype(bool)
        self.ecg_stats = ecg_stats
        self.load_ecg = load_ecg

    def __len__(self):
        return len(self.label)

    def __getitem__(self, i):
        if self.load_ecg:
            x = np.empty((2, WINDOW_SAMPLES), np.float32)
            invalid = np.empty((2, WINDOW_SAMPLES), bool)

            for ch in (0, 1):
                xc, mc = read_window(
                    self.src[ch][i],
                    int(self.start[i]),
                    int(self.end[i])
                )

                frac = float(mc.mean())
                if frac > MAX_INVALID_FRACTION:
                    raise RuntimeError(
                        f"Unexpected invalid fraction {frac:.4f}: "
                        f"{self.df.at[i, 'record_id']} ch{ch}"
                    )

                s = self.ecg_stats[ch]
                xc = (xc - s["mean"]) / s["std"]
                xc[mc] = 0.0

                x[ch] = xc
                invalid[ch] = mc
        else:
            x = np.zeros((2, 1), np.float32)
            invalid = np.zeros((2, 1), bool)

        return {
            "x": torch.from_numpy(x),
            "invalid_mask": torch.from_numpy(invalid),
            "hrv": torch.from_numpy(self.hrv[i]),
            "hrv_available": torch.from_numpy(self.hrv_available[i]),
            "label": torch.tensor(self.label[i])
        }


def patient_class_weights(df):
    """
    Each patient/class group receives equal total weight within its class.
    The two classes then receive equal total weight.
    """
    key = (
        df["patient_id"].astype(str)
        + "|"
        + df["label"].astype(str)
    )

    counts = key.map(key.value_counts()).to_numpy(float)
    patients_per_class = (
        df.groupby("label")["patient_id"].nunique()
    )
    n_patients = df["label"].map(patients_per_class).to_numpy(float)

    weights = 1.0 / (counts * n_patients)
    weights /= weights.mean()
    return weights.astype(np.float64)


def balanced_sampler(df, seed):
    weights = patient_class_weights(df)
    generator = torch.Generator().manual_seed(seed)

    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(df),
        replacement=True,
        generator=generator
    )


# =====================================================================
# 8. MODEL ARCHITECTURES
# =====================================================================

class ECGEncoder(nn.Module):
    def __init__(self, dropout=DROPOUT):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(4, 32, 15, stride=4, padding=7),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, 9, stride=2, padding=4),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, 7, stride=2, padding=3),
            nn.GroupNorm(8, 128),
            nn.GELU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.GELU()
        )

    def forward(self, x, invalid_mask):
        valid_channels = (~invalid_mask).float()
        return self.net(torch.cat([x, valid_channels], dim=1))


class HRVEncoder(nn.Module):
    def __init__(self, dropout=DROPOUT):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(2 * len(FEATURES) + 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU()
        )

    def forward(self, hrv, available):
        z = torch.cat(
            [hrv.flatten(1), available.float()],
            dim=1
        )
        return self.net(z)


def classification_head(n_in, dropout=DROPOUT):
    return nn.Sequential(
        nn.Linear(n_in, 64),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(64, 1)
    )


class ForecastModel(nn.Module):
    """
    ecg: ECG-only CNN
    hrv: HRV-only window-level feature encoder
    concat: ECG-HRV concatenation
    uatf: quality-aware gated fusion
    """

    def __init__(self, mode, use_sqi_in_gate=USE_SQI_IN_GATE):
        super().__init__()

        self.mode = mode
        self.use_sqi = use_sqi_in_gate

        if mode in ("ecg", "concat", "uatf"):
            self.ecg_encoder = ECGEncoder()

        if mode in ("hrv", "concat", "uatf"):
            self.hrv_encoder = HRVEncoder()

        if mode in ("ecg", "hrv", "uatf"):
            self.head = classification_head(128)
        elif mode == "concat":
            self.head = classification_head(256)
        else:
            raise ValueError(mode)

        if mode == "uatf":
            gate_input = 256 + (4 if use_sqi_in_gate else 0)
            self.gate = nn.Sequential(
                nn.Linear(gate_input, 128),
                nn.Sigmoid()
            )

    def forward(self, x, invalid_mask, hrv, available, return_gate=False):
        gate = None

        if self.mode == "ecg":
            z = self.ecg_encoder(x, invalid_mask)

        elif self.mode == "hrv":
            z = self.hrv_encoder(hrv, available)

        else:
            e = self.ecg_encoder(x, invalid_mask)
            h = self.hrv_encoder(hrv, available)

            if self.mode == "concat":
                z = torch.cat([e, h], dim=1)

            else:
                gate_inputs = [e, h]

                if self.use_sqi:
                    ecg_invalid_fraction = invalid_mask.float().mean(dim=2)
                    hrv_availability = available.float()
                    gate_inputs += [
                        ecg_invalid_fraction,
                        hrv_availability
                    ]

                gate = self.gate(torch.cat(gate_inputs, dim=1))
                z = gate * e + (1.0 - gate) * h

        logits = self.head(z).squeeze(1)
        return (logits, gate) if return_gate else logits


# =====================================================================
# 9. TRAINING AND PREDICTION
# =====================================================================

def to_device(batch):
    return (
        batch["x"].to(DEVICE, non_blocking=True),
        batch["invalid_mask"].to(DEVICE, non_blocking=True),
        batch["hrv"].to(DEVICE),
        batch["hrv_available"].to(DEVICE),
        batch["label"].to(DEVICE)
    )


def enable_mc_dropout(model):
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


@torch.no_grad()
def predict(model, loader, mc_dropout=False):
    if mc_dropout:
        enable_mc_dropout(model)
    else:
        model.eval()

    probabilities = []
    gates = []

    for batch in loader:
        x, invalid, hrv, available, _ = to_device(batch)
        logits, gate = model(
            x, invalid, hrv, available,
            return_gate=True
        )

        probabilities.append(torch.sigmoid(logits).cpu().numpy())

        if gate is not None:
            gates.append(gate.mean(dim=1).cpu().numpy())

    return (
        np.concatenate(probabilities),
        np.concatenate(gates) if gates else None
    )


def train_model(mode, loaders, checkpoint, seed):
    done_flag = checkpoint.with_suffix(".done")
    model = ForecastModel(mode).to(DEVICE)

    # Skip only a completed model with a matching configuration.
    if RESUME and done_flag.exists() and checkpoint.exists():
        info = json.loads(done_flag.read_text())

        if info.get("config_hash") == CONFIG_HASH:
            saved = torch.load(checkpoint, map_location=DEVICE)
            model.load_state_dict(saved["model"])
            model.eval()
            print(
                f"    completed checkpoint reused: {checkpoint.name} "
                f"(epoch {info['best_epoch']})"
            )
            return model, info

        print(f"    configuration changed; retraining {checkpoint.name}")
        done_flag.unlink()

    set_seed(seed)

    # Give each model the same deterministic sampler sequence.
    sampler = loaders["train"].sampler
    if isinstance(sampler, WeightedRandomSampler):
        sampler.generator.manual_seed(seed)

    model = ForecastModel(mode).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    pos_weight = (
        1.0 if USE_BALANCED_SAMPLER
        else loaders["pos_weight"]
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=DEVICE)
    )

    y_val = loaders["validation"].dataset.label.astype(int)

    best_ap = -1.0
    best_epoch = 0
    bad_epochs = 0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []

        for batch in loaders["train"]:
            x, invalid, hrv, available, y = to_device(batch)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x, invalid, hrv, available)
            loss = criterion(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            losses.append(float(loss.item()))

        p_val, _ = predict(model, loaders["validation"])
        ap = float(average_precision_score(y_val, p_val))

        print(
            f"    {mode:6s} epoch {epoch:02d}/{EPOCHS} "
            f"loss={np.mean(losses):.4f} "
            f"val_PR-AUC={ap:.4f}"
        )

        if ap > best_ap + 1e-5:
            best_ap = ap
            best_epoch = epoch
            bad_epochs = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "best_epoch": epoch,
                    "best_val_pr_auc": best_ap,
                    "mode": mode,
                    "seed": seed,
                    "config_hash": CONFIG_HASH
                },
                checkpoint
            )

        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    assert checkpoint.exists(), f"No best checkpoint produced: {checkpoint}"

    saved = torch.load(checkpoint, map_location=DEVICE)
    model.load_state_dict(saved["model"])
    model.eval()

    info = {
        "best_epoch": int(saved["best_epoch"]),
        "best_val_pr_auc": float(saved["best_val_pr_auc"]),
        "epochs_run": int(epoch),
        "seed": int(seed),
        "train_minutes": round((time.time() - start_time) / 60, 2),
        "config_hash": CONFIG_HASH
    }

    # Completion marker is written only after best-state reload succeeds.
    done_flag.write_text(json.dumps(info, indent=2))

    return model, info


# =====================================================================
# 10. METRICS AND PREDICTION SAVING
# =====================================================================

def best_f1_threshold(y, probabilities):
    thresholds = np.linspace(0.01, 0.99, 197)
    scores = [
        f1_score(
            y,
            (probabilities >= threshold).astype(int),
            zero_division=0
        )
        for threshold in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def metric_dict(y, probabilities, threshold):
    prediction = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y, prediction, labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(y)) == 2

    return {
        "n": int(len(y)),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, prediction)),
        "sensitivity": float(recall_score(y, prediction, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(y, probabilities))
            if both_classes else None
        ),
        "pr_auc": (
            float(average_precision_score(y, probabilities))
            if both_classes else None
        ),
        "brier": float(brier_score_loss(y, probabilities))
    }


META_COLS = [
    "dataset", "record_id", "patient_id",
    "start_idx", "end_idx", "label", "split",
    "window_group", "lead_time_min",
    "prediction_time_sec", "vf_onset_time_sec"
]


def save_predictions(
    df, probabilities, threshold, path, model_name, extra=None
):
    out = df[
        [c for c in META_COLS if c in df.columns]
    ].copy()

    out["model"] = model_name
    out["probability"] = probabilities
    out["threshold"] = float(threshold)
    out["predicted_label"] = (
        probabilities >= threshold
    ).astype(int)

    for key, value in (extra or {}).items():
        out[key] = value

    out.to_csv(path, index=False)


def record_result(
    rows, fold, name,
    y_val, p_val, y_test, p_test,
    splits, pred_dir,
    extra_info=None, extra_val=None, extra_test=None
):
    threshold = best_f1_threshold(y_val, p_val)
    metrics = metric_dict(y_test, p_test, threshold)

    metrics["val_pr_auc"] = float(
        average_precision_score(y_val, p_val)
    )
    metrics.update({
        "fold": fold,
        "model": name,
        **(extra_info or {})
    })

    rows.append(metrics)

    save_predictions(
        splits["validation"], p_val, threshold,
        pred_dir / f"{name}_validation_predictions.csv",
        name, extra_val
    )

    save_predictions(
        splits["test"], p_test, threshold,
        pred_dir / f"{name}_test_predictions.csv",
        name, extra_test
    )

    print(
        f"  {name:30s} "
        f"val PR-AUC={metrics['val_pr_auc']:.4f} | "
        f"test PR-AUC={metrics['pr_auc']} | "
        f"test F1={metrics['f1']:.4f}"
    )

    return metrics


# =====================================================================
# 11. FIVE-FOLD MODEL DEVELOPMENT
# =====================================================================

all_metrics = []
fold_summaries = []

for fold in FOLDS:
    print("\n" + "#" * 78)
    print(f"FOLD F{fold}")
    print("#" * 78)

    fold_dir = OUT_DIR / f"F{fold}"
    ckpt_dir = fold_dir / "checkpoints"
    pred_dir = fold_dir / "predictions"

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    fold_done = fold_dir / "FOLD_COMPLETE.json"
    metrics_csv = fold_dir / f"F{fold}_metrics.csv"

    # Resume a fold only when its configuration matches.
    if RESUME and fold_done.exists() and metrics_csv.exists():
        saved_fold = json.loads(fold_done.read_text())

        if saved_fold.get("config_hash") == CONFIG_HASH:
            print(f"F{fold} already complete — loading saved metrics.")
            all_metrics += pd.read_csv(metrics_csv).to_dict("records")
            fold_summaries.append(saved_fold)
            continue

        print(f"F{fold} configuration changed — rerunning fold.")
        fold_done.unlink()

    # ---------------------------------------------------------------
    # Load fold manifests and verify patient separation.
    # ---------------------------------------------------------------

    df = load_fold_manifest(fold)

    splits = {
        s: df[df["split"] == s].reset_index(drop=True)
        for s in SPLITS
    }

    patients = {
        s: set(splits[s]["patient_id"])
        for s in SPLITS
    }

    assert all(len(splits[s]) > 0 for s in SPLITS)

    assert patients["train"].isdisjoint(patients["validation"])
    assert patients["train"].isdisjoint(patients["test"])
    assert patients["validation"].isdisjoint(patients["test"])

    for s in SPLITS:
        assert splits[s]["label"].nunique() == 2, (
            f"F{fold}/{s}: both classes required for this stage"
        )

    y = {
        s: splits[s]["label"].to_numpy(int)
        for s in SPLITS
    }

    print(
        "Patients:",
        {s: len(patients[s]) for s in SPLITS}
    )
    print(
        "Windows:",
        {s: len(splits[s]) for s in SPLITS}
    )
    print(
        "Positive windows:",
        {s: int(y[s].sum()) for s in SPLITS}
    )

    # ---------------------------------------------------------------
    # HRV joins.
    # ---------------------------------------------------------------

    raw_hrv = {
        s: attach_raw_hrv(splits[s])
        for s in SPLITS
    }

    # ---------------------------------------------------------------
    # Train-only normalisation.
    # ---------------------------------------------------------------

    stats_path = fold_dir / "train_only_normalisation.json"

    if RESUME and stats_path.exists():
        saved_stats = json.loads(stats_path.read_text())

        ecg_stats = {
            int(k): v for k, v in saved_stats["ecg"].items()
        }
        hrv_stats = {
            int(k): v for k, v in saved_stats["hrv"].items()
        }

    else:
        ecg_stats = fit_ecg_stats(
            splits["train"], SEED + fold
        )
        hrv_stats = fit_hrv_stats(
            raw_hrv["train"][0],
            raw_hrv["train"][1]
        )

        stats_path.write_text(
            json.dumps(
                {
                    "ecg": ecg_stats,
                    "hrv": hrv_stats,
                    "log_features": LOG_FEATURES,
                    "hrv_clip": HRV_CLIP,
                    "fitted_on": "training patients only",
                    "config_hash": CONFIG_HASH
                },
                indent=2
            )
        )

    hrv_z = {
        s: hrv_transform(
            raw_hrv[s][0],
            raw_hrv[s][1],
            hrv_stats
        )
        for s in SPLITS
    }

    hrv_available = {
        s: raw_hrv[s][1]
        for s in SPLITS
    }

    # ---------------------------------------------------------------
    # Data loaders.
    # ---------------------------------------------------------------

    def make_loaders(load_ecg):
        datasets = {
            s: ECGHRVDataset(
                splits[s],
                hrv_z[s],
                hrv_available[s],
                ecg_stats,
                load_ecg=load_ecg
            )
            for s in SPLITS
        }

        pin = DEVICE.type == "cuda" and load_ecg

        train_sampler = (
            balanced_sampler(splits["train"], SEED + fold)
            if USE_BALANCED_SAMPLER else None
        )

        loaders = {
            "train": DataLoader(
                datasets["train"],
                batch_size=BATCH_SIZE,
                sampler=train_sampler,
                shuffle=not USE_BALANCED_SAMPLER,
                num_workers=NUM_WORKERS,
                pin_memory=pin
            ),
            "pos_weight": float(
                (y["train"] == 0).sum()
                / max((y["train"] == 1).sum(), 1)
            )
        }

        for split in ["validation", "test"]:
            loaders[split] = DataLoader(
                datasets[split],
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=pin
            )

        return loaders

    loaders_ecg = make_loaders(load_ecg=True)
    loaders_hrv = make_loaders(load_ecg=False)

    fold_rows = []

    # ---------------------------------------------------------------
    # Classical baselines: patient/class-balanced sample weights.
    # Hyperparameters selected using validation PR-AUC.
    # ---------------------------------------------------------------

    def hrv_matrix(split):
        return np.concatenate(
            [
                hrv_z[split].reshape(len(hrv_z[split]), -1),
                hrv_available[split].astype(np.float32)
            ],
            axis=1
        )

    X_train = hrv_matrix("train")
    X_val = hrv_matrix("validation")
    X_test = hrv_matrix("test")

    classical_weights = patient_class_weights(splits["train"])

    classical_models = {
        "B1_HRV_RBF_SVM": [
            (
                f"C={c}",
                SVC(
                    kernel="rbf",
                    C=c,
                    gamma="scale",
                    probability=True,
                    random_state=SEED + fold
                )
            )
            for c in SVM_C_GRID
        ],
        "B2_HRV_RandomForest": [
            (
                f"min_samples_leaf={leaf}",
                RandomForestClassifier(
                    n_estimators=300,
                    max_features="sqrt",
                    min_samples_leaf=leaf,
                    random_state=SEED + fold,
                    n_jobs=-1
                )
            )
            for leaf in RF_LEAF_GRID
        ]
    }

    print("\nClassical HRV baselines")

    for name, candidates in classical_models.items():
        best = None
        candidate_results = []

        for parameter_name, classifier in candidates:
            classifier.fit(
                X_train,
                y["train"],
                sample_weight=classical_weights
            )

            p_val = classifier.predict_proba(X_val)[:, 1]
            ap = float(
                average_precision_score(y["validation"], p_val)
            )

            candidate_results.append({
                "parameter": parameter_name,
                "validation_pr_auc": ap
            })

            if best is None or ap > best[0]:
                best = (ap, parameter_name, classifier)

        best_ap, chosen_parameter, classifier = best

        joblib.dump(
            classifier,
            ckpt_dir / f"{name}.joblib"
        )

        (ckpt_dir / f"{name}_tuning.json").write_text(
            json.dumps(
                {
                    "selected_parameter": chosen_parameter,
                    "selected_validation_pr_auc": best_ap,
                    "candidates": candidate_results,
                    "sample_weighting": "patient-and-class balanced"
                },
                indent=2
            )
        )

        p_val = classifier.predict_proba(X_val)[:, 1]
        p_test = classifier.predict_proba(X_test)[:, 1]

        record_result(
            fold_rows, fold, name,
            y["validation"], p_val,
            y["test"], p_test,
            splits, pred_dir,
            {
                "selected_hyperparameter": chosen_parameter,
                "selected_validation_pr_auc": best_ap
            }
        )

    # ---------------------------------------------------------------
    # B3 and B4: single neural baselines.
    # ---------------------------------------------------------------

    for name, mode, loaders in [
        ("B3_ECG_CNN", "ecg", loaders_ecg),
        ("B4_HRV_MLP", "hrv", loaders_hrv)
    ]:
        print(f"\nTraining {name}")

        model, info = train_model(
            mode,
            loaders,
            ckpt_dir / f"{name}.pt",
            SEED + fold
        )

        p_val, _ = predict(model, loaders["validation"])
        p_test, _ = predict(model, loaders["test"])

        record_result(
            fold_rows, fold, name,
            y["validation"], p_val,
            y["test"], p_test,
            splits, pred_dir,
            {"best_epoch": info["best_epoch"]}
        )

        del model

    # ---------------------------------------------------------------
    # B5 and B6: single member + five-member ensemble.
    # ---------------------------------------------------------------

    b6_member_one = None

    for family, mode in [
        ("B5_Concat", "concat"),
        ("B6_UATF", "uatf")
    ]:
        print(f"\nTraining {family}: {ENSEMBLE_SIZE} members")

        val_members = []
        test_members = []
        gate_val_members = []
        gate_test_members = []
        member_epochs = []

        for member in range(ENSEMBLE_SIZE):
            member_seed = SEED + fold * 100 + member

            model, info = train_model(
                mode,
                loaders_ecg,
                ckpt_dir / f"{family}_M{member + 1}.pt",
                member_seed
            )

            p_val, gate_val = predict(
                model, loaders_ecg["validation"]
            )
            p_test, gate_test = predict(
                model, loaders_ecg["test"]
            )

            val_members.append(p_val)
            test_members.append(p_test)
            member_epochs.append(info["best_epoch"])

            if gate_val is not None:
                gate_val_members.append(gate_val)
                gate_test_members.append(gate_test)

            if family == "B6_UATF" and member == 0:
                b6_member_one = model
            else:
                del model

        val_members = np.asarray(val_members)
        test_members = np.asarray(test_members)

        # Raw probabilities; row order matches the corresponding split CSV.
        np.save(
            pred_dir / f"{family}_members_validation.npy",
            val_members
        )
        np.save(
            pred_dir / f"{family}_members_test.npy",
            test_members
        )

        # Save every member with explicit window metadata.
        for member in range(ENSEMBLE_SIZE):
            member_threshold = best_f1_threshold(
                y["validation"], val_members[member]
            )

            save_predictions(
                splits["validation"],
                val_members[member],
                member_threshold,
                pred_dir / (
                    f"{family}_M{member + 1}_validation_predictions.csv"
                ),
                f"{family}_M{member + 1}"
            )

            save_predictions(
                splits["test"],
                test_members[member],
                member_threshold,
                pred_dir / (
                    f"{family}_M{member + 1}_test_predictions.csv"
                ),
                f"{family}_M{member + 1}"
            )

        # Member 1: single-model comparison.
        single_val_extra = None
        single_test_extra = None

        if gate_val_members:
            single_val_extra = {
                "mean_gate_ecg_weight": gate_val_members[0]
            }
            single_test_extra = {
                "mean_gate_ecg_weight": gate_test_members[0]
            }

        record_result(
            fold_rows, fold, f"{family}_Single",
            y["validation"], val_members[0],
            y["test"], test_members[0],
            splits, pred_dir,
            {"best_epoch": member_epochs[0]},
            single_val_extra,
            single_test_extra
        )

        # Ensemble mean and disagreement.
        ensemble_val = val_members.mean(axis=0)
        ensemble_test = test_members.mean(axis=0)

        ensemble_val_extra = {
            "ensemble_variance": val_members.var(axis=0)
        }
        ensemble_test_extra = {
            "ensemble_variance": test_members.var(axis=0)
        }

        if gate_val_members:
            ensemble_val_extra["mean_gate_ecg_weight"] = np.mean(
                gate_val_members, axis=0
            )
            ensemble_test_extra["mean_gate_ecg_weight"] = np.mean(
                gate_test_members, axis=0
            )

        record_result(
            fold_rows, fold, f"{family}_Ensemble",
            y["validation"], ensemble_val,
            y["test"], ensemble_test,
            splits, pred_dir,
            {
                "ensemble_size": ENSEMBLE_SIZE,
                "member_best_epochs": str(member_epochs),
                "mean_test_predictive_variance": float(
                    test_members.var(axis=0).mean()
                )
            },
            ensemble_val_extra,
            ensemble_test_extra
        )

    # ---------------------------------------------------------------
    # MC Dropout: threshold selected on MC-averaged validation output.
    # ---------------------------------------------------------------

    assert b6_member_one is not None

    print(
        f"\nMC Dropout on B6 member 1 "
        f"({MC_DROPOUT_PASSES} passes)"
    )

    set_seed(SEED + fold + 9000)

    mc_val = np.asarray([
        predict(
            b6_member_one,
            loaders_ecg["validation"],
            mc_dropout=True
        )[0]
        for _ in range(MC_DROPOUT_PASSES)
    ])

    mc_test = np.asarray([
        predict(
            b6_member_one,
            loaders_ecg["test"],
            mc_dropout=True
        )[0]
        for _ in range(MC_DROPOUT_PASSES)
    ])

    np.save(
        pred_dir / "B6_UATF_MCDropout_samples_validation.npy",
        mc_val
    )
    np.save(
        pred_dir / "B6_UATF_MCDropout_samples_test.npy",
        mc_test
    )

    mc_val_mean = mc_val.mean(axis=0)
    mc_test_mean = mc_test.mean(axis=0)

    record_result(
        fold_rows, fold, "B6_UATF_MCDropout",
        y["validation"], mc_val_mean,
        y["test"], mc_test_mean,
        splits, pred_dir,
        {
            "mc_passes": MC_DROPOUT_PASSES,
            "mean_test_predictive_variance": float(
                mc_test.var(axis=0).mean()
            )
        },
        {"mc_dropout_variance": mc_val.var(axis=0)},
        {"mc_dropout_variance": mc_test.var(axis=0)}
    )

    del b6_member_one

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------
    # Fold-level outputs.
    # ---------------------------------------------------------------

    fold_metrics_df = pd.DataFrame(fold_rows)
    fold_metrics_df.to_csv(metrics_csv, index=False)
    all_metrics += fold_rows

    fold_summary = {
        "fold": fold,
        "config_hash": CONFIG_HASH,
        **{
            f"{s}_windows": int(len(splits[s]))
            for s in SPLITS
        },
        **{
            f"{s}_positive": int(y[s].sum())
            for s in SPLITS
        },
        **{
            f"{s}_patients": sorted(patients[s])
            for s in SPLITS
        },
        "balanced_sampler": USE_BALANCED_SAMPLER,
        "sqi_in_gate": USE_SQI_IN_GATE,
        "normalisation_file": str(stats_path),
        "status": "COMPLETE"
    }

    fold_done.write_text(
        json.dumps(fold_summary, indent=2)
    )
    fold_summaries.append(fold_summary)

    print(f"\nF{fold} COMPLETE — saved to {fold_dir}")


# =====================================================================
# 12. AGGREGATION AND PLANNED COMPARISONS
# =====================================================================

metrics_df = pd.DataFrame(all_metrics)

assert len(metrics_df) > 0, "No model metrics were generated."

metrics_df.to_csv(
    OUT_DIR / "all_fold_model_metrics.csv",
    index=False
)

# Mean and standard deviation across outer folds.
summary_rows = []

for name, group in metrics_df.groupby("model", sort=False):
    row = {
        "model": name,
        "folds": int(len(group))
    }

    for metric in [
        "pr_auc", "roc_auc", "f1", "sensitivity",
        "specificity", "precision", "brier", "val_pr_auc"
    ]:
        values = pd.to_numeric(
            group[metric], errors="coerce"
        ).dropna()

        row[f"{metric}_mean"] = (
            float(values.mean()) if len(values) else None
        )
        row[f"{metric}_sd"] = (
            float(values.std(ddof=1)) if len(values) > 1 else None
        )

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)

# Pooled outer-test predictions.
# Each patient is tested in exactly one outer fold.
pooled_rows = []

for name in metrics_df["model"].unique():
    files = [
        OUT_DIR / f"F{fold}" / "predictions"
        / f"{name}_test_predictions.csv"
        for fold in FOLDS
    ]

    if all(p.exists() for p in files):
        combined = pd.concat(
            [pd.read_csv(p) for p in files],
            ignore_index=True
        )

        pooled_rows.append({
            "model": name,
            "pooled_n": int(len(combined)),
            "pooled_pr_auc": float(
                average_precision_score(
                    combined["label"],
                    combined["probability"]
                )
            ),
            "pooled_roc_auc": float(
                roc_auc_score(
                    combined["label"],
                    combined["probability"]
                )
            )
        })

if pooled_rows:
    summary_df = summary_df.merge(
        pd.DataFrame(pooled_rows),
        on="model",
        how="left"
    )

summary_df.to_csv(
    OUT_DIR / "model_comparison_summary.csv",
    index=False
)

# Planned fold-wise test PR-AUC contrasts.
contrasts = {
    "gate_effect_B6_single_minus_B5_single": (
        "B6_UATF_Single", "B5_Concat_Single"
    ),
    "B6_ensemble_effect": (
        "B6_UATF_Ensemble", "B6_UATF_Single"
    ),
    "ensemble_fusion_comparison": (
        "B6_UATF_Ensemble", "B5_Concat_Ensemble"
    ),
    "multimodal_vs_ECG": (
        "B5_Concat_Single", "B3_ECG_CNN"
    ),
    "multimodal_vs_HRV": (
        "B5_Concat_Single", "B4_HRV_MLP"
    )
}

pivot = metrics_df.pivot_table(
    index="fold",
    columns="model",
    values="pr_auc"
)

contrast_rows = []

for label, (model_a, model_b) in contrasts.items():
    if model_a in pivot.columns and model_b in pivot.columns:
        difference = (
            pivot[model_a] - pivot[model_b]
        ).dropna()

        contrast_rows.append({
            "contrast": label,
            "folds": int(len(difference)),
            "mean_diff_pr_auc": float(difference.mean()),
            "folds_positive": int((difference > 0).sum()),
            "per_fold": json.dumps(
                difference.round(4).to_dict()
            )
        })

contrast_df = pd.DataFrame(contrast_rows)

contrast_df.to_csv(
    OUT_DIR / "planned_contrasts_pr_auc.csv",
    index=False
)

# =====================================================================
# 13. FINAL SUMMARY
# =====================================================================

final_summary = {
    "project": "UATF-VF Thesis Part II",
    "step": "3C",
    "version": "v3",
    "config_hash": CONFIG_HASH,
    "objective": (
        "Supervised VF forecasting 10-30 minutes before onset"
    ),
    "input_window_sec": 300,
    "sampling_frequency_hz": FS,
    "folds": FOLDS,
    "ensemble_size": ENSEMBLE_SIZE,
    "mc_dropout_passes": MC_DROPOUT_PASSES,
    "balanced_sampler": USE_BALANCED_SAMPLER,
    "sqi_in_gate": USE_SQI_IN_GATE,
    "hrv": {
        "features": FEATURES,
        "log_features": LOG_FEATURES,
        "clip": HRV_CLIP,
        "availability_rule": (
            f"n_rr >= {MIN_RR} and all six features finite"
        )
    },
    "threshold_rule": (
        "Maximum window-level F1 on validation predictions; "
        "provisional comparison threshold only"
    ),
    "uncertainty": (
        "Ensemble predictive variance and MC Dropout variance "
        "are estimated and saved; not yet used in alarm decisions"
    ),
    "temporal_scope": (
        "One 5-minute input window per prediction. ECG learns "
        "within-window patterns; HRV is encoded as window-level features. "
        "No sequence of successive prediction times is modelled."
    ),
    "device": str(DEVICE),
    "completed_folds": fold_summaries,
    "outputs": {
        "fold_metrics": str(
            OUT_DIR / "all_fold_model_metrics.csv"
        ),
        "comparison": str(
            OUT_DIR / "model_comparison_summary.csv"
        ),
        "contrasts": str(
            OUT_DIR / "planned_contrasts_pr_auc.csv"
        )
    },
    "scope": (
        "Window-level development only. Validation and test predictions, "
        "ensemble-member outputs, MC Dropout samples, and metadata are saved. "
        "The next stage must use validation patients only for calibration, "
        "sequential alarm-rule selection, and uncertainty/SQI gating. "
        "Event sensitivity, lead time, false alarms per valid monitoring "
        "hour, and monitoring coverage must be evaluated separately."
    ),
    "status": "STEP_3C_COMPLETE"
}

(OUT_DIR / "step3C_final_summary.json").write_text(
    json.dumps(final_summary, indent=2, default=str)
)

pd.set_option("display.width", 220)

print("\n" + "=" * 78)
print("STEP 3C v3 — COMPLETE")
print("=" * 78)

print(
    summary_df[
        [
            "model", "folds",
            "pr_auc_mean", "pr_auc_sd",
            "pooled_pr_auc", "pooled_roc_auc",
            "f1_mean", "brier_mean"
        ]
    ].round(4).to_string(index=False)
)

print("\nPlanned test PR-AUC contrasts:")
if len(contrast_df):
    print(
        contrast_df[
            [
                "contrast", "folds",
                "mean_diff_pr_auc", "folds_positive"
            ]
        ].round(4).to_string(index=False)
    )

print("\nConfiguration:", CONFIG_HASH)
print("Saved to:", OUT_DIR)
