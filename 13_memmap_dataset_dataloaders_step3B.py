"""
Step 3B-B v4: memory-mapped paired ECG dataset and dataloaders.

Extracted verbatim from the project Colab notebook (cells 76).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 76 =====================

# =============================================================================
# STEP 3B-B v4 — COMPLETE CORRECTED MEMORY-MAPPED DATASET + DATALOADERS
#
# Uses:
#   - Frozen Step 3A paired manifests
#   - Existing Step 3B-A NPY cache
#   - Exact six HRV feature columns
#   - Patient-wise outer folds
#
# Corrected:
#   - Uses iloc instead of itertuples() for underscore-prefixed columns.
#   - Preserves nested NPY cache paths.
#   - Allows one-class validation/test partitions.
#   - Does not compare patient IDs across different databases.
#   - Keeps NSRDB separate from the SDDB outer-fold loaders.
#
# No model training. No preprocessing changes. No modification of frozen data.
# =============================================================================

import os
import gc
import json
import time
import shutil
import warnings
from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore", category=UserWarning)

# -----------------------------------------------------------------------------
# 1. CONFIGURATION
# -----------------------------------------------------------------------------

ROOT = Path(
    "/content/drive_rec_fresh/MyDrive/"
    "UATF_VF_Prediction_Thesis_Part_II"
)

STEP3A_DIR = ROOT / "experiments" / "step3A_model_manifests_v3"
CACHE_DIR = ROOT / "experiments" / "step3B_npy_cache_v1"

CACHE_MANIFEST = CACHE_DIR / "step3B_npy_cache_manifest.csv"
CACHE_SUMMARY = CACHE_DIR / "step3B_npy_cache_summary.json"

HRV_FILE = (
    ROOT / "experiments" / "hrv_features_v1"
    / "hrv_features_all_windows.csv"
)

OUTPUT_DIR = ROOT / "experiments" / "step3B_tensor_ready_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_CACHE_DIR = Path("/content/step3B_npy_cache_local_v2")

WINDOW_SAMPLES = 38400
EXPECTED_FS = 128
EXPECTED_CHANNELS = (0, 1)
MAX_INVALID_FRACTION = 0.01

BATCH_SIZE = 4
NUM_WORKERS = 0
PIN_MEMORY = torch.cuda.is_available()
MAX_CACHED_FILES = 8

HRV_CORE_COLUMNS = [
    "mean_rr_ms",
    "sdnn_ms",
    "rmssd_ms",
    "mean_hr_bpm",
    "sd1_ms",
    "sd2_ms",
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 88)
print("STEP 3B-B v4 — MEMORY-MAPPED DATASET PREPARATION")
print("=" * 88)
print("Project:", ROOT)
print("Step 3A:", STEP3A_DIR)
print("NPY cache:", CACHE_DIR)
print("Local cache:", LOCAL_CACHE_DIR)
print("Device:", DEVICE)

# -----------------------------------------------------------------------------
# 2. REQUIRED FILES
# -----------------------------------------------------------------------------

required_paths = [
    ROOT,
    STEP3A_DIR,
    CACHE_DIR,
    CACHE_MANIFEST,
    CACHE_SUMMARY,
    HRV_FILE,
]

missing = [str(p) for p in required_paths if not p.exists()]

if missing:
    raise FileNotFoundError(
        "Required files/folders missing:\n" + "\n".join(missing)
    )

with open(CACHE_SUMMARY, "r") as f:
    cache_summary = json.load(f)

if cache_summary.get("status") != "PASS":
    raise RuntimeError(
        "Step 3B-A cache summary does not report PASS."
    )

print("\nStep 3B-A cache status:", cache_summary.get("status"))

# -----------------------------------------------------------------------------
# 3. HELPER FUNCTIONS
# -----------------------------------------------------------------------------

def find_column(df, candidates, description, required=True):
    lower_map = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    if required:
        raise KeyError(
            f"Missing {description}.\n"
            f"Tried: {candidates}\n"
            f"Available: {list(df.columns)}"
        )

    return None


def normalise_path(value):
    if pd.isna(value):
        return None

    try:
        return str(Path(str(value)).resolve())
    except Exception:
        return str(value)


# -----------------------------------------------------------------------------
# 4. READ NPY CACHE MANIFEST AND INVENTORY
# -----------------------------------------------------------------------------

cache_df = pd.read_csv(CACHE_MANIFEST)

if cache_df.empty:
    raise RuntimeError("NPY cache manifest is empty.")

cache_source_col = find_column(
    cache_df,
    ["source_npz_path", "source_path", "npz_path", "original_npz_path"],
    "source NPZ path column"
)

cache_signal_col = find_column(
    cache_df,
    ["signal_npy_path", "signal_path", "npy_signal_path"],
    "signal NPY path column"
)

cache_mask_col = find_column(
    cache_df,
    [
        "invalid_mask_npy_path",
        "invalid_mask_path",
        "mask_npy_path",
        "npy_invalid_mask_path",
    ],
    "invalid-mask NPY path column"
)


def npy_files_in(folder):
    """Recursively inventory NPY files, retaining relative paths."""
    folder = Path(folder)

    return {
        p.relative_to(folder).as_posix(): p.stat().st_size
        for p in folder.rglob("*.npy")
        if p.is_file()
    }


cache_inventory = npy_files_in(CACHE_DIR)

if not cache_inventory:
    raise RuntimeError("No NPY files found in the cache directory.")

print("\nNPY cache inventory:")
print("Files:", len(cache_inventory))
print(
    "Size (GB):",
    round(sum(cache_inventory.values()) / (1024 ** 3), 3)
)

# -----------------------------------------------------------------------------
# 5. RESOLVE NPY PATHS AND COPY TO LOCAL DISK
# -----------------------------------------------------------------------------

def resolve_cache_relative_path(value):
    p = Path(str(value))

    if p.is_absolute():
        try:
            return p.resolve().relative_to(CACHE_DIR.resolve())
        except ValueError:
            try:
                return p.resolve().relative_to(ROOT.resolve())
            except ValueError:
                raise RuntimeError(
                    f"NPY path is outside project/cache: {value}"
                )

    candidate_cache = CACHE_DIR / p

    if candidate_cache.exists():
        return candidate_cache.relative_to(CACHE_DIR)

    candidate_root = ROOT / p

    if candidate_root.exists():
        try:
            return candidate_root.relative_to(CACHE_DIR)
        except ValueError:
            pass

    return p


LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

copied = 0
already_valid = 0

print("\nChecking local NPY cache...")

for relative_path, expected_size in cache_inventory.items():

    source_path = CACHE_DIR / relative_path
    local_path = LOCAL_CACHE_DIR / relative_path

    local_path.parent.mkdir(parents=True, exist_ok=True)

    if (
        local_path.exists()
        and local_path.stat().st_size == expected_size
    ):
        already_valid += 1
        continue

    shutil.copy2(source_path, local_path)

    if local_path.stat().st_size != expected_size:
        raise IOError(
            f"Local copy size mismatch: {relative_path}"
        )

    copied += 1

print("Newly copied:", copied)
print("Already valid:", already_valid)

# -----------------------------------------------------------------------------
# 6. BUILD SOURCE NPZ -> LOCAL NPY LOOKUP
# -----------------------------------------------------------------------------

cache_lookup = {}

for _, row in cache_df.iterrows():

    source_value = row[cache_source_col]
    signal_value = row[cache_signal_col]
    mask_value = row[cache_mask_col]

    if (
        pd.isna(source_value)
        or pd.isna(signal_value)
        or pd.isna(mask_value)
    ):
        continue

    source_key = normalise_path(source_value)

    signal_relative = resolve_cache_relative_path(signal_value)
    mask_relative = resolve_cache_relative_path(mask_value)

    signal_local = LOCAL_CACHE_DIR / signal_relative
    mask_local = LOCAL_CACHE_DIR / mask_relative

    if not signal_local.exists():
        raise FileNotFoundError(signal_local)

    if not mask_local.exists():
        raise FileNotFoundError(mask_local)

    cache_lookup[source_key] = {
        "signal": str(signal_local),
        "mask": str(mask_local),
    }

if not cache_lookup:
    raise RuntimeError("No valid source-to-cache mappings were created.")

basename_lookup = {}

for source_key, item in cache_lookup.items():
    basename = Path(source_key).name
    basename_lookup.setdefault(basename, []).append(item)


def resolve_source_npz(source_value):

    if pd.isna(source_value):
        raise ValueError("Empty source NPZ path in paired manifest.")

    source_key = normalise_path(source_value)

    if source_key in cache_lookup:
        return cache_lookup[source_key]

    basename = Path(str(source_value)).name
    candidates = basename_lookup.get(basename, [])

    if len(candidates) == 1:
        return candidates[0]

    raise FileNotFoundError(
        "Could not uniquely resolve NPZ source path.\n"
        f"Source: {source_value}\n"
        f"Basename matches: {len(candidates)}"
    )


print("\nResolved source NPZ entries:", len(cache_lookup))

# -----------------------------------------------------------------------------
# 7. LOAD HRV FEATURES
# -----------------------------------------------------------------------------

hrv_df = pd.read_csv(HRV_FILE)

required_hrv_columns = [
    "dataset",
    "record_id",
    "channel",
    "start_idx",
    "end_idx",
    "n_rr",
] + HRV_CORE_COLUMNS

missing_hrv = [
    c for c in required_hrv_columns
    if c not in hrv_df.columns
]

if missing_hrv:
    raise KeyError(
        f"Missing required HRV columns: {missing_hrv}"
    )

hrv_df["dataset"] = hrv_df["dataset"].astype(str)
hrv_df["record_id"] = hrv_df["record_id"].astype(str)

hrv_df["channel"] = pd.to_numeric(
    hrv_df["channel"], errors="coerce"
)

for col in ["start_idx", "end_idx", "n_rr"] + HRV_CORE_COLUMNS:
    hrv_df[col] = pd.to_numeric(
        hrv_df[col], errors="coerce"
    )

HRV_KEY_COLUMNS = [
    "dataset",
    "record_id",
    "channel",
    "start_idx",
    "end_idx",
]

if hrv_df.duplicated(HRV_KEY_COLUMNS).any():
    raise RuntimeError(
        "Duplicate HRV window keys detected."
    )

hrv_lookup = {}

for row in hrv_df[
    HRV_KEY_COLUMNS + ["n_rr"] + HRV_CORE_COLUMNS
].itertuples(index=False, name=None):

    dataset, record_id, channel, start_idx, end_idx, n_rr, *features = row

    if pd.isna(channel) or pd.isna(start_idx) or pd.isna(end_idx):
        continue

    key = (
        str(dataset),
        str(record_id),
        int(channel),
        int(start_idx),
        int(end_idx),
    )

    feature_values = np.asarray(
        features, dtype=np.float32
    )

    available = (
        pd.notna(n_rr)
        and float(n_rr) >= 30
        and np.isfinite(feature_values).all()
    )

    hrv_lookup[key] = {
        "features": feature_values,
        "available": bool(available),
        "n_rr": float(n_rr) if pd.notna(n_rr) else np.nan,
    }

print("\nHRV rows:", len(hrv_df))
print("HRV feature columns:", HRV_CORE_COLUMNS)
print(
    "HRV-available rows:",
    sum(v["available"] for v in hrv_lookup.values())
)

# -----------------------------------------------------------------------------
# 8. MEMORY-MAPPED FILE REGISTRY
# -----------------------------------------------------------------------------

_MEMMAP_REGISTRY = OrderedDict()


def get_memmap(path):

    path = str(path)

    if path in _MEMMAP_REGISTRY:
        _MEMMAP_REGISTRY.move_to_end(path)
        return _MEMMAP_REGISTRY[path]

    array = np.load(
        path,
        mmap_mode="r",
        allow_pickle=False
    )

    _MEMMAP_REGISTRY[path] = array

    while len(_MEMMAP_REGISTRY) > MAX_CACHED_FILES:
        _MEMMAP_REGISTRY.popitem(last=False)

    return array

# -----------------------------------------------------------------------------
# 9. MANIFEST COLUMN AND STANDARDISATION HELPERS
# -----------------------------------------------------------------------------

def load_fold_manifest(fold_number):

    path = STEP3A_DIR / f"F{fold_number}_paired_manifest.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if df.empty:
        raise RuntimeError(
            f"F{fold_number} paired manifest is empty."
        )

    return df


def prepare_manifest(df, fold_number):

    df = df.copy()

    column_map = {
        "dataset": ["dataset"],
        "record_id": ["record_id"],
        "patient_id": ["patient_id"],
        "start_idx": ["start_idx"],
        "end_idx": ["end_idx"],
        "label": ["label"],
        "ch0_path": ["ch0_ecg_npz_path"],
        "ch1_path": ["ch1_ecg_npz_path"],
    }

    resolved = {}

    for standard_name, candidates in column_map.items():
        resolved[standard_name] = find_column(
            df,
            candidates,
            standard_name
        )

    split_col = find_column(
        df,
        ["split", "subset", "data_split"],
        "split column"
    )

    use_col = find_column(
        df,
        ["paired_use_for_model", "use_for_model"],
        "model eligibility column",
        required=False
    )

    df["_dataset"] = df[resolved["dataset"]].astype(str)
    df["_record_id"] = df[resolved["record_id"]].astype(str)
    df["_patient_id"] = df[resolved["patient_id"]].astype(str)

    df["_start_idx"] = pd.to_numeric(
        df[resolved["start_idx"]], errors="raise"
    ).astype(np.int64)

    df["_end_idx"] = pd.to_numeric(
        df[resolved["end_idx"]], errors="raise"
    ).astype(np.int64)

    df["_label"] = pd.to_numeric(
        df[resolved["label"]], errors="raise"
    ).astype(np.int64)

    df["_ch0_source_path"] = df[resolved["ch0_path"]].astype(str)
    df["_ch1_source_path"] = df[resolved["ch1_path"]].astype(str)

    df["_split"] = (
        df[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({
            "val": "validation",
            "valid": "validation",
            "eval": "validation",
            "evaluation": "evaluation",
        })
    )

    # If Step 3A uses "evaluation" for the held-out test partition,
    # map it to test for the outer-fold loader.
    df["_split"] = df["_split"].replace({
        "evaluation": "test"
    })

    if use_col is not None:

        use_values = df[use_col]

        if use_values.dtype == object:
            use_values = (
                use_values.astype(str)
                .str.strip()
                .str.lower()
                .isin(["true", "1", "yes"])
            )
        else:
            use_values = use_values.fillna(False).astype(bool)

        df = df.loc[use_values].copy()

    df = df[
        df["_split"].isin(["train", "validation", "test"])
    ].copy()

    if df.empty:
        raise RuntimeError(
            f"F{fold_number}: no eligible train/validation/test rows."
        )

    if not df["_label"].isin([0, 1]).all():
        raise ValueError(
            f"F{fold_number}: labels must be binary 0/1."
        )

    lengths = df["_end_idx"] - df["_start_idx"]

    if not lengths.eq(WINDOW_SAMPLES).all():
        raise RuntimeError(
            f"F{fold_number}: unexpected window length detected."
        )

    return df.reset_index(drop=True)

# -----------------------------------------------------------------------------
# 10. PATIENT-LEVEL LEAKAGE CHECK
# -----------------------------------------------------------------------------

def check_patient_separation(df, fold_number):

    patient_sets = {
        split_name: set(
            df.loc[
                df["_split"] == split_name,
                "_patient_id"
            ].astype(str)
        )
        for split_name in ["train", "validation", "test"]
    }

    for a, b in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:

        overlap = patient_sets[a].intersection(
            patient_sets[b]
        )

        if overlap:
            raise RuntimeError(
                f"F{fold_number}: patient overlap between "
                f"{a} and {b}: {sorted(overlap)}"
            )

    train_labels = df.loc[
        df["_split"] == "train",
        "_label"
    ]

    if train_labels.nunique() < 2:
        raise RuntimeError(
            f"F{fold_number}/train requires both classes."
        )

    return patient_sets

# -----------------------------------------------------------------------------
# 11. PAIRED MEMORY-MAPPED DATASET
# -----------------------------------------------------------------------------

class UATFMemoryMappedDataset(Dataset):

    def __init__(self, manifest_df, split_name, fold_number):

        self.df = manifest_df[
            manifest_df["_split"] == split_name
        ].reset_index(drop=True)

        self.split_name = split_name
        self.fold_number = fold_number

        if self.df.empty:
            raise RuntimeError(
                f"F{fold_number}/{split_name}: no windows."
            )

        self.signal_paths = []
        self.mask_paths = []

        # IMPORTANT FIX:
        # Use iloc rather than itertuples(). Pandas renames fields
        # beginning with underscores when creating named tuples.
        for i in range(len(self.df)):

            row = self.df.iloc[i]

            ch0 = resolve_source_npz(
                row["_ch0_source_path"]
            )

            ch1 = resolve_source_npz(
                row["_ch1_source_path"]
            )

            self.signal_paths.append([
                ch0["signal"],
                ch1["signal"],
            ])

            self.mask_paths.append([
                ch0["mask"],
                ch1["mask"],
            ])

        self.labels = self.df["_label"].to_numpy(
            dtype=np.int64
        )

        self.start_indices = self.df["_start_idx"].to_numpy(
            dtype=np.int64
        )

        self.end_indices = self.df["_end_idx"].to_numpy(
            dtype=np.int64
        )

        self.dataset_names = (
            self.df["_dataset"].astype(str).to_numpy()
        )

        self.record_ids = (
            self.df["_record_id"].astype(str).to_numpy()
        )

        self.patient_ids = (
            self.df["_patient_id"].astype(str).to_numpy()
        )

        # Store channel-specific HRV features and availability.
        self.hrv_values = np.full(
            (
                len(self.df),
                2,
                len(HRV_CORE_COLUMNS)
            ),
            np.nan,
            dtype=np.float32
        )

        self.hrv_available = np.zeros(
            (len(self.df), 2),
            dtype=np.bool_
        )

        self.hrv_n_rr = np.full(
            (len(self.df), 2),
            np.nan,
            dtype=np.float32
        )

        for i, row in self.df.iterrows():

            common_key = (
                str(row["_dataset"]),
                str(row["_record_id"]),
                int(row["_start_idx"]),
                int(row["_end_idx"]),
            )

            for channel_position, channel_id in enumerate(
                EXPECTED_CHANNELS
            ):

                key = (
                    common_key[0],
                    common_key[1],
                    int(channel_id),
                    common_key[2],
                    common_key[3],
                )

                item = hrv_lookup.get(key)

                if item is not None:

                    self.hrv_values[i, channel_position] = (
                        item["features"]
                    )

                    self.hrv_available[i, channel_position] = (
                        item["available"]
                    )

                    self.hrv_n_rr[i, channel_position] = (
                        item["n_rr"]
                    )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        start_idx = int(self.start_indices[index])
        end_idx = int(self.end_indices[index])

        signals = []
        masks = []

        for channel_position in range(2):

            signal_map = get_memmap(
                self.signal_paths[index][channel_position]
            )

            mask_map = get_memmap(
                self.mask_paths[index][channel_position]
            )

            if signal_map.ndim != 1 or mask_map.ndim != 1:
                raise RuntimeError(
                    "Signal and invalid-mask arrays must be 1D."
                )

            if (
                end_idx > len(signal_map)
                or end_idx > len(mask_map)
            ):
                raise IndexError(
                    f"Window outside cached array bounds: "
                    f"{self.record_ids[index]} "
                    f"{start_idx}:{end_idx}"
                )

            signal = np.asarray(
                signal_map[start_idx:end_idx],
                dtype=np.float32
            ).copy()

            invalid_mask = np.asarray(
                mask_map[start_idx:end_idx],
                dtype=np.bool_
            ).copy()

            if len(signal) != WINDOW_SAMPLES:
                raise RuntimeError(
                    f"Incorrect signal length: {len(signal)}"
                )

            if len(invalid_mask) != WINDOW_SAMPLES:
                raise RuntimeError(
                    f"Incorrect mask length: {len(invalid_mask)}"
                )

            invalid_fraction = float(invalid_mask.mean())

            if invalid_fraction > MAX_INVALID_FRACTION:
                raise RuntimeError(
                    f"Invalid fraction exceeds threshold: "
                    f"{invalid_fraction:.5f}"
                )

            # Mask invalid samples in the model input only.
            # Original cached data remains unchanged.
            signal[invalid_mask] = 0.0

            signals.append(signal)
            masks.append(invalid_mask)

        x = np.stack(signals, axis=0)
        invalid_mask = np.stack(masks, axis=0)

        hrv = self.hrv_values[index].copy()
        hrv_available = self.hrv_available[index].copy()

        return {
            "x": torch.from_numpy(x),
            "invalid_mask": torch.from_numpy(invalid_mask),
            "hrv": torch.from_numpy(hrv),
            "hrv_available": torch.from_numpy(hrv_available),
            "label": torch.tensor(
                int(self.labels[index]),
                dtype=torch.long
            ),
            "metadata": {
                "fold": int(self.fold_number),
                "split": self.split_name,
                "dataset": self.dataset_names[index],
                "record_id": self.record_ids[index],
                "patient_id": self.patient_ids[index],
                "start_idx": start_idx,
                "end_idx": end_idx,
            },
        }

# -----------------------------------------------------------------------------
# 12. BUILD ALL FIVE OUTER FOLDS
# -----------------------------------------------------------------------------

FOLD_DATASETS = {}
FOLD_LOADERS = {}
fold_summary_rows = []

for fold_number in range(1, 6):

    print("\n" + "-" * 88)
    print(f"PREPARING FOLD {fold_number}")
    print("-" * 88)

    raw_manifest = load_fold_manifest(fold_number)

    fold_df = prepare_manifest(
        raw_manifest,
        fold_number
    )

    patient_sets = check_patient_separation(
        fold_df,
        fold_number
    )

    datasets = {}
    loaders = {}

    for split_name in ["train", "validation", "test"]:

        split_df = fold_df[
            fold_df["_split"] == split_name
        ]

        if split_df.empty:
            raise RuntimeError(
                f"F{fold_number}/{split_name} is empty."
            )

        # Only training requires both classes.
        # Validation and test may contain one class.
        if (
            split_name == "train"
            and split_df["_label"].nunique() < 2
        ):
            raise RuntimeError(
                f"F{fold_number}/train requires both classes."
            )

        dataset = UATFMemoryMappedDataset(
            fold_df,
            split_name,
            fold_number
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(split_name == "train"),
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            drop_last=False
        )

        datasets[split_name] = dataset
        loaders[split_name] = loader

        label_counts = (
            pd.Series(dataset.labels)
            .value_counts()
            .to_dict()
        )

        fold_summary_rows.append({
            "fold": fold_number,
            "split": split_name,
            "windows": len(dataset),
            "patients": len(patient_sets[split_name]),
            "negative_windows": int(label_counts.get(0, 0)),
            "positive_windows": int(label_counts.get(1, 0)),
            "hrv_available_channel_windows": int(
                dataset.hrv_available.sum()
            ),
            "hrv_missing_channel_windows": int(
                dataset.hrv_available.size
                - dataset.hrv_available.sum()
            ),
        })

        print(
            f"{split_name:12s} | "
            f"windows={len(dataset):6d} | "
            f"patients={len(patient_sets[split_name]):2d} | "
            f"labels={label_counts} | "
            f"HRV available="
            f"{int(dataset.hrv_available.sum())}/"
            f"{dataset.hrv_available.size}"
        )

    FOLD_DATASETS[fold_number] = datasets
    FOLD_LOADERS[fold_number] = loaders

# -----------------------------------------------------------------------------
# 13. F1 ONE-PASS DATALOADER BENCHMARK
# -----------------------------------------------------------------------------

print("\n" + "=" * 88)
print("F1 TRAIN DATALOADER ONE-PASS BENCHMARK")
print("=" * 88)

f1_train_loader = FOLD_LOADERS[1]["train"]

start_time = time.time()

n_batches = 0
n_windows = 0

for batch in f1_train_loader:

    x = batch["x"]
    invalid_mask = batch["invalid_mask"]
    hrv = batch["hrv"]
    hrv_available = batch["hrv_available"]
    labels = batch["label"]

    if tuple(x.shape[1:]) != (2, WINDOW_SAMPLES):
        raise RuntimeError(
            f"Unexpected ECG shape: {tuple(x.shape)}"
        )

    if invalid_mask.shape != x.shape:
        raise RuntimeError(
            "Invalid-mask shape does not match ECG."
        )

    if tuple(hrv.shape[1:]) != (
        2, len(HRV_CORE_COLUMNS)
    ):
        raise RuntimeError(
            f"Unexpected HRV shape: {tuple(hrv.shape)}"
        )

    if tuple(hrv_available.shape[1:]) != (2,):
        raise RuntimeError(
            f"Unexpected HRV availability shape: "
            f"{tuple(hrv_available.shape)}"
        )

    if labels.ndim != 1:
        raise RuntimeError("Labels must be one-dimensional.")

    n_batches += 1
    n_windows += int(x.shape[0])

elapsed = time.time() - start_time

print("Batches read:", n_batches)
print("Windows read:", n_windows)
print("Elapsed seconds:", round(elapsed, 3))

print(
    "Windows/second:",
    round(n_windows / elapsed, 2)
    if elapsed > 0 else "N/A"
)

# -----------------------------------------------------------------------------
# 14. SAVE FOLD SUMMARY
# -----------------------------------------------------------------------------

summary_df = pd.DataFrame(fold_summary_rows)

summary_csv = (
    OUTPUT_DIR / "step3B_fold_loader_summary_v4.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False
)

summary_json = {
    "step": "3B-B",
    "version": "v4",
    "status": "DATASET_AND_DATALOADER_READY",
    "device": DEVICE,
    "window_samples": WINDOW_SAMPLES,
    "sampling_frequency_hz": EXPECTED_FS,
    "channels": list(EXPECTED_CHANNELS),
    "max_invalid_fraction": MAX_INVALID_FRACTION,
    "hrv_core_columns": HRV_CORE_COLUMNS,
    "hrv_availability_rule": (
        "n_rr >= 30 and all six core HRV features finite"
    ),
    "cache_manifest_entries": int(len(cache_lookup)),
    "local_cache_directory": str(LOCAL_CACHE_DIR),
    "folds_prepared": sorted(FOLD_LOADERS.keys()),
    "f1_train_benchmark": {
        "batches": int(n_batches),
        "windows": int(n_windows),
        "elapsed_seconds": float(elapsed),
        "windows_per_second": (
            float(n_windows / elapsed)
            if elapsed > 0 else None
        ),
    },
    "model_training_performed": False,
    "frozen_preprocessing_modified": False,
    "nsrdb_mixed_into_sddb_folds": False,
}

summary_json_path = (
    OUTPUT_DIR / "step3B_loader_summary_v4.json"
)

with open(summary_json_path, "w") as f:
    json.dump(summary_json, f, indent=2)

# -----------------------------------------------------------------------------
# 15. FINAL REPORT
# -----------------------------------------------------------------------------

print("\n" + "=" * 88)
print("STEP 3B-B v4 — EXECUTION COMPLETE")
print("=" * 88)

print(summary_df.to_string(index=False))

print("\nSaved summary files:")
print(summary_csv)
print(summary_json_path)

print("\nModel training performed: NO")
print("Frozen V3 preprocessing modified: NO")
print("NSRDB mixed into SDDB outer folds: NO")
print("Outer folds prepared:", sorted(FOLD_LOADERS.keys()))
