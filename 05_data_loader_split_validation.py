"""
Phase 2 data loader and split validation (no training).

Extracted verbatim from the project Colab notebook (cells 34).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 34 =====================

# ================================================================
# UATF-VF | PHASE 2 — COMPLETE DATA LOADER & SPLIT VALIDATION
# Frozen preprocessing: V3
# No model training in this cell
# ================================================================

import os
import re
import gc
import random
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore", category=FutureWarning)

# ------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

SDDB_DIR = ROOT / "preprocessed_v3" / "SDDB_128Hz"
NSRDB_DIR = ROOT / "preprocessed_v3" / "NSRDB_128Hz"
META_DIR = ROOT / "metadata_v3"

POSITIVE_CSV = META_DIR / "SDDB_positive_paired_index_v3.csv"
NEGATIVE_CSV = META_DIR / "SDDB_distant_negative_paired_index_v3.csv"
CONTROL_CSV = META_DIR / "NSRDB_control_paired_index_v3.csv"

FS = 128
WINDOW_SECONDS = 300
WINDOW_SAMPLES = FS * WINDOW_SECONDS
EXPECTED_CHANNELS = 2

BATCH_SIZE = 16
NUM_WORKERS = 0

EXPECTED_FOLDS = {
    1: ["30", "31", "47", "50"],
    2: ["33", "35", "38", "43"],
    3: ["32", "45", "48", "51"],
    4: ["34", "39", "44", "52"],
    5: ["36", "37", "41", "46"],
}

print("=" * 70)
print("UATF-VF PHASE 2: DATA LOADER VALIDATION")
print("=" * 70)
print("Device:", DEVICE)
print("Project:", ROOT)

assert ROOT.exists(), f"Project root not found: {ROOT}"

for path in [SDDB_DIR, NSRDB_DIR, META_DIR]:
    assert path.exists(), f"Missing directory: {path}"

for path in [POSITIVE_CSV, NEGATIVE_CSV, CONTROL_CSV]:
    assert path.exists(), f"Missing index: {path}"

# ------------------------------------------------
# 2. LOAD FROZEN PAIRED INDEXES
# ------------------------------------------------

positive_index = pd.read_csv(POSITIVE_CSV)
negative_index = pd.read_csv(NEGATIVE_CSV)
control_index = pd.read_csv(CONTROL_CSV)

# Normalize identifiers consistently.
for df in [positive_index, negative_index, control_index]:
    df["record"] = df["record"].astype(str).str.replace(
        r"\.0$", "", regex=True
    )
    df["patient_id"] = df["patient_id"].astype(str).str.replace(
        r"\.0$", "", regex=True
    )

print("\nINDEX DIMENSIONS")
print("Positive:", positive_index.shape)
print("Negative:", negative_index.shape)
print("NSRDB control:", control_index.shape)

# ------------------------------------------------

# ------------------------------------------------
# 3. INDEX INTEGRITY AND ELIGIBILITY FILTERING
# ------------------------------------------------

required_columns = {
    "dataset",
    "record",
    "patient_id",
    "start_sample",
    "end_sample",
    "label",
    "paired_eligible",
    "n_channels",
    "n_channels_eligible",
}

# Preserve original candidate counts for reporting.
candidate_counts = {
    "positive": len(positive_index),
    "negative": len(negative_index),
    "control": len(control_index),
}

def parse_eligibility(series):
    """
    Robustly parse Boolean values loaded from CSV.
    Avoid astype(bool), because bool('False') is True.
    """
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    normalized = series.astype(str).str.strip().str.lower()

    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "false": False,
        "0": False,
        "no": False,
    }

    parsed = normalized.map(mapping)

    if parsed.isna().any():
        bad_values = normalized[parsed.isna()].unique().tolist()
        raise ValueError(
            f"Unrecognized paired_eligible values: {bad_values}"
        )

    return parsed.astype(bool)


# Validate columns and basic sample indexing before filtering.
for name, df in [
    ("Positive", positive_index),
    ("Negative", negative_index),
    ("NSRDB", control_index),
]:
    missing = required_columns - set(df.columns)

    assert not missing, (
        f"{name} missing columns: {missing}"
    )

    assert df["start_sample"].notna().all()
    assert df["end_sample"].notna().all()

    assert (
        df["end_sample"] > df["start_sample"]
    ).all()

    assert (
        df["n_channels"] == EXPECTED_CHANNELS
    ).all()

    assert (
        df["n_channels_eligible"] <= EXPECTED_CHANNELS
    ).all()

# Parse eligibility flags.
positive_index["paired_eligible"] = parse_eligibility(
    positive_index["paired_eligible"]
)

negative_index["paired_eligible"] = parse_eligibility(
    negative_index["paired_eligible"]
)

control_index["paired_eligible"] = parse_eligibility(
    control_index["paired_eligible"]
)

# Verify expected labels before filtering.
assert (positive_index["label"] == 1).all()
assert (negative_index["label"] == 0).all()
assert (control_index["label"] == 0).all()

# Count eligible and excluded candidates.
eligibility_report = []

for name, df in [
    ("SDDB positive", positive_index),
    ("SDDB distant negative", negative_index),
    ("NSRDB control", control_index),
]:
    eligible = int(df["paired_eligible"].sum())
    excluded = len(df) - eligible

    eligibility_report.append({
        "dataset": name,
        "candidate_windows": len(df),
        "eligible_windows": eligible,
        "excluded_windows": excluded,
    })

eligibility_report = pd.DataFrame(eligibility_report)

print("\nELIGIBILITY REPORT")
print(eligibility_report.to_string(index=False))

# Filter only in memory.
positive_index = positive_index.loc[
    positive_index["paired_eligible"]
].copy().reset_index(drop=True)

negative_index = negative_index.loc[
    negative_index["paired_eligible"]
].copy().reset_index(drop=True)

control_index = control_index.loc[
    control_index["paired_eligible"]
].copy().reset_index(drop=True)

# Confirm every retained row is eligible.
for name, df in [
    ("Positive", positive_index),
    ("Negative", negative_index),
    ("NSRDB", control_index),
]:
    assert df["paired_eligible"].all(), (
        f"{name}: ineligible row remains after filtering"
    )

# Confirm expected frozen V3 counts.
assert len(positive_index) == 394
assert len(negative_index) == 10796
assert len(control_index) == 26169

print("\nELIGIBILITY FILTERING PASSED")
print(
    f"Positive: {len(positive_index)} eligible "
    f"from {candidate_counts['positive']} candidates"
)
print(
    f"Negative: {len(negative_index)} eligible "
    f"from {candidate_counts['negative']} candidates"
)
print(
    f"NSRDB: {len(control_index)} eligible "
    f"from {candidate_counts['control']} candidates"
)


# ------------------------------------------------
# 4. WINDOW LENGTH AND INDEX CONVENTION
# ------------------------------------------------

for name, df in [
    ("SDDB positive", positive_index),
    ("SDDB negative", negative_index),
    ("NSRDB control", control_index),
]:
    lengths = (
        df["end_sample"].astype(int)
        - df["start_sample"].astype(int)
    )

    assert (lengths == WINDOW_SAMPLES).all(), (
        f"{name}: unexpected window length"
    )

print("\nWINDOW LENGTH VERIFIED:", WINDOW_SAMPLES)

# ------------------------------------------------
# 5. OUTER FOLD VALIDATION
# ------------------------------------------------

all_sddb = pd.concat(
    [positive_index, negative_index],
    ignore_index=True
)

assert "fold" in all_sddb.columns

all_sddb["fold"] = all_sddb["fold"].astype(int)

all_records = set(all_sddb["record"].unique())

expected_records = {
    record
    for records in EXPECTED_FOLDS.values()
    for record in records
}

assert all_records == expected_records, (
    f"Unexpected record assignment. "
    f"Found={all_records}, Expected={expected_records}"
)

for fold, test_records in EXPECTED_FOLDS.items():

    fold_records = set(
        all_sddb.loc[
            all_sddb["fold"] == fold,
            "record"
        ].unique()
    )

    assert fold_records == set(test_records), (
        f"Fold {fold} record mismatch"
    )

    print(
        f"Fold {fold}: {sorted(fold_records)} verified"
    )

print("\nOUTER FOLD INTEGRITY PASSED")

# ------------------------------------------------
# 6. RECORD/PATIENT MAPPING AUDIT
# ------------------------------------------------

record_patient_pairs = (
    all_sddb[["record", "patient_id"]]
    .drop_duplicates()
)

mapping_counts = (
    record_patient_pairs.groupby("record")["patient_id"]
    .nunique()
)

assert (mapping_counts == 1).all(), (
    "A record maps to multiple patient IDs"
)

patient_to_records = (
    record_patient_pairs.groupby("patient_id")["record"]
    .nunique()
)

print("\nRECORD/PATIENT MAPPING")
print("Unique records:", record_patient_pairs["record"].nunique())
print("Unique patient IDs:", record_patient_pairs["patient_id"].nunique())
print(
    "Patients associated with multiple records:",
    int((patient_to_records > 1).sum())
)

# If multiple records belong to one patient, ensure no patient
# appears in more than one outer fold.
record_fold = (
    all_sddb[["record", "fold"]]
    .drop_duplicates()
)

patient_fold = record_patient_pairs.merge(
    record_fold,
    on="record",
    validate="one_to_one"
)

patient_fold_counts = (
    patient_fold.groupby("patient_id")["fold"]
    .nunique()
)

assert (patient_fold_counts == 1).all(), (
    "Patient leakage detected across outer folds"
)

print("Patient-level outer-fold separation PASSED")

# ------------------------------------------------
# 7. ROBUST NPZ FILE DISCOVERY
# ------------------------------------------------

def record_number(record_id):
    return int(str(record_id))


def locate_npz(dataset, record_id, channel):

    dataset = str(dataset).upper()
    number = record_number(record_id)

    if dataset == "SDDB":
        base = SDDB_DIR
    elif dataset == "NSRDB":
        base = NSRDB_DIR
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    candidates = {
        base / f"{dataset}_{number}_ch{channel}.npz",
        base / f"{dataset}_{number:03d}_ch{channel}.npz",
    }

    found = {
        p.resolve()
        for p in candidates
        if p.exists()
    }

    if not found:

        pattern = re.compile(
            rf"^{re.escape(dataset)}_0*{number}_ch{channel}\.npz$",
            re.IGNORECASE
        )

        found = {
            p.resolve()
            for p in base.rglob("*.npz")
            if pattern.match(p.name)
        }

    if len(found) != 1:
        raise FileNotFoundError(
            f"Expected exactly one NPZ for "
            f"{dataset}, record {record_id}, channel {channel}; "
            f"found: {[str(p) for p in sorted(found)]}"
        )

    return Path(next(iter(found)))


# ------------------------------------------------
# 8. BUILD COMPLETE NPZ REGISTRY
# ------------------------------------------------

NPZ_PATHS = {}

for df in [positive_index, negative_index, control_index]:

    dataset_names = df["dataset"].astype(str).str.upper().unique()

    assert len(dataset_names) == 1, (
        f"Unexpected mixed dataset index: {dataset_names}"
    )

    dataset_name = dataset_names[0]

    for record_id in df["record"].unique():

        for channel in range(EXPECTED_CHANNELS):

            key = (
                dataset_name,
                str(record_id),
                channel
            )

            NPZ_PATHS[key] = locate_npz(
                dataset_name,
                record_id,
                channel
            )

assert ("NSRDB", "16265", 0) in NPZ_PATHS

print("\nNPZ PATH REGISTRY PASSED")
print("Registered files:", len(NPZ_PATHS))

# ------------------------------------------------
# 9. VALIDATE NPZ STRUCTURES
# ------------------------------------------------

required_npz_keys = {
    "signal",
    "invalid_mask",
    "source_missing_mask",
    "source_clipping_mask",
}

for key, path in NPZ_PATHS.items():

    with np.load(path, allow_pickle=False) as data:

        missing = required_npz_keys - set(data.files)

        assert not missing, (
            f"{path.name}: missing arrays {missing}"
        )

        signal = data["signal"]
        invalid_mask = data["invalid_mask"]

        assert signal.ndim == 1
        assert invalid_mask.ndim == 1

        assert len(signal) == len(invalid_mask)

        assert len(signal) >= WINDOW_SAMPLES

        valid = ~invalid_mask.astype(bool)

        assert np.isfinite(signal[valid]).all(), (
            f"Non-finite valid samples in {path.name}"
        )

print("All NPZ structures and valid samples PASSED")

# ------------------------------------------------
# 10. DATASET CLASS
# ------------------------------------------------

class ECGWindowDataset(Dataset):

    def __init__(self, dataframe, npz_paths):

        self.df = dataframe.reset_index(drop=True).copy()
        self.npz_paths = npz_paths

        self.cache = {}

        self.required_length = WINDOW_SAMPLES

    def __len__(self):
        return len(self.df)

    def load_channel(self, dataset, record_id, channel):

        key = (
            str(dataset).upper(),
            str(record_id),
            int(channel)
        )

        if key not in self.cache:

            path = self.npz_paths[key]

            with np.load(path, allow_pickle=False) as data:

                signal = data["signal"].astype(
                    np.float32,
                    copy=True
                )

                mask = data["invalid_mask"].astype(
                    bool,
                    copy=True
                )

            self.cache[key] = (signal, mask)

        return self.cache[key]

    @staticmethod
    def fill_invalid(signal, mask):

        signal = signal.copy()

        valid = ~mask

        if not valid.any():
            raise ValueError(
                "Window has no valid ECG samples"
            )

        if mask.any():

            indices = np.arange(len(signal))

            signal[mask] = np.interp(
                indices[mask],
                indices[valid],
                signal[valid]
            )

        return signal

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        dataset = str(row["dataset"]).upper()
        record_id = str(row["record"])

        start = int(row["start_sample"])
        end = int(row["end_sample"])

        assert end - start == self.required_length

        signals = []
        masks = []

        for channel in range(EXPECTED_CHANNELS):

            full_signal, full_mask = self.load_channel(
                dataset,
                record_id,
                channel
            )

            assert end <= len(full_signal), (
                f"Out-of-range window: {dataset}/{record_id}"
            )

            signal_window = full_signal[start:end].copy()
            mask_window = full_mask[start:end].copy()

            assert len(signal_window) == self.required_length

            signal_window = self.fill_invalid(
                signal_window,
                mask_window
            )

            signals.append(signal_window)
            masks.append(mask_window)

        ecg = np.stack(signals, axis=0)
        invalid_mask = np.stack(masks, axis=0)

        return {
            "ecg": torch.from_numpy(ecg),
            "mask": torch.from_numpy(invalid_mask),
            "label": torch.tensor(
                float(row["label"]),
                dtype=torch.float32
            ),
            "record": record_id,
            "patient_id": str(row["patient_id"]),
            "dataset": dataset,
            "prediction_time_sec": torch.tensor(
                float(row["prediction_time_sec"]),
                dtype=torch.float32
            ),
        }


# ------------------------------------------------
# 11. CREATE OUTER FOLD DATASETS
# ------------------------------------------------

outer_folds = {}

for fold in range(1, 6):

    test_records = EXPECTED_FOLDS[fold]

    test_patients = set(
        patient_fold.loc[
            patient_fold["fold"] == fold,
            "patient_id"
        ]
    )

    train_patients = set(
        patient_fold.loc[
            patient_fold["fold"] != fold,
            "patient_id"
        ]
    )

    assert test_patients.isdisjoint(train_patients)

    train_df = all_sddb[
        all_sddb["patient_id"].isin(train_patients)
    ].copy()

    test_df = all_sddb[
        all_sddb["patient_id"].isin(test_patients)
    ].copy()

    assert set(train_df["patient_id"]).isdisjoint(
        set(test_df["patient_id"])
    )

    assert set(test_df["record"].unique()) == set(test_records)

    outer_folds[fold] = {
        "train_df": train_df.reset_index(drop=True),
        "test_df": test_df.reset_index(drop=True),
        "train_patients": train_patients,
        "test_patients": test_patients,
    }

    print(
        f"Fold {fold}: "
        f"train={len(train_df):,} windows, "
        f"test={len(test_df):,} windows, "
        f"train_records={train_df['record'].nunique()}, "
        f"test_records={test_df['record'].nunique()}, "
        f"train_patients={len(train_patients)}, "
        f"test_patients={len(test_patients)}"
    )

# ------------------------------------------------
# 12. LABEL DISTRIBUTION VALIDATION
# ------------------------------------------------

def print_label_distribution(name, df):

    counts = (
        df["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    print(
        f"{name}: "
        f"negative={counts[0]:,}, "
        f"positive={counts[1]:,}"
    )

    return counts


print("\nOUTER FOLD CLASS DISTRIBUTIONS")

for fold, split in outer_folds.items():

    print(f"\nFold {fold}")

    train_counts = print_label_distribution(
        "Training",
        split["train_df"]
    )

    test_counts = print_label_distribution(
        "Testing",
        split["test_df"]
    )

    assert (train_counts > 0).all(), (
        f"Fold {fold}: training split lacks a class"
    )

    assert (test_counts > 0).all(), (
        f"Fold {fold}: test split lacks a class"
    )

# ------------------------------------------------
# 13. INNER RECORD/PATIENT-WISE VALIDATION SPLITS
# ------------------------------------------------

# One patient group per validation split.
# This is a split-integrity check, not model selection.

inner_splits = {}

for fold, split in outer_folds.items():

    train_df = split["train_df"].copy()

    available_patients = sorted(
        train_df["patient_id"].unique().tolist()
    )

    assert len(available_patients) >= 2

    # Deterministic patient-wise inner split.
    rng = np.random.default_rng(SEED + fold)

    shuffled = np.array(available_patients, dtype=object)
    rng.shuffle(shuffled)

    n_validation = max(
        1,
        int(np.ceil(0.20 * len(shuffled)))
    )

    validation_patients = set(
        shuffled[:n_validation].tolist()
    )

    inner_train_patients = set(
        shuffled[n_validation:].tolist()
    )

    inner_train_df = train_df[
        train_df["patient_id"].isin(inner_train_patients)
    ].copy()

    inner_val_df = train_df[
        train_df["patient_id"].isin(validation_patients)
    ].copy()

    assert inner_train_patients.isdisjoint(
        validation_patients
    )

    assert set(inner_train_df["patient_id"]).isdisjoint(
        set(inner_val_df["patient_id"])
    )

    train_counts = inner_train_df["label"].value_counts()
    val_counts = inner_val_df["label"].value_counts()

    # Validation must contain both classes.
    assert set(train_counts.index) == {0, 1}, (
        f"Fold {fold}: inner training lacks a class"
    )

    assert set(val_counts.index) == {0, 1}, (
        f"Fold {fold}: inner validation lacks a class. "
        "A different deterministic grouping strategy is required."
    )

    inner_splits[fold] = {
        "train_df": inner_train_df.reset_index(drop=True),
        "validation_df": inner_val_df.reset_index(drop=True),
        "train_patients": inner_train_patients,
        "validation_patients": validation_patients,
    }

    print(f"\nFold {fold} inner split")
    print(
        "Inner train:",
        len(inner_train_df),
        "windows;",
        len(inner_train_patients),
        "patients"
    )
    print(
        "Inner validation:",
        len(inner_val_df),
        "windows;",
        len(validation_patients),
        "patients"
    )

    print_label_distribution(
        "Inner training",
        inner_train_df
    )

    print_label_distribution(
        "Inner validation",
        inner_val_df
    )

# ------------------------------------------------
# 14. NSRDB CONTROL DATASET
# ------------------------------------------------

nsrdb_dataset = ECGWindowDataset(
    control_index,
    NPZ_PATHS
)

# ------------------------------------------------
# 15. DATA LOADERS
# ------------------------------------------------

def make_loader(dataset, shuffle=False):

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )


def smoke_test(name, dataset):

    assert len(dataset) > 0, f"{name}: empty dataset"

    loader = make_loader(
        dataset,
        shuffle=False
    )

    batch = next(iter(loader))

    ecg = batch["ecg"]
    mask = batch["mask"]
    labels = batch["label"]

    assert ecg.shape == (
        min(BATCH_SIZE, len(dataset)),
        EXPECTED_CHANNELS,
        WINDOW_SAMPLES
    )

    assert mask.shape == ecg.shape

    assert labels.ndim == 1

    assert torch.isfinite(ecg).all()

    assert mask.dtype == torch.bool

    assert set(labels.numpy().tolist()).issubset({0.0, 1.0})

    invalid_fraction = mask.float().mean().item()

    print(f"\n{name} smoke test PASSED")
    print("ECG batch shape:", tuple(ecg.shape))
    print("Mask batch shape:", tuple(mask.shape))
    print("Labels:", labels.tolist())
    print("Record IDs:", batch["record"])
    print(
        "Mean invalid-mask proportion:",
        round(invalid_fraction, 6)
    )


# ------------------------------------------------
# 16. SMOKE TEST ALL FIVE OUTER FOLDS
# ------------------------------------------------

for fold, split in outer_folds.items():

    train_dataset = ECGWindowDataset(
        split["train_df"],
        NPZ_PATHS
    )

    test_dataset = ECGWindowDataset(
        split["test_df"],
        NPZ_PATHS
    )

    smoke_test(
        f"Fold {fold} training",
        train_dataset
    )

    smoke_test(
        f"Fold {fold} testing",
        test_dataset
    )

    del train_dataset, test_dataset
    gc.collect()


# ------------------------------------------------
# 17. SMOKE TEST INNER SPLITS
# ------------------------------------------------

for fold, split in inner_splits.items():

    train_dataset = ECGWindowDataset(
        split["train_df"],
        NPZ_PATHS
    )

    validation_dataset = ECGWindowDataset(
        split["validation_df"],
        NPZ_PATHS
    )

    smoke_test(
        f"Fold {fold} inner training",
        train_dataset
    )

    smoke_test(
        f"Fold {fold} inner validation",
        validation_dataset
    )

    del train_dataset, validation_dataset
    gc.collect()


# ------------------------------------------------
# 18. NSRDB SEPARATE CONTROL SMOKE TEST
# ------------------------------------------------

smoke_test(
    "NSRDB separate controls",
    nsrdb_dataset
)

# ------------------------------------------------
# 19. FINAL SUMMARY
# ------------------------------------------------

print("\n" + "=" * 70)
print("PHASE 2 DATA LOADER VALIDATION SUMMARY")
print("=" * 70)

print("Device:", DEVICE)
print("Frozen preprocessing: V3")
print("Sampling frequency:", FS, "Hz")
print("Window duration:", WINDOW_SECONDS, "seconds")
print("Window samples:", WINDOW_SAMPLES)
print("Expected ECG channels:", EXPECTED_CHANNELS)

print("\nIndex counts")
print("Positive windows:", len(positive_index))
print("Distant-negative windows:", len(negative_index))
print("NSRDB control windows:", len(control_index))

print("\nNPZ files registered:", len(NPZ_PATHS))

print("\nOuter folds validated:", len(outer_folds))
print("Inner splits validated:", len(inner_splits))

print("\nAll five outer-fold loaders: PASSED")
print("Inner split integrity: PASSED")
print("NSRDB separate control loader: PASSED")

print("\nNO MODEL TRAINING WAS PERFORMED.")

print("=" * 70)
print("PHASE 2 STEP 1 COMPLETED")
print("=" * 70)
