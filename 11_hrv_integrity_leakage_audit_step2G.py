"""
Step 2G: HRV integrity, quality and leakage audit, with targeted checks.

Extracted verbatim from the project Colab notebook (cells 48, 55, 59, 61, 62, 63).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 48 =====================

# ================================================================
# STEP 2G — FIX STEP 2F FILE PATH
# ================================================================

from pathlib import Path
from google.colab import drive

# Mount Google Drive
drive.mount("/content/drive", force_remount=False)

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

EXPECTED_DIR = ROOT / "experiments" / "hrv_features_v1"

print("=" * 70)
print("STEP 2F FILE LOCATION DIAGNOSTIC")
print("=" * 70)

print("\nProject root exists:", ROOT.exists())
print("Expected HRV folder exists:", EXPECTED_DIR.exists())

if ROOT.exists():
    print("\nExperiments folder:")
    exp_dir = ROOT / "experiments"

    if exp_dir.exists():
        for item in sorted(exp_dir.iterdir()):
            print(" ", item.name)

# Search for the exact feature file inside project root
target = "hrv_features_all_windows.csv"

matches = list(ROOT.rglob(target)) if ROOT.exists() else []

print("\nFeature file matches:", len(matches))

for i, path in enumerate(matches, 1):
    print(f"{i}. {path}")

# Search for the other Step 2F files
other_files = [
    "hrv_extraction_quality.csv",
    "xqrs_segment_detection_log.csv",
    "hrv_processing_errors.csv"
]

print("\nOther Step 2F files:")

for filename in other_files:
    found = list(ROOT.rglob(filename)) if ROOT.exists() else []
    print(f"\n{filename}: {len(found)} match(es)")
    for p in found:
        print(" ", p)

if len(matches) == 1:
    print("\nFOUND: Step 2F feature file.")
    print("Use this folder as HRV_DIR:")
    print(matches[0].parent)

elif len(matches) == 0:
    print("\nNOT FOUND.")
    print("The feature CSV is not currently present inside the project root.")
    print("Do not rerun Step 2G yet.")

else:
    print("\nMULTIPLE COPIES FOUND.")
    print("We must identify the correct Step 2F output before proceeding.")

print("\n" + "=" * 70)

# %% ===================== notebook cell 55 =====================

# =====================================================================
# PHASE 2 — STEP 2G
# HRV INTEGRITY, QUALITY AND LEAKAGE AUDIT
# Corrected for /content/gdrive
# =====================================================================

import os
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# 1. PATHS
# ---------------------------------------------------------------------

ROOT = Path(
    "/content/gdrive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

HRV_DIR = ROOT / "experiments" / "hrv_features_v1"
OUT_DIR = ROOT / "experiments" / "hrv_integrity_audit_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_FILE = HRV_DIR / "hrv_features_all_windows.csv"
QUALITY_FILE = HRV_DIR / "hrv_extraction_quality.csv"
SEGMENT_FILE = HRV_DIR / "xqrs_segment_detection_log.csv"
ERROR_FILE = HRV_DIR / "hrv_processing_errors.csv"

EXPECTED = {
    "SDDB_positive": 793,
    "SDDB_negative": 21707,
    "NSRDB_control": 52338,
}

EXPECTED_TOTAL = sum(EXPECTED.values())
WINDOW_LENGTH = 38400

FOLD_MAP = {
    1: [30, 31, 47, 50],
    2: [33, 35, 38, 43],
    3: [32, 45, 48, 51],
    4: [34, 39, 44, 52],
    5: [36, 37, 41, 46],
}

RECORD_TO_FOLD = {
    record: fold
    for fold, records in FOLD_MAP.items()
    for record in records
}

print("=" * 75)
print("STEP 2G — HRV INTEGRITY AND LEAKAGE AUDIT")
print("=" * 75)


# ---------------------------------------------------------------------
# 2. VERIFY AND LOAD INPUT FILES — EMPTY ERROR CSV SAFE
# ---------------------------------------------------------------------

required_files = {
    "features": FEATURE_FILE,
    "quality": QUALITY_FILE,
    "segments": SEGMENT_FILE,
    "errors": ERROR_FILE,
}

for name, path in required_files.items():
    if not path.exists():
        raise FileNotFoundError(
            f"{name} file missing: {path}"
        )

def safe_read_csv(path, file_description):
    """
    Read CSV safely.
    An empty processing-error CSV is treated as zero logged errors.
    Other empty files are not silently accepted.
    """

    if path.stat().st_size == 0:

        if file_description == "errors":
            print("Processing error CSV is empty: zero logged errors.")
            return pd.DataFrame()

        raise ValueError(
            f"{file_description} CSV is empty: {path}"
        )

    try:
        return pd.read_csv(path)

    except pd.errors.EmptyDataError:

        if file_description == "errors":
            print("Processing error CSV has no columns or rows.")
            return pd.DataFrame()

        raise

df = safe_read_csv(FEATURE_FILE, "features")
quality = safe_read_csv(QUALITY_FILE, "quality")
segments = safe_read_csv(SEGMENT_FILE, "segments")
errors = safe_read_csv(ERROR_FILE, "errors")

print("\nINPUT FILES")
print("HRV feature rows:", len(df))
print("Quality rows:", len(quality))
print("XQRS segment log rows:", len(segments))
print("Processing error rows:", len(errors))

print("\nFEATURE COLUMNS")
print(df.columns.tolist())

print("\nQUALITY COLUMNS")
print(quality.columns.tolist())

print("\nSEGMENT LOG COLUMNS")
print(segments.columns.tolist())

# ---------------------------------------------------------------------
# 3. REQUIRED METADATA
# ---------------------------------------------------------------------

required_columns = [
    "dataset", "record_id", "channel",
    "start_idx", "end_idx"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing required feature columns: {missing}")

df["dataset"] = df["dataset"].astype(str).str.upper()

for col in ["record_id", "channel", "start_idx", "end_idx"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ---------------------------------------------------------------------
# 4. CLASSIFY WINDOW GROUPS
# ---------------------------------------------------------------------

def classify_group(row):

    dataset = str(row["dataset"]).upper()

    if dataset == "NSRDB":
        return "NSRDB_control"

    if dataset != "SDDB":
        return "UNKNOWN"

    wt = str(row.get("window_type", "")).lower()

    if "positive" in wt or "posit" in wt:
        return "SDDB_positive"

    if "negative" in wt or "distant" in wt:
        return "SDDB_negative"

    label = pd.to_numeric(
        pd.Series([row.get("label", np.nan)]),
        errors="coerce"
    ).iloc[0]

    if label == 1:
        return "SDDB_positive"

    if label == 0:
        return "SDDB_negative"

    return "UNKNOWN"


df["audit_group"] = df.apply(classify_group, axis=1)

group_counts = df["audit_group"].value_counts(dropna=False)

print("\nGROUP COUNTS")

for group, expected in EXPECTED.items():
    actual = int(group_counts.get(group, 0))
    print(f"{group:20s}: {actual:7,} / {expected:,}")

unknown_rows = int((df["audit_group"] == "UNKNOWN").sum())

print("UNKNOWN rows:", unknown_rows)
print("TOTAL rows:", len(df), "/", EXPECTED_TOTAL)

# Save group count audit
pd.DataFrame([
    {
        "group": group,
        "expected": expected,
        "actual": int(group_counts.get(group, 0)),
        "pass": int(group_counts.get(group, 0)) == expected
    }
    for group, expected in EXPECTED.items()
]).to_csv(OUT_DIR / "group_count_audit.csv", index=False)

# ---------------------------------------------------------------------
# 5. DUPLICATE WINDOW AUDIT
# ---------------------------------------------------------------------

key_columns = [
    "dataset", "record_id", "channel",
    "start_idx", "end_idx"
]

duplicates = df[
    df.duplicated(subset=key_columns, keep=False)
].copy()

duplicates.to_csv(
    OUT_DIR / "duplicate_windows.csv", index=False
)

print("\nDuplicate rows:", len(duplicates))

# ---------------------------------------------------------------------
# 6. WINDOW LENGTH AND BOUNDARY AUDIT
# ---------------------------------------------------------------------

df["window_length"] = df["end_idx"] - df["start_idx"]

bad_length = df[
    df["window_length"] != WINDOW_LENGTH
].copy()

bad_bounds = df[
    df[["record_id", "channel", "start_idx", "end_idx"]].isna().any(axis=1)
    | (df["start_idx"] < 0)
    | (df["end_idx"] <= df["start_idx"])
].copy()

bad_length.to_csv(
    OUT_DIR / "incorrect_window_lengths.csv", index=False
)

bad_bounds.to_csv(
    OUT_DIR / "invalid_window_bounds.csv", index=False
)

print("Incorrect window lengths:", len(bad_length))
print("Invalid boundaries:", len(bad_bounds))

# ---------------------------------------------------------------------
# 7. LABEL CONSISTENCY
# ---------------------------------------------------------------------

label_issues = pd.DataFrame()

if "label" in df.columns:

    labels = pd.to_numeric(df["label"], errors="coerce")

    positive_bad = (
        (df["audit_group"] == "SDDB_positive")
        & (labels != 1)
    )

    negative_bad = (
        (df["audit_group"] == "SDDB_negative")
        & (labels != 0)
    )

    label_issues = df[positive_bad | negative_bad].copy()

label_issues.to_csv(
    OUT_DIR / "label_consistency_issues.csv", index=False
)

print("Label inconsistencies:", len(label_issues))

# ---------------------------------------------------------------------
# 8. PATIENT AND FOLD INTEGRITY
# ---------------------------------------------------------------------

df["expected_fold"] = df["record_id"].map(RECORD_TO_FOLD)

sddb = df[df["dataset"] == "SDDB"].copy()
nsr = df[df["dataset"] == "NSRDB"].copy()

observed_records = set(
    sddb["record_id"].dropna().astype(int).unique()
)

expected_records = set(RECORD_TO_FOLD.keys())

missing_records = sorted(expected_records - observed_records)
unexpected_records = sorted(observed_records - expected_records)

patient_issues = pd.DataFrame()
patient_crossing = []

if "patient_id" in sddb.columns:

    record_patient_counts = (
        sddb.groupby("record_id")["patient_id"]
        .nunique(dropna=True)
    )

    bad_patient_records = record_patient_counts[
        record_patient_counts != 1
    ]

    patient_fold_counts = (
        sddb.dropna(subset=["patient_id"])
        .groupby("patient_id")["expected_fold"]
        .nunique()
    )

    patient_crossing = patient_fold_counts[
        patient_fold_counts > 1
    ].index.tolist()

    patient_issues = sddb[
        sddb["record_id"].isin(bad_patient_records.index)
        | sddb["patient_id"].isin(patient_crossing)
    ].copy()

else:
    print("WARNING: patient_id column absent; patient-level check incomplete.")

patient_issues.to_csv(
    OUT_DIR / "patient_fold_issues.csv", index=False
)

nsr_fold_rows = (
    int(nsr["fold"].notna().sum())
    if "fold" in nsr.columns else 0
)

print("\nFOLD INTEGRITY")
print("Missing SDDB records:", missing_records)
print("Unexpected SDDB records:", unexpected_records)
print("Patients crossing folds:", len(patient_crossing))
print("Patient mapping issue rows:", len(patient_issues))
print("NSRDB rows assigned to SDDB fold:", nsr_fold_rows)

# ---------------------------------------------------------------------
# 9. SIGNAL QUALITY AUDIT
# ---------------------------------------------------------------------

quality_candidates = [
    "valid_signal_fraction",
    "valid_fraction",
    "valid_signal_pct",
    "valid_pct"
]

valid_col = next(
    (c for c in quality_candidates if c in df.columns),
    None
)

signal_quality_issues = pd.DataFrame()

if valid_col:

    valid_values = pd.to_numeric(df[valid_col], errors="coerce")

    if valid_values.dropna().median() > 1:
        valid_values = valid_values / 100.0

    signal_quality_issues = df[
        valid_values.isna()
        | (valid_values < 0.99 - 1e-9)
    ].copy()

    print("\nSignal quality field:", valid_col)
    print("Signal quality failures:", len(signal_quality_issues))

else:
    print("\nNo recognized valid-signal fraction in feature CSV.")
    print("Inspect the separate quality CSV below.")

signal_quality_issues.to_csv(
    OUT_DIR / "signal_quality_issues.csv", index=False
)

# Save quality file summary without assuming its schema.
quality.to_csv(
    OUT_DIR / "quality_file_snapshot.csv", index=False
)

# ---------------------------------------------------------------------
# 10. FEATURE MISSINGNESS
# ---------------------------------------------------------------------

metadata_columns = {
    "dataset", "record_id", "channel",
    "start_idx", "end_idx", "window_length",
    "window_type", "label", "patient_id",
    "fold", "expected_fold", "audit_group",
    "validation_role", "lead_time_min",
    "prediction_time_sec", "vf_onset_time_sec",
    "window_group"
}

numeric_features = [
    c for c in df.columns
    if c not in metadata_columns
    and pd.api.types.is_numeric_dtype(df[c])
]

missingness = pd.DataFrame([
    {
        "feature": c,
        "missing_count": int(df[c].isna().sum()),
        "missing_percent": float(df[c].isna().mean() * 100),
        "unique_values": int(df[c].nunique(dropna=True))
    }
    for c in numeric_features
]).sort_values("missing_percent", ascending=False)

missingness.to_csv(
    OUT_DIR / "feature_missingness.csv", index=False
)

print("\nNumeric candidate features:", len(numeric_features))
print("Features containing missing values:",
      int((missingness["missing_count"] > 0).sum()))

# ---------------------------------------------------------------------
# 11. RR INTERVAL COUNT AUDIT
# ---------------------------------------------------------------------

rr_candidates = [
    c for c in df.columns
    if (
        "rr" in c.lower()
        and any(term in c.lower() for term in [
            "count", "num", "interval", "n_rr"
        ])
    )
]

print("\nPossible RR count columns:", rr_candidates)

rr_count_col = None

for c in rr_candidates:
    if pd.api.types.is_numeric_dtype(df[c]):
        rr_count_col = c
        break

rr_summary = pd.DataFrame()
rr_by_record = pd.DataFrame()
nsr_rr_lt2 = None

if rr_count_col:

    df[rr_count_col] = pd.to_numeric(
        df[rr_count_col], errors="coerce"
    )

    df["rr_lt_2"] = df[rr_count_col] < 2
    df["rr_missing"] = df[rr_count_col].isna()

    rr_summary = (
        df.groupby("audit_group", dropna=False)
        .agg(
            windows=(rr_count_col, "size"),
            rr_lt_2=("rr_lt_2", "sum"),
            rr_missing=("rr_missing", "sum"),
            median_rr=(rr_count_col, "median"),
            min_rr=(rr_count_col, "min"),
            max_rr=(rr_count_col, "max")
        )
        .reset_index()
    )

    rr_by_record = (
        df.groupby(
            ["audit_group", "dataset", "record_id", "channel"],
            dropna=False
        )
        .agg(
            windows=(rr_count_col, "size"),
            rr_lt_2=("rr_lt_2", "sum"),
            rr_missing=("rr_missing", "sum"),
            median_rr=(rr_count_col, "median"),
            min_rr=(rr_count_col, "min"),
            max_rr=(rr_count_col, "max")
        )
        .reset_index()
    )

    nsr_rr_lt2 = int(
        df.loc[
            df["audit_group"] == "NSRDB_control",
            "rr_lt_2"
        ].sum()
    )

    rr_summary.to_csv(
        OUT_DIR / "rr_quality_by_group.csv", index=False
    )

    rr_by_record.to_csv(
        OUT_DIR / "rr_quality_by_record_channel.csv", index=False
    )

    print("\nRR QUALITY BY GROUP")
    print(rr_summary.to_string(index=False))

else:
    print("RR interval count field not automatically identified.")
    print("Feature column names must be reviewed before interpreting RR quality.")

# ---------------------------------------------------------------------
# 12. SPECIAL SDDB RECORDS
# ---------------------------------------------------------------------

special_records = [35, 37, 41, 45, 52]

special = sddb[
    sddb["record_id"].isin(special_records)
].copy()

special_summary = (
    special.groupby(["record_id", "channel"], dropna=False)
    .size()
    .reset_index(name="window_count")
)

if rr_count_col:

    special_rr = (
        special.groupby(["record_id", "channel"])
        .agg(
            median_rr=(rr_count_col, "median"),
            rr_lt_2=(rr_count_col, lambda x: int((x < 2).sum()))
        )
        .reset_index()
    )

    special_summary = special_summary.merge(
        special_rr,
        on=["record_id", "channel"],
        how="left"
    )

special_summary.to_csv(
    OUT_DIR / "special_sddb_record_review.csv", index=False
)

# ---------------------------------------------------------------------
# 13. XQRS SEGMENT LOG
# ---------------------------------------------------------------------

print("\nXQRS SEGMENT LOG INSPECTION")

status_candidates = [
    c for c in segments.columns
    if any(term in c.lower() for term in [
        "status", "result", "error", "reason"
    ])
]

peak_candidates = [
    c for c in segments.columns
    if "peak" in c.lower()
]

length_candidates = [
    c for c in segments.columns
    if "length" in c.lower() or "duration" in c.lower()
]

print("Status fields:", status_candidates)
print("Peak-related fields:", peak_candidates)
print("Length/duration fields:", length_candidates)

for col in status_candidates:
    print(f"\nDistribution for {col}:")
    print(
        segments[col]
        .fillna("MISSING")
        .astype(str)
        .value_counts()
        .to_string()
    )

segments.to_csv(
    OUT_DIR / "xqrs_segment_log_snapshot.csv", index=False
)

# ---------------------------------------------------------------------
# 14. PROCESSING ERRORS
# ---------------------------------------------------------------------

print("\nProcessing error rows:", len(errors))

errors.to_csv(
    OUT_DIR / "processing_errors_review.csv", index=False
)

# ---------------------------------------------------------------------
# 15. AUDIT CHECKLIST
# ---------------------------------------------------------------------

checks = {
    "expected_total_rows": len(df) == EXPECTED_TOTAL,
    "expected_group_counts": all(
        int(group_counts.get(g, 0)) == n
        for g, n in EXPECTED.items()
    ) and unknown_rows == 0,
    "no_duplicate_windows": len(duplicates) == 0,
    "correct_window_lengths": len(bad_length) == 0,
    "valid_window_boundaries": len(bad_bounds) == 0,
    "label_consistency": len(label_issues) == 0,
    "all_expected_sddb_records_present": (
        len(missing_records) == 0 and len(unexpected_records) == 0
    ),
    "patient_fold_integrity": (
        "patient_id" in sddb.columns
        and len(patient_issues) == 0
    ),
    "nsrdb_separate_from_sddb_folds": nsr_fold_rows == 0,
    "no_step2f_processing_errors": len(errors) == 0,
}

if valid_col:
    checks["signal_quality_threshold"] = (
        len(signal_quality_issues) == 0
    )
else:
    checks["signal_quality_threshold"] = False

# Deliberately pending until RR anomaly is explained.
checks["nsrdb_rr_anomaly_resolved"] = False
checks["model_training_authorized"] = False

# ---------------------------------------------------------------------
# 16. SAVE REPORT
# ---------------------------------------------------------------------

report = {
    "step": "2G",
    "feature_rows": int(len(df)),
    "expected_feature_rows": EXPECTED_TOTAL,
    "group_counts": {
        g: int(group_counts.get(g, 0))
        for g in EXPECTED
    },
    "unknown_rows": unknown_rows,
    "duplicate_rows": int(len(duplicates)),
    "incorrect_window_lengths": int(len(bad_length)),
    "invalid_window_boundaries": int(len(bad_bounds)),
    "label_issues": int(len(label_issues)),
    "patient_fold_issue_rows": int(len(patient_issues)),
    "missing_sddb_records": missing_records,
    "unexpected_sddb_records": unexpected_records,
    "nsrdb_rows_with_fold": nsr_fold_rows,
    "signal_quality_issue_rows": int(len(signal_quality_issues)),
    "processing_error_rows": int(len(errors)),
    "rr_count_column": rr_count_col,
    "nsrdb_rr_lt_2": nsr_rr_lt2,
    "checks": checks,
    "model_training_authorized": False
}

with open(OUT_DIR / "step2G_audit_summary.json", "w") as f:
    json.dump(report, f, indent=4, default=str)

pd.DataFrame([
    {"check": k, "pass": v}
    for k, v in checks.items()
]).to_csv(
    OUT_DIR / "step2G_checklist.csv", index=False
)

# ---------------------------------------------------------------------
# 17. FINAL REPORT
# ---------------------------------------------------------------------

print("\n" + "=" * 75)
print("STEP 2G — FINAL AUDIT CHECKLIST")
print("=" * 75)

for name, result in checks.items():
    print(f"{name:43s}: {result}")

print("\nNSRDB windows with fewer than 2 RR intervals:", nsr_rr_lt2)

print("\nOUTPUT DIRECTORY:")
print(OUT_DIR)

print("\nGENERATED FILES:")
for path in sorted(OUT_DIR.glob("*")):
    print(" -", path.name)

print("\nDECISION:")
print("This is an integrity audit, not model training.")
print("HRV approval remains pending investigation of the NSRDB RR anomaly.")
print("=" * 75)

# %% ===================== notebook cell 59 =====================
# ================================================================
# STEP 2G-1 — TARGETED NSRDB RR-INTERVAL ANOMALY DIAGNOSIS
# READ-ONLY: DOES NOT MODIFY ANY RESEARCH ARTIFACT
# ================================================================

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(
    "/content/drive_recovery/MyDrive/"
    "UATF_VF_Prediction_Thesis_Part_II"
)

HRV_DIR = ROOT / "experiments" / "hrv_features_v1"
META_DIR = ROOT / "metadata_v3"

FEATURE_FILE = HRV_DIR / "hrv_features_all_windows.csv"
QUALITY_FILE = HRV_DIR / "hrv_extraction_quality.csv"
SEGMENT_FILE = HRV_DIR / "xqrs_segment_detection_log.csv"
INDEX_FILES = {
    "SDDB_positive": META_DIR / "SDDB_positive_window_index_v3.csv",
    "SDDB_negative": META_DIR / "SDDB_distant_negative_window_index_v3.csv",
    "NSRDB_control": META_DIR / "NSRDB_control_window_index_v3.csv",
}

for p in [FEATURE_FILE, QUALITY_FILE, SEGMENT_FILE, *INDEX_FILES.values()]:
    print(("FOUND  " if p.exists() else "MISSING"), p)

assert FEATURE_FILE.exists(), "HRV feature file missing."
assert SEGMENT_FILE.exists(), "XQRS segment log missing."

features = pd.read_csv(FEATURE_FILE)
segments = pd.read_csv(SEGMENT_FILE)
quality = pd.read_csv(QUALITY_FILE) if QUALITY_FILE.exists() else None

print("\nFEATURE SHAPE:", features.shape)
print("SEGMENT SHAPE:", segments.shape)
print("\nFEATURE COLUMNS:\n", features.columns.tolist())
print("\nSEGMENT COLUMNS:\n", segments.columns.tolist())

# ------------------------------------------------
# 1. Identify deficient NSRDB windows
# ------------------------------------------------
ns = features[
    (features["dataset"].astype(str).str.upper() == "NSRDB") &
    (pd.to_numeric(features["n_rr"], errors="coerce") < 2)
].copy()

print("\n" + "=" * 75)
print("NSRDB WINDOWS WITH n_rr < 2")
print("=" * 75)
print("Total deficient:", len(ns))
print("\nDeficiency distribution:")
print(ns["channel"].value_counts(dropna=False))

diagnostic_cols = [
    c for c in [
        "dataset", "record_id", "channel", "start_idx", "end_idx",
        "n_rr", "mean_rr", "median_rr", "hr_bpm", "rr_coverage_fraction",
        "valid_signal_fraction", "xqrs_total_record_peaks", "window_status"
    ] if c in ns.columns
]

print("\nFirst 30 deficient windows:")
print(ns[diagnostic_cols].head(30).to_string(index=False))

# ------------------------------------------------
# 2. Compare deficient windows with segment log
# ------------------------------------------------
print("\n" + "=" * 75)
print("XQRS SEGMENT STATUS")
print("=" * 75)

print(segments.groupby(
    ["dataset", "status"], dropna=False
).size().to_string())

ns_seg = segments[
    segments["dataset"].astype(str).str.upper() == "NSRDB"
].copy()

print("\nNSRDB segment count:", len(ns_seg))
print("\nNSRDB segment status:")
print(ns_seg["status"].value_counts(dropna=False).to_string())

print("\nNSRDB segment length summary:")
print(
    ns_seg.groupby("status")["n_samples"]
    .describe()
    .round(2)
    .to_string()
)

print("\nNSRDB segment peak-count summary:")
print(
    ns_seg.groupby("status")["n_peaks"]
    .describe()
    .round(2)
    .to_string()
)

# ------------------------------------------------
# 3. Inspect deficient windows against their
#    record/channel segment boundaries
# ------------------------------------------------
required = {"record_id", "channel", "start_idx", "end_idx"}
if required.issubset(ns.columns) and required.issubset(ns_seg.columns):

    examples = ns.head(15)
    rows = []

    for _, w in examples.iterrows():
        matching = ns_seg[
            (ns_seg["record_id"].astype(str) == str(w["record_id"])) &
            (ns_seg["channel"].astype(str) == str(w["channel"])) &
            (pd.to_numeric(ns_seg["end_idx"], errors="coerce") >
             float(w["start_idx"])) &
            (pd.to_numeric(ns_seg["start_idx"], errors="coerce") <
             float(w["end_idx"]))
        ]

        rows.append({
            "record_id": w["record_id"],
            "channel": w["channel"],
            "window_start": w["start_idx"],
            "window_end": w["end_idx"],
            "n_rr": w["n_rr"],
            "rr_coverage": w.get("rr_coverage_fraction", np.nan),
            "xqrs_record_peaks": w.get("xqrs_total_record_peaks", np.nan),
            "overlapping_segments": len(matching),
            "overlap_statuses": ",".join(
                matching["status"].astype(str).tolist()
            ),
            "overlap_segment_peaks": ",".join(
                matching["n_peaks"].astype(str).tolist()
            ),
        })

    print("\n" + "=" * 75)
    print("WINDOW-TO-SEGMENT OVERLAP — FIRST 15 DEFICIENT WINDOWS")
    print("=" * 75)
    print(pd.DataFrame(rows).to_string(index=False))
else:
    print("\nCould not perform overlap analysis: required columns absent.")

# ------------------------------------------------
# 4. Compare deficient vs non-deficient NSRDB rows
# ------------------------------------------------
print("\n" + "=" * 75)
print("DEFICIENT VS NON-DEFICIENT NSRDB WINDOWS")
print("=" * 75)

ns_all = features[
    features["dataset"].astype(str).str.upper() == "NSRDB"
].copy()

ns_all["rr_deficient"] = (
    pd.to_numeric(ns_all["n_rr"], errors="coerce") < 2
)

for col in [
    "n_rr", "rr_coverage_fraction", "valid_signal_fraction",
    "xqrs_total_record_peaks"
]:
    if col in ns_all.columns:
        print(f"\n{col}:")
        print(
            ns_all.groupby("rr_deficient")[col]
            .agg(["count", "median", "mean", "min", "max"])
            .round(5)
            .to_string()
        )

# ------------------------------------------------
# 5. Check whether deficient windows cluster by record
# ------------------------------------------------
print("\n" + "=" * 75)
print("DEFICIENCY BY RECORD AND CHANNEL")
print("=" * 75)

if len(ns):
    print(
        ns.groupby(["record_id", "channel"])
        .size()
        .rename("deficient_windows")
        .sort_values(ascending=False)
        .head(40)
        .to_string()
    )

# ------------------------------------------------
# 6. Show relevant extraction quality fields
# ------------------------------------------------
if quality is not None:
    print("\n" + "=" * 75)
    print("QUALITY FILE — NSRDB DEFICIENT-WINDOW EXAMPLES")
    print("=" * 75)
    print("Quality columns:", quality.columns.tolist())

    join_keys = [
        c for c in ["dataset", "record_id", "channel", "start_idx", "end_idx"]
        if c in quality.columns and c in ns.columns
    ]

    if join_keys:
        merged = ns.merge(
            quality, on=join_keys, how="left",
            suffixes=("_feature", "_quality")
        )
        print(merged.head(15).to_string(index=False))
    else:
        print("No common window keys available for quality join.")

print("\n" + "=" * 75)
print("DIAGNOSTIC COMPLETE — NO FILES MODIFIED")
print("=" * 75)

# %% ===================== notebook cell 61 =====================
# ================================================================
# STEP 2G-2 — INDEPENDENT WINDOW-LEVEL XQRS REPRODUCTION
# READ-ONLY: NO ARTIFACTS MODIFIED
# ================================================================

from pathlib import Path
import numpy as np
import pandas as pd
import wfdb
import warnings

ROOT = Path(
    "/content/drive_recovery/MyDrive/"
    "UATF_VF_Prediction_Thesis_Part_II"
)

FEATURE_FILE = (
    ROOT / "experiments/hrv_features_v1/hrv_features_all_windows.csv"
)
NPZ_DIR = ROOT / "preprocessed_v3/NSRDB_128Hz"

FS = 128
EXPECTED_SAMPLES = 5 * 60 * FS

features = pd.read_csv(FEATURE_FILE)
ns = features[features["dataset"].astype(str).str.upper() == "NSRDB"].copy()
ns["n_rr"] = pd.to_numeric(ns["n_rr"], errors="coerce")
ns["start_idx"] = pd.to_numeric(ns["start_idx"], errors="coerce")

# Select a deficient window and nearest valid window
# from the same record/channel.
bad = ns[ns["n_rr"] < 2].iloc[0]

same = ns[
    (ns["record_id"].astype(str) == str(bad["record_id"])) &
    (ns["channel"].astype(str) == str(bad["channel"])) &
    (ns["n_rr"] >= 2)
].copy()

assert len(same) > 0, "No valid comparison window in the same record/channel."

same["distance"] = (same["start_idx"] - bad["start_idx"]).abs()
good = same.sort_values("distance").iloc[0]

print("DEFICIENT WINDOW:")
print(bad[["record_id", "channel", "start_idx", "end_idx", "n_rr"]])
print("\nNEAREST VALID WINDOW:")
print(good[["record_id", "channel", "start_idx", "end_idx", "n_rr"]])

record_id = str(bad["record_id"])
channel = int(bad["channel"])

# Locate the exact saved NPZ.
npz_name = f"NSRDB_{record_id}_ch{channel}.npz"
matches = list(NPZ_DIR.rglob(npz_name)) if NPZ_DIR.exists() else []

if not matches:
    matches = list(ROOT.rglob(npz_name))

assert len(matches) == 1, (
    f"Expected exactly one {npz_name}; found: {matches}"
)

npz_path = matches[0]
print("\nNPZ:", npz_path)

with np.load(npz_path, allow_pickle=False) as z:
    print("NPZ keys:", z.files)

    signal = np.asarray(z["signal"]).squeeze()
    invalid_mask = np.asarray(z["invalid_mask"]).squeeze().astype(bool)

print("Signal shape:", signal.shape)
print("Invalid mask shape:", invalid_mask.shape)
assert signal.ndim == 1
assert signal.shape == invalid_mask.shape

def inspect_window(row, label):
    start = int(row["start_idx"])
    end = int(row["end_idx"])

    print("\n" + "=" * 65)
    print(label)
    print("=" * 65)
    print("Bounds:", start, end)
    print("Samples:", end - start)
    print("Stored HRV n_rr:", row["n_rr"])

    assert end - start == EXPECTED_SAMPLES
    assert end <= len(signal)

    x = signal[start:end].astype(np.float64)
    mask = invalid_mask[start:end]

    print("Invalid samples:", int(mask.sum()))
    print("Finite samples:", int(np.isfinite(x).sum()))
    print("Signal min/max:", float(np.nanmin(x)), float(np.nanmax(x)))
    print("Signal SD:", float(np.nanstd(x)))

    # Do not silently replace invalid samples.
    if mask.any() or not np.isfinite(x).all():
        print("Cannot run clean-window test: invalid/non-finite samples.")
        return

    # Independent XQRS run on this five-minute signal.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detector = wfdb.processing.XQRS(sig=x, fs=FS)
        detector.detect(learn=True, verbose=False)

    peaks = np.asarray(detector.qrs_inds, dtype=np.int64)
    peaks.sort()

    rr_samples = np.diff(peaks)
    rr_ms = rr_samples * 1000.0 / FS

    print("Independent XQRS peaks:", len(peaks))
    print("Independent RR intervals:", len(rr_ms))

    if len(rr_ms):
        print("RR median (ms):", round(float(np.median(rr_ms)), 3))
        print("RR min/max (ms):",
              round(float(rr_ms.min()), 3),
              round(float(rr_ms.max()), 3))

    print("First 10 peak positions:", peaks[:10].tolist())
    print("Last 10 peak positions:", peaks[-10:].tolist())

inspect_window(bad, "DEFICIENT WINDOW — INDEPENDENT XQRS")
inspect_window(good, "NEAREST VALID WINDOW — INDEPENDENT XQRS")

print("\nTEST COMPLETE — NO FILES MODIFIED")

# %% ===================== notebook cell 62 =====================
# ================================================================
# STEP 2G-2 — CORRECTED INDEPENDENT XQRS TEST
# ================================================================

import numpy as np
import pandas as pd
import warnings

from wfdb.processing import XQRS

FS = 128

def inspect_window(row, label):
    start = int(row["start_idx"])
    end = int(row["end_idx"])

    x = signal[start:end].astype(np.float64)
    invalid = invalid_mask[start:end]

    print("\n" + "=" * 65)
    print(label)
    print("=" * 65)
    print("Bounds:", start, end)
    print("Stored n_rr:", row["n_rr"])
    print("Invalid samples:", int(invalid.sum()))
    print("Signal SD:", round(float(np.std(x)), 8))
    print("Signal range:", float(np.min(x)), float(np.max(x)))

    if invalid.any() or not np.isfinite(x).all():
        print("Skipped: invalid or non-finite signal.")
        return

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            detector = XQRS(sig=x, fs=FS)
            detector.detect(learn=True, verbose=False)

        peaks = np.asarray(detector.qrs_inds, dtype=np.int64)
        peaks.sort()

        rr = np.diff(peaks) * (1000.0 / FS)

        print("Independent XQRS peaks:", len(peaks))
        print("Independent RR intervals:", len(rr))

        if len(rr):
            print("Median RR (ms):", round(float(np.median(rr)), 2))
            print("Mean HR (bpm):", round(float(60000 / np.mean(rr)), 2))
            print("RR range (ms):",
                  round(float(np.min(rr)), 2),
                  round(float(np.max(rr)), 2))

    except Exception as e:
        print("XQRS ERROR:", repr(e))


inspect_window(bad, "DEFICIENT WINDOW")
inspect_window(good, "NEAREST VALID WINDOW")

print("\nINDEPENDENT TEST FINISHED")

# %% ===================== notebook cell 63 =====================
# ================================================================
# STEP 2G-3 — REPRODUCE FULL-RECORD XQRS AND CHECK WINDOW INDICES
# ================================================================

import numpy as np
import pandas as pd
from pathlib import Path
from wfdb.processing import XQRS
import warnings

ROOT = Path(
    "/content/drive_recovery/MyDrive/"
    "UATF_VF_Prediction_Thesis_Part_II"
)

FS = 128
RID = "16265"
CH = 0

npz_path = (
    ROOT / "preprocessed_v3/NSRDB_128Hz"
    / f"NSRDB_{RID}_ch{CH}.npz"
)
segment_file = (
    ROOT / "experiments/hrv_features_v1"
    / "xqrs_segment_detection_log.csv"
)
feature_file = (
    ROOT / "experiments/hrv_features_v1"
    / "hrv_features_all_windows.csv"
)

with np.load(npz_path, allow_pickle=False) as z:
    sig = np.asarray(z["signal"]).squeeze().astype(np.float64)
    invalid = np.asarray(z["invalid_mask"]).squeeze().astype(bool)

seglog = pd.read_csv(segment_file)
feat = pd.read_csv(feature_file)

seg = seglog[
    (seglog["dataset"] == "NSRDB") &
    (seglog["record_id"].astype(str) == RID) &
    (seglog["channel"].astype(int) == CH) &
    (seglog["status"] == "OK")
]

assert len(seg) == 1, f"Expected one valid segment; found {len(seg)}"

s0 = int(seg.iloc[0]["start_idx"])
s1 = int(seg.iloc[0]["end_idx"])
logged_peaks = int(seg.iloc[0]["n_peaks"])

print("Segment bounds:", s0, s1)
print("Segment samples:", s1 - s0)
print("Logged full-segment peaks:", logged_peaks)

x = sig[s0:s1]
m = invalid[s0:s1]

assert len(x) == s1 - s0
assert not m.any(), "Segment contains invalid samples."
assert np.isfinite(x).all()

print("\nRunning XQRS on the complete valid segment...")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    detector = XQRS(sig=x, fs=FS)
    detector.detect(learn=True, verbose=False)

peaks_abs = np.asarray(detector.qrs_inds, dtype=np.int64) + s0
peaks_abs.sort()

print("Reproduced full-segment peaks:", len(peaks_abs))
print("Difference from segment log:", len(peaks_abs) - logged_peaks)

# Select exact two windows used in Step 2G-2.
rows = feat[
    (feat["dataset"] == "NSRDB") &
    (feat["record_id"].astype(str) == RID) &
    (feat["channel"].astype(int) == CH) &
    (feat["start_idx"].isin([10252800, 10245120]))
].sort_values("start_idx")

print("\nFULL-RECORD PEAK COUNTS INSIDE WINDOWS")
for _, r in rows.iterrows():
    a, b = int(r["start_idx"]), int(r["end_idx"])
    p = peaks_abs[(peaks_abs >= a) & (peaks_abs < b)]
    rr_inside = np.diff(p)

    print({
        "start": a,
        "end": b,
        "stored_n_rr": int(r["n_rr"]),
        "full_record_peak_count": len(p),
        "full_record_rr_count": len(rr_inside),
        "first_peaks": p[:5].tolist(),
        "last_peaks": p[-5:].tolist()
    })

# Inspect amplitude in 60-second bins across each window.
print("\n60-SECOND SIGNAL AMPLITUDE PROFILE")
for _, r in rows.iterrows():
    a, b = int(r["start_idx"]), int(r["end_idx"])
    print(f"\nWindow start: {a}")
    for j in range(5):
        lo = a + j * 60 * FS
        hi = min(lo + 60 * FS, b)
        chunk = sig[lo:hi]
        print({
            "minute": j + 1,
            "SD_mV": round(float(np.std(chunk)), 6),
            "min_mV": round(float(np.min(chunk)), 6),
            "max_mV": round(float(np.max(chunk)), 6)
        })

print("\nSTEP 2G-3 COMPLETE — NO FILES MODIFIED")
