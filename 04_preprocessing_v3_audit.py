"""
Read-only quality and integrity audit of preprocessing V3.

Extracted verbatim from the project Colab notebook (cells 29, 30).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 29 =====================

# ================================================================
# UATF-VF PREPROCESSING V3 — FINAL QUALITY & INTEGRITY AUDIT
# Read-only audit: does NOT modify processed signals or window indexes
# ================================================================

from pathlib import Path
import numpy as np
import pandas as pd
import re
import json
from collections import Counter

ROOT = Path("/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II")
META = ROOT / "metadata_v3"
SDDB_DIR = ROOT / "preprocessed_v3" / "SDDB_128Hz"
NSRDB_DIR = ROOT / "preprocessed_v3" / "NSRDB_128Hz"
AUDIT_DIR = META / "final_integrity_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

FS = 128
WINDOW_SAMPLES = 5 * 60 * FS
MAX_INVALID_PERCENT = 1.0
MAX_CLIPPING_PERCENT = 1.0
EXPECTED_CHANNELS = {0, 1}

FILES = {
    "positive": META / "SDDB_positive_window_index_v3.csv",
    "negative": META / "SDDB_distant_negative_window_index_v3.csv",
    "control": META / "NSRDB_control_window_index_v3.csv",
    "positive_paired": META / "SDDB_positive_paired_index_v3.csv",
    "negative_paired": META / "SDDB_distant_negative_paired_index_v3.csv",
    "control_paired": META / "NSRDB_control_paired_index_v3.csv",
}

for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(f"Required V3 file missing: {path}")

# -------------------- Helpers --------------------

def norm_col(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())

def find_col(df, candidates, required=True):
    lookup = {norm_col(c): c for c in df.columns}
    for candidate in candidates:
        key = norm_col(candidate)
        if key in lookup:
            return lookup[key]
    if required:
        raise KeyError(
            f"Could not find any of {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
    return None

def norm_record(x):
    s = str(x).strip()
    s = re.sub(r"(?i)^SDDB[_-]?", "", s)
    s = re.sub(r"(?i)^NSRDB[_-]?", "", s)
    try:
        return str(int(float(s)))
    except Exception:
        return s

def norm_channel(x):
    return int(float(x))

def as_bool(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    s = str(x).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Unrecognized Boolean value: {x!r}")

def load_index(path):
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Index is empty: {path}")
    return df

def get_npz_path(dataset, record, channel):
    folder = SDDB_DIR if dataset == "SDDB" else NSRDB_DIR
    record = norm_record(record)
    candidates = [
        folder / f"{dataset}_{record}_ch{channel}.npz",
        folder / f"{dataset}_{int(record):02d}_ch{channel}.npz"
            if record.isdigit() else folder / f"{dataset}_{record}_ch{channel}.npz",
    ]
    for p in candidates:
        if p.exists():
            return p

    # Fallback discovery, still constrained to the correct dataset/channel.
    matches = list(folder.glob(f"{dataset}_*_ch{channel}.npz"))
    for p in matches:
        match = re.search(rf"{dataset}_(.+)_ch{channel}\.npz$", p.name)
        if match and norm_record(match.group(1)) == record:
            return p

    raise FileNotFoundError(
        f"No processed file for {dataset}, record={record}, channel={channel}"
    )

def percent(x):
    return 100.0 * float(np.mean(x)) if len(x) else 0.0

# -------------------- Load indexes --------------------

positive = load_index(FILES["positive"])
negative = load_index(FILES["negative"])
control = load_index(FILES["control"])

# Standardize important fields without changing original data.
def standardize_index(df, dataset):
    out = df.copy()

    c_record = find_col(out, ["record", "record_id"])
    c_channel = find_col(out, ["channel", "channel_id"])
    c_start = find_col(out, ["start_sample", "window_start_sample", "start_idx"])
    c_end = find_col(out, ["end_sample", "window_end_sample", "end_idx"])
    c_invalid = find_col(out, ["invalid_percent", "invalid_pct", "invalid_percentage"])
    c_clip = find_col(
        out,
        ["known_clipping_percent", "clipping_percent", "known_clip_percent"],
        required=False
    )
    c_eligible = find_col(out, ["quality_eligible", "eligible", "is_eligible"])

    out["_record"] = out[c_record].map(norm_record)
    out["_channel"] = out[c_channel].map(norm_channel)
    out["_start"] = pd.to_numeric(out[c_start], errors="raise").astype(int)
    out["_end"] = pd.to_numeric(out[c_end], errors="raise").astype(int)
    out["_invalid_pct_reported"] = pd.to_numeric(out[c_invalid], errors="raise")
    out["_clip_pct_reported"] = (
        pd.to_numeric(out[c_clip], errors="coerce")
        if c_clip else np.nan
    )
    out["_eligible"] = out[c_eligible].map(as_bool)
    out["_dataset"] = dataset

    if "fold" in out.columns:
        out["_fold"] = pd.to_numeric(out["fold"], errors="coerce")
    else:
        out["_fold"] = np.nan

    return out

positive = standardize_index(positive, "SDDB")
negative = standardize_index(negative, "SDDB")
control = standardize_index(control, "NSRDB")

all_sddb = pd.concat([positive, negative], ignore_index=True)
all_indexes = pd.concat([positive, negative, control], ignore_index=True)

# -------------------- 1. Window-index structural checks --------------------

print("=" * 68)
print("1. WINDOW INDEX STRUCTURE")
print("=" * 68)

structural = []
for name, df in [
    ("positive", positive),
    ("distant_negative", negative),
    ("NSRDB_control", control),
]:
    bad_length = int(((df["_end"] - df["_start"]) != WINDOW_SAMPLES).sum())
    bad_bounds = int(((df["_start"] < 0) | (df["_end"] <= df["_start"])).sum())
    bad_channel = int((~df["_channel"].isin(EXPECTED_CHANNELS)).sum())

    structural.append({
        "index": name,
        "rows": len(df),
        "bad_window_length": bad_length,
        "bad_sample_bounds": bad_bounds,
        "unexpected_channel": bad_channel,
        "eligible": int(df["_eligible"].sum()),
        "ineligible": int((~df["_eligible"]).sum())
    })

structural_df = pd.DataFrame(structural)
print(structural_df.to_string(index=False))

if structural_df[["bad_window_length", "bad_sample_bounds",
                  "unexpected_channel"]].to_numpy().sum() > 0:
    raise AssertionError("Window-index structural validation failed.")

# -------------------- 2. Exclusion-reason analysis --------------------

print("\n" + "=" * 68)
print("2. QUALITY EXCLUSION REASONS")
print("=" * 68)

def classify_reason(row):
    reasons = []
    if row["_invalid_pct_reported"] > MAX_INVALID_PERCENT:
        reasons.append("invalid_signal_above_threshold")
    if pd.notna(row["_clip_pct_reported"]) and \
       row["_clip_pct_reported"] > MAX_CLIPPING_PERCENT:
        reasons.append("known_clipping_above_threshold")
    if not reasons:
        reasons.append("other_or_combined_quality_rule")
    return ";".join(reasons)

excluded = all_indexes.loc[~all_indexes["_eligible"]].copy()
excluded["audit_exclusion_reason"] = excluded.apply(classify_reason, axis=1)

reason_counts = (
    excluded.groupby(["_dataset", "audit_exclusion_reason"])
    .size()
    .reset_index(name="channel_windows")
)

print(reason_counts.to_string(index=False))
excluded.to_csv(AUDIT_DIR / "excluded_channel_windows_v3.csv", index=False)
reason_counts.to_csv(AUDIT_DIR / "exclusion_reason_summary_v3.csv", index=False)

# -------------------- 3. NPZ signal and mask integrity --------------------

print("\n" + "=" * 68)
print("3. PROCESSED SIGNAL / MASK INTEGRITY")
print("=" * 68)

npz_cache = {}
npz_audit_rows = []

def load_channel_file(dataset, record, channel):
    key = (dataset, norm_record(record), int(channel))
    if key in npz_cache:
        return npz_cache[key]

    path = get_npz_path(dataset, record, channel)
    z = np.load(path, allow_pickle=False)

    required_keys = [
        "signal",
        "invalid_mask",
        "source_missing_mask",
        "source_clipping_mask",
    ]
    missing_keys = [k for k in required_keys if k not in z.files]
    if missing_keys:
        raise KeyError(f"{path.name} missing arrays: {missing_keys}")

    signal = np.asarray(z["signal"]).squeeze()
    invalid = np.asarray(z["invalid_mask"]).squeeze().astype(bool)
    source_missing = np.asarray(z["source_missing_mask"]).squeeze().astype(bool)
    source_clipping = np.asarray(z["source_clipping_mask"]).squeeze().astype(bool)

    if signal.ndim != 1 or invalid.ndim != 1:
        raise AssertionError(f"Signal/mask must be 1-D: {path.name}")
    if len(signal) != len(invalid):
        raise AssertionError(f"Signal and invalid_mask length mismatch: {path.name}")

    valid = ~invalid
    nonfinite_valid = int((~np.isfinite(signal[valid])).sum())
    nonzero_invalid = int(np.isfinite(signal[invalid]).sum())

    result = {
        "path": str(path),
        "signal": signal,
        "invalid": invalid,
        "source_missing": source_missing,
        "source_clipping": source_clipping,
        "nonfinite_valid": nonfinite_valid,
        "nonzero_invalid": nonzero_invalid,
    }
    npz_cache[key] = result

    npz_audit_rows.append({
        "dataset": dataset,
        "record": norm_record(record),
        "channel": int(channel),
        "file": path.name,
        "signal_samples": len(signal),
        "invalid_samples": int(invalid.sum()),
        "invalid_percent": percent(invalid),
        "source_missing_samples": len(source_missing),
        "source_clipping_samples": len(source_clipping),
        "nonfinite_valid_samples": nonfinite_valid,
        "invalid_positions_with_finite_placeholder": nonzero_invalid,
    })
    return result

# Load every record/channel referenced by the indexes.
for row in all_indexes[["_dataset", "_record", "_channel"]].drop_duplicates().itertuples(index=False):
    load_channel_file(row._0, row._1, row._2)

npz_audit = pd.DataFrame(npz_audit_rows)
print(f"Processed channel files checked: {len(npz_audit)}")
print(f"Non-finite values inside valid signal: {npz_audit['nonfinite_valid_samples'].sum()}")
print("\nSignal/mask summary by dataset:")
print(
    npz_audit.groupby("dataset").agg(
        channels=("file", "count"),
        mean_invalid_percent=("invalid_percent", "mean"),
        max_invalid_percent=("invalid_percent", "max"),
        nonfinite_valid_samples=("nonfinite_valid_samples", "sum")
    ).round(5).to_string()
)

if npz_audit["nonfinite_valid_samples"].sum() > 0:
    raise AssertionError("Non-finite ECG values found where invalid_mask is False.")


# -------------------- 4. Recalculate window invalid percentages --------------------

print("\n" + "=" * 68)
print("4. WINDOW-LEVEL MASK CONSISTENCY")
print("=" * 68)

mask_check_rows = []

for df in [positive, negative, control]:
    for _, row in df.iterrows():

        dataset = row["_dataset"]
        record = row["_record"]
        channel = int(row["_channel"])
        start = int(row["_start"])
        end = int(row["_end"])

        pack = load_channel_file(dataset, record, channel)
        invalid = pack["invalid"]

        if start < 0 or end > len(invalid):
            actual_pct = np.nan
            bounds_ok = False
        else:
            bounds_ok = True
            actual_pct = percent(invalid[start:end])

        reported_pct = float(row["_invalid_pct_reported"])
        eligible = bool(row["_eligible"])

        mask_check_rows.append({
            "dataset": dataset,
            "record": record,
            "channel": channel,
            "start_sample": start,
            "end_sample": end,
            "bounds_ok": bounds_ok,
            "reported_invalid_percent": reported_pct,
            "recalculated_invalid_percent": actual_pct,
            "absolute_difference": (
                abs(reported_pct - actual_pct)
                if np.isfinite(actual_pct) else np.nan
            ),
            "quality_eligible": eligible,
            "eligible_but_over_invalid_threshold": (
                eligible
                and np.isfinite(actual_pct)
                and actual_pct > MAX_INVALID_PERCENT + 1e-6
            )
        })

mask_check = pd.DataFrame(mask_check_rows)

mask_check.to_csv(
    AUDIT_DIR / "window_mask_consistency_v3.csv",
    index=False
)

valid_diff = mask_check["absolute_difference"].dropna()

print(f"Windows checked: {len(mask_check)}")
print(
    "Windows with out-of-bounds slices:",
    int((~mask_check["bounds_ok"]).sum())
)
print(
    "Eligible windows above invalid threshold:",
    int(mask_check["eligible_but_over_invalid_threshold"].sum())
)

print(
    "Median absolute percentage difference:",
    round(valid_diff.median(), 8) if len(valid_diff) else None
)

print(
    "Maximum absolute percentage difference:",
    round(valid_diff.max(), 8) if len(valid_diff) else None
)

print("\nLargest mask-percentage discrepancies:")
print(
    mask_check.sort_values(
        "absolute_difference",
        ascending=False
    )[
        [
            "dataset",
            "record",
            "channel",
            "reported_invalid_percent",
            "recalculated_invalid_percent",
            "absolute_difference"
        ]
    ].head(10).to_string(index=False)
)

if (~mask_check["bounds_ok"]).any():
    raise AssertionError(
        "Some windows extend beyond the processed signal."
    )

if mask_check["eligible_but_over_invalid_threshold"].any():
    raise AssertionError(
        "An eligible window exceeds the invalid-signal threshold."
    )

print("\nWINDOW MASK CONSISTENCY CHECK PASSED")


# -------------------- 5. Paired-channel integrity --------------------

print("\n" + "=" * 68)
print("5. PAIRED-CHANNEL INTEGRITY")
print("=" * 68)

def paired_integrity(df, label):
    key_cols = ["_dataset", "_record", "_start", "_end"]
    if "_fold" in df.columns:
        key_cols.append("_fold")

    grouped = df.groupby(key_cols, dropna=False)
    rows = []
    for key, group in grouped:
        channels = set(group["_channel"].tolist())
        rows.append({
            "index": label,
            "record": group["_record"].iloc[0],
            "start": group["_start"].iloc[0],
            "end": group["_end"].iloc[0],
            "channel_count": len(channels),
            "channels": ",".join(map(str, sorted(channels))),
            "both_channels_present": channels == EXPECTED_CHANNELS and len(group) == 2,
            "both_channels_eligible": (
                channels == EXPECTED_CHANNELS
                and len(group) == 2
                and bool(group["_eligible"].all())
            ),
            "fold_count": group["_fold"].nunique(dropna=False)
                if "_fold" in group.columns else 0
        })

    result = pd.DataFrame(rows)
    print(
        f"{label}: time points={len(result)}, "
        f"missing/duplicate channel pairs="
        f"{(~result['both_channels_present']).sum()}, "
        f"both-channel eligible={result['both_channels_eligible'].sum()}"
    )
    return result

pair_positive = paired_integrity(positive, "SDDB_positive")
pair_negative = paired_integrity(negative, "SDDB_distant_negative")
pair_control = paired_integrity(control, "NSRDB_control")

paired_audit = pd.concat(
    [pair_positive, pair_negative, pair_control],
    ignore_index=True
)
paired_audit.to_csv(AUDIT_DIR / "paired_channel_integrity_v3.csv", index=False)

if (~paired_audit["both_channels_present"]).any():
    raise AssertionError("Missing or duplicate channels found in paired time points.")

# Compare reconstructed paired eligibility with saved paired indexes.
def compare_saved_paired(saved_path, reconstructed, label):
    saved = pd.read_csv(saved_path)
    print(f"\nSaved paired index: {label}")
    print(f"Rows: {len(saved)}")
    print(f"Columns: {list(saved.columns)}")

    # The saved paired-index schema may store channel-specific fields.
    # We report its structure and row count; reconstructed paired eligibility
    # above is independently calculated from the channel-level index.
    return saved

saved_pos = compare_saved_paired(
    FILES["positive_paired"], pair_positive, "SDDB positive"
)
saved_neg = compare_saved_paired(
    FILES["negative_paired"], pair_negative, "SDDB distant-negative"
)
saved_ctrl = compare_saved_paired(
    FILES["control_paired"], pair_control, "NSRDB control"
)

# -------------------- 6. Fold consistency --------------------

print("\n" + "=" * 68)
print("6. PATIENT-LEVEL FOLD INTEGRITY")
print("=" * 68)

fold_col = find_col(positive, ["fold"])
record_fold = (
    positive.assign(
        _fold_num=pd.to_numeric(positive[fold_col], errors="coerce")
    )[["_record", "_fold_num"]]
    .drop_duplicates()
)

fold_counts = record_fold.groupby("_record")["_fold_num"].nunique()
ambiguous = fold_counts[fold_counts != 1]

if len(ambiguous):
    raise AssertionError(
        f"Records with missing or inconsistent fold assignments: {ambiguous.to_dict()}"
    )

# Every SDDB window for the same record must have the same fold.
fold_by_record = record_fold.set_index("_record")["_fold_num"].to_dict()
all_sddb["_expected_fold"] = all_sddb["_record"].map(fold_by_record)

fold_mismatch = (
    all_sddb["_fold"].isna()
    | (all_sddb["_fold"] != all_sddb["_expected_fold"])
)

print(f"Unique VF records with folds: {len(fold_by_record)}")
print(f"Fold mismatch/missing rows: {int(fold_mismatch.sum())}")
print("Records per fold:")
print(record_fold.groupby("_fold_num")["_record"].nunique().to_string())

if fold_mismatch.any():
    raise AssertionError("Fold mismatch or missing fold in SDDB indexes.")

# Each positive record should have 21 candidate timestamps per channel.
positive_counts = (
    positive.groupby(["_record", "_channel"])
    .size()
    .unstack(fill_value=0)
)
bad_positive_counts = positive_counts[
    (positive_counts.get(0, 0) != 21)
    | (positive_counts.get(1, 0) != 21)
]
print(f"\nPositive records not having 21 candidate windows per channel: "
      f"{len(bad_positive_counts)}")

if len(bad_positive_counts):
    raise AssertionError("Unexpected positive candidate-window count.")

# Record 37 is expected to have no distant-negative windows under the frozen rule.
record37_neg = negative[negative["_record"] == "37"]
print(f"Record 37 distant-negative channel windows: {len(record37_neg)}")

if len(record37_neg):
    raise AssertionError("Record 37 unexpectedly has distant-negative windows.")

# -------------------- 7. Save final report --------------------

summary = {
    "audit_date": pd.Timestamp.now().isoformat(),
    "positive_candidate_channel_windows": int(len(positive)),
    "positive_eligible_channel_windows": int(positive["_eligible"].sum()),
    "negative_candidate_channel_windows": int(len(negative)),
    "negative_eligible_channel_windows": int(negative["_eligible"].sum()),
    "control_candidate_channel_windows": int(len(control)),
    "control_eligible_channel_windows": int(control["_eligible"].sum()),
    "processed_channel_files_checked": int(len(npz_audit)),
    "window_mask_checks": int(len(mask_check)),
    "paired_time_points_reconstructed": int(len(paired_audit)),
    "fold_mismatch_rows": int(fold_mismatch.sum()),
    "record37_negative_windows": int(len(record37_neg)),
    "all_checks_passed": True
}

with open(AUDIT_DIR / "final_integrity_audit_summary_v3.json", "w") as f:
    json.dump(summary, f, indent=2)

npz_audit.to_csv(AUDIT_DIR / "processed_channel_mask_summary_v3.csv", index=False)
structural_df.to_csv(AUDIT_DIR / "index_structure_summary_v3.csv", index=False)

print("\n" + "=" * 68)
print("FINAL V3 INTEGRITY AUDIT COMPLETED")
print("=" * 68)
print(json.dumps(summary, indent=2))
print(f"\nAudit reports saved to:\n{AUDIT_DIR}")

# %% ===================== notebook cell 30 =====================

# FINAL TARGETED CHECK: SAVED PAIRED FLAGS VS CHANNEL INDEXES

import pandas as pd
import numpy as np
from pathlib import Path
import re

META = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II/metadata_v3"
)

def nc(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())

def col(df, names):
    lookup = {nc(c): c for c in df.columns}
    for name in names:
        if nc(name) in lookup:
            return lookup[nc(name)]
    raise KeyError(f"Missing column: {names}; available={list(df.columns)}")

def norm_rec(x):
    s = re.sub(r"(?i)^SDDB[_-]?", "", str(x).strip())
    s = re.sub(r"(?i)^NSRDB[_-]?", "", s)
    try:
        return str(int(float(s)))
    except Exception:
        return s

def parse_flag(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    s = str(x).strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n"):
        return False
    raise ValueError(f"Unknown Boolean: {x}")

def audit_pair_flags(channel_file, paired_file, label):
    ch = pd.read_csv(META / channel_file)
    pa = pd.read_csv(META / paired_file)

    cr = col(ch, ["record", "record_id"])
    cc = col(ch, ["channel", "channel_id"])
    cs = col(ch, ["start_sample", "window_start_sample"])
    ce = col(ch, ["end_sample", "window_end_sample"])
    cq = col(ch, ["quality_eligible", "eligible", "is_eligible"])

    pr = col(pa, ["record", "record_id"])
    ps = col(pa, ["start_sample", "window_start_sample"])
    pe = col(pa, ["end_sample", "window_end_sample"])
    pp = col(pa, ["paired_eligible"])
    pn = col(pa, ["n_channels"])
    pne = col(pa, ["n_channels_eligible"])

    ch["_record"] = ch[cr].map(norm_rec)
    ch["_channel"] = ch[cc].astype(int)
    ch["_start"] = ch[cs].astype(int)
    ch["_end"] = ch[ce].astype(int)
    ch["_eligible"] = ch[cq].map(parse_flag)

    pa["_record"] = pa[pr].map(norm_rec)
    pa["_start"] = pa[ps].astype(int)
    pa["_end"] = pa[pe].astype(int)
    pa["_saved_paired"] = pa[pp].map(parse_flag)

    keys = ["_record", "_start", "_end"]

    reconstructed = (
        ch.groupby(keys)
        .agg(
            reconstructed_n_channels=("_channel", "nunique"),
            reconstructed_n_rows=("_channel", "size"),
            reconstructed_n_eligible=("_eligible", "sum"),
            reconstructed_paired=("_eligible", "all")
        )
        .reset_index()
    )

    reconstructed["reconstructed_paired"] = (
        (reconstructed["reconstructed_n_channels"] == 2)
        & (reconstructed["reconstructed_n_rows"] == 2)
        & (reconstructed["reconstructed_n_eligible"] == 2)
    )

    check = pa.merge(
        reconstructed,
        on=keys,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    check["flag_match"] = (
        (check["_merge"] == "both")
        & (check["_saved_paired"] == check["reconstructed_paired"])
        & (check[pn] == check["reconstructed_n_channels"])
        & (check[pne] == check["reconstructed_n_eligible"])
    )

    mismatches = check.loc[~check["flag_match"]].copy()

    print(f"\n{label}")
    print("Saved paired rows:", len(pa))
    print("Reconstructed time points:", len(reconstructed))
    print("Mismatches:", len(mismatches))

    if len(mismatches):
        print(mismatches.head(20).to_string(index=False))

    return check, mismatches

checks = []
mismatches = []

for channel_file, paired_file, label in [
    (
        "SDDB_positive_window_index_v3.csv",
        "SDDB_positive_paired_index_v3.csv",
        "SDDB positive"
    ),
    (
        "SDDB_distant_negative_window_index_v3.csv",
        "SDDB_distant_negative_paired_index_v3.csv",
        "SDDB distant-negative"
    ),
    (
        "NSRDB_control_window_index_v3.csv",
        "NSRDB_control_paired_index_v3.csv",
        "NSRDB control"
    )
]:
    result, bad = audit_pair_flags(channel_file, paired_file, label)
    checks.append(result)
    mismatches.append(bad)

total_mismatches = sum(len(x) for x in mismatches)

print("\nTOTAL PAIRED-INDEX MISMATCHES:", total_mismatches)

if total_mismatches:
    raise AssertionError(
        "Saved paired indexes do not fully match reconstructed channel eligibility."
    )

print("ALL SAVED PAIRED FLAGS AND CHANNEL COUNTS MATCH.")
