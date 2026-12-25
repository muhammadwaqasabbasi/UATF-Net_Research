"""
Step 2F: XQRS-based HRV feature extraction.

Extracted verbatim from the project Colab notebook (cells 47).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 47 =====================

# =====================================================================
# PHASE 2 — STEP 2F
# COMPLETE XQRS-BASED HRV FEATURE EXTRACTION
# Frozen V3 | 128 Hz | 5-minute windows | Independent ECG channels
# =====================================================================

# [Colab magic, run in a notebook cell] !pip -q install wfdb

import os
import re
import json
import warnings
import numpy as np
import pandas as pd
import wfdb

from pathlib import Path

warnings.filterwarnings("ignore")

# =====================================================================
# 1. CONFIGURATION
# =====================================================================

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

META = ROOT / "metadata_v3"

INDEX_FILES = {
    "SDDB_positive": META / "SDDB_positive_window_index_v3.csv",
    "SDDB_negative": META / "SDDB_distant_negative_window_index_v3.csv",
    "NSRDB_control": META / "NSRDB_control_window_index_v3.csv",
}

SIGNAL_DIRS = {
    "SDDB": ROOT / "preprocessed_v3" / "SDDB_128Hz",
    "NSRDB": ROOT / "preprocessed_v3" / "NSRDB_128Hz",
}

OUT = ROOT / "experiments" / "hrv_features_v1"
OUT.mkdir(parents=True, exist_ok=True)

FS = 128
WINDOW_SECONDS = 300
WINDOW_SAMPLES = FS * WINDOW_SECONDS

# XQRS detector-minus-reference calibration offsets.
# Corrected peak = detected peak - offset.
XQRS_OFFSETS = {
    ("SDDB", 0): 7,
    ("SDDB", 1): 7,
    ("NSRDB", 0): 2,
    ("NSRDB", 1): 4,
}

# RR limits are quality flags, NOT automatic exclusions.
RR_MIN_MS = 300.0
RR_MAX_MS = 2000.0

EXPECTED_ELIGIBLE = {
    "SDDB_positive": 793,
    "SDDB_negative": 21707,
    "NSRDB_control": 52338,
}

print("=" * 72)
print("STEP 2F — XQRS HRV EXTRACTION")
print("=" * 72)
print("Output:", OUT)


# =====================================================================
# 2. HELPERS
# =====================================================================

def parse_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "true", "1", "yes", "y", "eligible"
    }


def find_eligibility_column(df):
    candidates = [
        "quality_eligible",
        "eligible",
        "is_eligible",
        "window_eligible",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    return None


def load_index(path, group_name):

    if not path.exists():
        raise FileNotFoundError(f"Missing index: {path}")

    df = pd.read_csv(path)

    # Preserve original index metadata.
    df["source_index_group"] = group_name

    # Normalize frozen V3 names.
    rename_map = {
        "record": "record_id",
        "start_sample": "start_idx",
        "end_sample": "end_idx",
    }

    df = df.rename(columns=rename_map)

    required = [
        "dataset",
        "record_id",
        "channel",
        "start_idx",
        "end_idx",
    ]

    missing = [
        col for col in required if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{path.name} missing columns: {missing}\n"
            f"Available: {df.columns.tolist()}"
        )

    # Correctly parse eligibility strings.
    eligibility_col = find_eligibility_column(df)

    if eligibility_col:
        df = df[
            df[eligibility_col].map(parse_bool)
        ].copy()

    for col in [
        "record_id",
        "channel",
        "start_idx",
        "end_idx",
    ]:
        df[col] = pd.to_numeric(
            df[col], errors="raise"
        ).astype(int)

    df["dataset"] = (
        df["dataset"].astype(str).str.upper()
    )

    return df


def build_npz_registry():

    registry = {}

    for dataset, folder in SIGNAL_DIRS.items():

        if not folder.exists():
            raise FileNotFoundError(
                f"Missing signal folder: {folder}"
            )

        for path in folder.rglob("*.npz"):

            match = re.search(
                r"(SDDB|NSRDB)_0*(\d+)_ch([01])\.npz$",
                path.name,
                flags=re.IGNORECASE,
            )

            if not match:
                continue

            ds = match.group(1).upper()
            record = int(match.group(2))
            channel = int(match.group(3))

            key = (ds, record, channel)

            if key in registry:
                raise RuntimeError(
                    f"Duplicate NPZ for {key}:\n"
                    f"{registry[key]}\n{path}"
                )

            registry[key] = path

    return registry


def contiguous_true_segments(mask):
    """Return contiguous True intervals as [start,end)."""

    mask = np.asarray(mask, dtype=bool)

    changes = np.diff(
        np.r_[False, mask, False].astype(np.int8)
    )

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return list(zip(starts, ends))


# =====================================================================
# 3. XQRS DETECTION — ONE RECORD/CHANNEL AT A TIME
# =====================================================================

def detect_xqrs_full_record(npz_path, dataset, channel):

    with np.load(npz_path) as z:

        signal = np.asarray(
            z["signal"], dtype=np.float64
        ).squeeze()

        invalid = np.asarray(
            z["invalid_mask"], dtype=bool
        ).squeeze()

    if signal.ndim != 1 or invalid.ndim != 1:
        raise ValueError(
            "Expected one-dimensional signal and invalid mask."
        )

    if len(signal) != len(invalid):
        raise ValueError("Signal/mask length mismatch.")

    valid = (~invalid) & np.isfinite(signal)

    peaks_all = []
    segment_ids_all = []
    segment_summary = []

    offset = XQRS_OFFSETS[(dataset, channel)]

    for segment_id, (start, end) in enumerate(
        contiguous_true_segments(valid)
    ):

        segment = signal[start:end]

        if len(segment) < 5 * FS:

            segment_summary.append({
                "segment_id": segment_id,
                "start_idx": start,
                "end_idx": end,
                "n_samples": len(segment),
                "status": "TOO_SHORT",
                "n_peaks": 0,
            })

            continue

        try:

            detector = wfdb.processing.XQRS(
                sig=segment,
                fs=FS,
            )

            detector.detect()

            local_peaks = np.asarray(
                detector.qrs_inds,
                dtype=np.int64,
            )

            # Apply calibration correction.
            corrected = local_peaks - offset

            corrected = corrected[
                (corrected >= 0) &
                (corrected < len(segment))
            ]

            absolute_peaks = corrected + start

            peaks_all.extend(
                absolute_peaks.tolist()
            )

            segment_ids_all.extend(
                [segment_id] * len(absolute_peaks)
            )

            segment_summary.append({
                "segment_id": segment_id,
                "start_idx": start,
                "end_idx": end,
                "n_samples": len(segment),
                "status": "OK",
                "n_peaks": len(absolute_peaks),
            })

        except Exception as exc:

            segment_summary.append({
                "segment_id": segment_id,
                "start_idx": start,
                "end_idx": end,
                "n_samples": len(segment),
                "status": "XQRS_ERROR",
                "n_peaks": 0,
                "error": str(exc)[:300],
            })

    if len(peaks_all):

        order = np.argsort(peaks_all)

        peaks_all = np.asarray(
            peaks_all, dtype=np.int64
        )[order]

        segment_ids_all = np.asarray(
            segment_ids_all, dtype=np.int32
        )[order]

    else:

        peaks_all = np.array([], dtype=np.int64)
        segment_ids_all = np.array([], dtype=np.int32)

    return (
        peaks_all,
        segment_ids_all,
        valid,
        pd.DataFrame(segment_summary),
    )


# =====================================================================
# 4. WINDOW-SPECIFIC RR EXTRACTION
# =====================================================================

def extract_rr_for_window(
    peaks,
    segment_ids,
    start_idx,
    end_idx,
):

    keep = (
        (peaks >= start_idx) &
        (peaks < end_idx)
    )

    p = peaks[keep]
    s = segment_ids[keep]

    if len(p) < 2:
        return np.array([], dtype=np.float64)

    # Only consecutive peaks from the same valid segment.
    same_segment = s[1:] == s[:-1]

    rr_samples = np.diff(p)

    rr_ms = (
        rr_samples[same_segment] /
        FS * 1000.0
    )

    return rr_ms.astype(np.float64)


# =====================================================================
# 5. HRV FEATURES
# =====================================================================

def safe_std(values):

    if len(values) >= 2:
        return float(np.std(values, ddof=1))

    return np.nan


def calculate_hrv(rr_ms):

    rr = np.asarray(
        rr_ms, dtype=np.float64
    )

    rr = rr[np.isfinite(rr)]

    result = {
        "n_rr": int(len(rr)),
        "mean_rr_ms": np.nan,
        "median_rr_ms": np.nan,
        "sdnn_ms": np.nan,
        "rmssd_ms": np.nan,
        "pnn50_percent": np.nan,
        "mean_hr_bpm": np.nan,
        "median_hr_bpm": np.nan,
        "sd1_ms": np.nan,
        "sd2_ms": np.nan,
        "n_rr_suspect": 0,
        "rr_suspect_fraction": np.nan,
        "rr_min_ms": np.nan,
        "rr_max_ms": np.nan,
        "rr_coverage_fraction": np.nan,
    }

    if len(rr) == 0:
        return result

    result["mean_rr_ms"] = float(np.mean(rr))
    result["median_rr_ms"] = float(np.median(rr))

    result["rr_min_ms"] = float(np.min(rr))
    result["rr_max_ms"] = float(np.max(rr))

    result["mean_hr_bpm"] = float(
        60000.0 / np.mean(rr)
    )

    result["median_hr_bpm"] = float(
        np.median(60000.0 / rr)
    )

    result["sdnn_ms"] = safe_std(rr)

    # Adjacent original RR pairs only.
    # No deleted intervals are bridged.
    if len(rr) >= 2:

        diff = np.diff(rr)

        result["rmssd_ms"] = float(
            np.sqrt(np.mean(diff ** 2))
        )

        result["pnn50_percent"] = float(
            100.0 * np.mean(np.abs(diff) > 50.0)
        )

        if len(diff) >= 2:

            var_diff = np.var(diff, ddof=1)
            var_rr = np.var(rr, ddof=1)

            sd1 = np.sqrt(0.5 * var_diff)

            sd2_squared = (
                2.0 * var_rr -
                0.5 * var_diff
            )

            result["sd1_ms"] = float(sd1)

            result["sd2_ms"] = float(
                np.sqrt(max(sd2_squared, 0.0))
            )

    # Flag suspicious intervals; do not delete them.
    suspect = (
        (rr < RR_MIN_MS) |
        (rr > RR_MAX_MS)
    )

    result["n_rr_suspect"] = int(
        np.sum(suspect)
    )

    result["rr_suspect_fraction"] = float(
        np.mean(suspect)
    )

    result["rr_coverage_fraction"] = float(
        min(
            np.sum(rr) / (WINDOW_SECONDS * 1000),
            1.0,
        )
    )

    return result


# =====================================================================
# 6. LOAD AND VALIDATE INDEX FILES
# =====================================================================

frames = []

for group, path in INDEX_FILES.items():

    part = load_index(path, group)

    frames.append(part)

    print(
        f"{group}: {len(part):,} eligible rows "
        f"(expected {EXPECTED_ELIGIBLE[group]:,})"
    )

    if len(part) != EXPECTED_ELIGIBLE[group]:

        raise ValueError(
            f"Unexpected eligible row count for {group}. "
            f"Expected {EXPECTED_ELIGIBLE[group]}, "
            f"received {len(part)}. "
            "Stop and investigate index eligibility."
        )

windows = pd.concat(
    frames, ignore_index=True
)

# Validate datasets and window lengths.
windows = windows[
    windows["dataset"].isin(["SDDB", "NSRDB"])
].copy()

window_lengths = (
    windows["end_idx"] - windows["start_idx"]
)

if not np.all(window_lengths == WINDOW_SAMPLES):

    raise ValueError(
        "One or more windows do not contain exactly "
        f"{WINDOW_SAMPLES} samples."
    )

if not windows["channel"].isin([0, 1]).all():
    raise ValueError("Unexpected channel ID.")

print("\nTotal eligible channel windows:", len(windows))

print(
    windows.groupby(
        ["dataset", "source_index_group", "channel"]
    ).size()
)


# =====================================================================
# 7. REGISTER PROCESSED NPZ FILES
# =====================================================================

registry = build_npz_registry()

print("\nRegistered NPZ files:", len(registry))

requested_keys = set(
    zip(
        windows["dataset"],
        windows["record_id"],
        windows["channel"],
    )
)

missing_keys = sorted(
    requested_keys - set(registry.keys())
)

if missing_keys:

    raise FileNotFoundError(
        f"Missing {len(missing_keys)} NPZ files. "
        f"Examples: {missing_keys[:15]}"
    )


# =====================================================================
# 8. EXTRACT HRV FEATURES
# =====================================================================

feature_rows = []
quality_rows = []
segment_rows = []
processing_errors = []

keys = sorted(requested_keys)

for file_number, key in enumerate(
    keys, start=1
):

    dataset, record_id, channel = key

    npz_path = registry[key]

    try:

        peaks, segment_ids, valid_mask, seg_df = (
            detect_xqrs_full_record(
                npz_path,
                dataset,
                channel,
            )
        )

        for _, seg in seg_df.iterrows():

            segment_rows.append({
                "dataset": dataset,
                "record_id": record_id,
                "channel": channel,
                **seg.to_dict(),
            })

        subset = windows[
            (windows["dataset"] == dataset) &
            (windows["record_id"] == record_id) &
            (windows["channel"] == channel)
        ]

        for _, row in subset.iterrows():

            start = int(row["start_idx"])
            end = int(row["end_idx"])

            if end > len(valid_mask):

                raise ValueError(
                    f"Window end {end} exceeds "
                    f"signal length {len(valid_mask)}"
                )

            rr_ms = extract_rr_for_window(
                peaks,
                segment_ids,
                start,
                end,
            )

            hrv = calculate_hrv(rr_ms)

            valid_fraction = float(
                np.mean(valid_mask[start:end])
            )

            status = (
                "OK" if len(rr_ms) >= 2
                else "INSUFFICIENT_RR"
            )

            # Preserve all original index metadata.
            feature_rows.append({
                **row.to_dict(),
                **hrv,
                "valid_signal_fraction": valid_fraction,
                "xqrs_offset_samples": XQRS_OFFSETS[
                    (dataset, channel)
                ],
                "xqrs_total_record_peaks": int(
                    len(peaks)
                ),
                "window_status": status,
            })

            quality_rows.append({

                "dataset": dataset,
                "record_id": record_id,
                "patient_id": row.get(
                    "patient_id", np.nan
                ),
                "channel": channel,
                "start_idx": start,
                "end_idx": end,
                "source_index_group": row[
                    "source_index_group"
                ],
                "label": row.get("label", np.nan),
                "lead_time_min": row.get(
                    "lead_time_min", np.nan
                ),
                "prediction_time_sec": row.get(
                    "prediction_time_sec", np.nan
                ),
                "fold": row.get("fold", np.nan),
                "n_rr": hrv["n_rr"],
                "n_rr_suspect": hrv["n_rr_suspect"],
                "rr_suspect_fraction": hrv[
                    "rr_suspect_fraction"
                ],
                "rr_coverage_fraction": hrv[
                    "rr_coverage_fraction"
                ],
                "valid_signal_fraction": valid_fraction,
                "window_status": status,
            })

    except Exception as exc:

        processing_errors.append({

            "dataset": dataset,
            "record_id": record_id,
            "channel": channel,
            "npz_path": str(npz_path),
            "error": str(exc)[:1000],
        })

    if (
        file_number % 5 == 0 or
        file_number == len(keys)
    ):

        print(
            f"Processed {file_number}/"
            f"{len(keys)} record-channel files"
        )


# =====================================================================
# 9. BUILD DATAFRAMES AND SAVE
# =====================================================================

features = pd.DataFrame(feature_rows)
quality = pd.DataFrame(quality_rows)
segments = pd.DataFrame(segment_rows)
errors = pd.DataFrame(processing_errors)

feature_path = (
    OUT / "hrv_features_all_windows.csv"
)

quality_path = (
    OUT / "hrv_extraction_quality.csv"
)

segment_path = (
    OUT / "xqrs_segment_detection_log.csv"
)

error_path = (
    OUT / "hrv_processing_errors.csv"
)

features.to_csv(feature_path, index=False)
quality.to_csv(quality_path, index=False)
segments.to_csv(segment_path, index=False)
errors.to_csv(error_path, index=False)


# =====================================================================
# 10. EXTRACTION SUMMARY
# =====================================================================

summary_rows = []

if len(features):

    group_cols = [
        "dataset",
        "source_index_group",
        "channel",
    ]

    for group_values, part in features.groupby(
        group_cols,
        dropna=False,
    ):

        summary_rows.append({

            "dataset": group_values[0],
            "source_index_group": group_values[1],
            "channel": group_values[2],

            "n_windows": len(part),

            "n_windows_with_rr": int(
                (part["n_rr"] > 0).sum()
            ),

            "n_windows_insufficient_rr": int(
                (part["n_rr"] < 2).sum()
            ),

            "median_n_rr": float(
                part["n_rr"].median()
            ),

            "median_rr_suspect_fraction": float(
                part["rr_suspect_fraction"].median()
            ),

            "median_valid_signal_fraction": float(
                part["valid_signal_fraction"].median()
            ),
        })

summary = pd.DataFrame(summary_rows)

summary_path = (
    OUT / "hrv_extraction_summary.csv"
)

summary.to_csv(summary_path, index=False)


# =====================================================================
# 11. FEATURE DEFINITIONS
# =====================================================================

definitions = pd.DataFrame([

    (
        "mean_rr_ms",
        "Mean of retained consecutive RR intervals",
        "ms",
    ),

    (
        "median_rr_ms",
        "Median of retained consecutive RR intervals",
        "ms",
    ),

    (
        "sdnn_ms",
        "Sample standard deviation of RR intervals",
        "ms",
    ),

    (
        "rmssd_ms",
        "Root mean square of adjacent RR differences",
        "ms",
    ),

    (
        "pnn50_percent",
        "Percentage of adjacent RR differences greater than 50 ms",
        "%",
    ),

    (
        "mean_hr_bpm",
        "60000 divided by mean RR",
        "bpm",
    ),

    (
        "median_hr_bpm",
        "Median of 60000 divided by RR",
        "bpm",
    ),

    (
        "sd1_ms",
        "Poincare short-term variability descriptor",
        "ms",
    ),

    (
        "sd2_ms",
        "Poincare long-term variability descriptor",
        "ms",
    ),

    (
        "n_rr",
        "Number of RR intervals retained",
        "count",
    ),

    (
        "n_rr_suspect",
        "Number of RR intervals outside 300–2000 ms",
        "count",
    ),

    (
        "rr_suspect_fraction",
        "Fraction of RR intervals outside 300–2000 ms",
        "fraction",
    ),

    (
        "rr_coverage_fraction",
        "Sum of RR durations divided by 300 seconds, capped at 1",
        "fraction",
    ),

    (
        "valid_signal_fraction",
        "Fraction of window samples marked valid by V3 mask",
        "fraction",
    ),

], columns=[
    "feature",
    "definition",
    "unit",
])

definitions_path = (
    OUT / "hrv_feature_definitions.csv"
)

definitions.to_csv(
    definitions_path,
    index=False,
)


# =====================================================================
# 12. RUN METADATA
# =====================================================================

run_info = {

    "sampling_rate_hz": FS,

    "window_seconds": WINDOW_SECONDS,

    "window_samples": WINDOW_SAMPLES,

    "detector": "WFDB XQRS",

    "xqrs_offsets_samples": {
        f"{k[0]}_ch{k[1]}": v
        for k, v in XQRS_OFFSETS.items()
    },

    "rr_plausibility_limits_ms": [
        RR_MIN_MS,
        RR_MAX_MS,
    ],

    "rr_limits_used_for_exclusion": False,

    "cross_gap_rr_intervals": "prohibited",

    "channels_processed_independently": True,

    "nsrdb_kept_separate": True,

    "expected_eligible_windows": EXPECTED_ELIGIBLE,

    "actual_input_windows": int(len(windows)),

    "generated_feature_rows": int(len(features)),

    "processing_errors": int(len(errors)),
}

with open(
    OUT / "run_metadata.json",
    "w",
) as f:

    json.dump(run_info, f, indent=2)


# =====================================================================
# 13. FINAL REPORT
# =====================================================================

print("\n" + "=" * 72)
print("PHASE 2 — STEP 2F EXTRACTION FINISHED")
print("=" * 72)

print("Eligible input windows:", len(windows))
print("Generated feature rows:", len(features))
print("Quality rows:", len(quality))
print("Processing errors:", len(errors))
print("XQRS segment log rows:", len(segments))

if len(features):

    print("\nEXTRACTION SUMMARY")

    display(summary)

    print("\nFEATURE PREVIEW")

    display(features.head(10))

if len(errors):

    print("\nPROCESSING ERRORS")

    display(errors.head(20))

print("\nOUTPUT FOLDER:")
print(OUT)

print("\nSAVED FILES:")

for path in [
    feature_path,
    quality_path,
    summary_path,
    segment_path,
    error_path,
    definitions_path,
    OUT / "run_metadata.json",
]:

    print("-", path.name)

print("\nStep 2F complete.")
