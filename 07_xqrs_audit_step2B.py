"""
Step 2B: final XQRS detector audit (RR agreement, gaps).

Extracted verbatim from the project Colab notebook (cells 39).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 39 =====================

# ================================================================
# PHASE 2 — STEP 2B: FINAL CORRECTED XQRS DETECTOR AUDIT
# ================================================================
# Primary objectives:
# 1. Audit Step 2A peak-detection performance.
# 2. Investigate empty/missing reference annotations.
# 3. Quantify residual R-peak timing error.
# 4. Evaluate RR interval agreement at 25 ms and 50 ms.
# 5. Evaluate matched RR RMSSD without bridging missing intervals.
# 6. Identify provisional long reference gaps.
# 7. Compare positive and distant-negative windows within records.
#
# IMPORTANT:
# - Does not modify V3 preprocessing.
# - Does not modify Step 2A files.
# - Does not modify xqrs_audit_v2.
# - Does not generate final HRV features.
# - Does not train a model.
# ================================================================

import os
import re
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")

# ------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

EXP = ROOT / "experiments"

WINDOW_FILE = EXP / "xqrs_validation_windows_v1.csv"
OFFSET_FILE = EXP / "xqrs_timing_offsets_v1.csv"

OUT = EXP / "xqrs_audit_v3"
OUT.mkdir(parents=True, exist_ok=True)

FS = 128

DETECTION_TOLERANCES_MS = [25, 50, 75, 100, 150]
RR_TOLERANCES_MS = [25, 50]

MIN_RR_S = 0.25
MAX_RR_S = 2.50

GAP_MIN_S = 2.0
GAP_RR_FACTOR = 1.8

EXPECTED_VF_RECORDS = [
    "30", "31", "32", "33", "34",
    "35", "36", "37", "38", "39",
    "41", "43", "44", "45", "46",
    "47", "48", "50", "51", "52"
]

print("=" * 72)
print("XQRS DETECTOR AUDIT — FINAL CORRECTED VERSION")
print("=" * 72)
print("Output:", OUT)


# ------------------------------------------------
# 2. LOAD INPUT FILES
# ------------------------------------------------

if not WINDOW_FILE.exists():
    raise FileNotFoundError(WINDOW_FILE)

if not OFFSET_FILE.exists():
    raise FileNotFoundError(OFFSET_FILE)

windows = pd.read_csv(WINDOW_FILE)
offsets = pd.read_csv(OFFSET_FILE)

print("\nWindow columns:")
print(windows.columns.tolist())

print("\nOffset columns:")
print(offsets.columns.tolist())


# ------------------------------------------------
# 3. COLUMN VALIDATION
# ------------------------------------------------

def resolve_column(frame, candidates, required=True):

    lower = {str(c).lower(): c for c in frame.columns}

    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]

    if required:
        raise ValueError(
            f"Missing required column. Tried {candidates}; "
            f"available columns: {frame.columns.tolist()}"
        )

    return None


C = {
    "dataset": resolve_column(windows, ["dataset"]),
    "record": resolve_column(windows, ["record_id", "record"]),
    "channel": resolve_column(windows, ["channel"]),
    "role": resolve_column(windows, ["validation_role"]),
    "group": resolve_column(windows, ["window_group", "window_type"]),
    "start": resolve_column(windows, ["start_idx", "start_sample"]),
    "end": resolve_column(windows, ["end_idx", "end_sample"], False),
    "reference": resolve_column(windows, ["reference_samples"]),
    "detected": resolve_column(windows, ["detected_samples"]),
    "n_reference": resolve_column(windows, ["n_reference_beats"], False),
    "n_detected": resolve_column(windows, ["n_detected_beats"], False),
    "invalid": resolve_column(windows, ["invalid_sample_fraction"], False),
    "valid_segments": resolve_column(windows, ["n_valid_segments"], False),
    "failed_segments": resolve_column(windows, ["n_failed_segments"], False),
    "patient": resolve_column(windows, ["patient_id"], False),
}

print("\nResolved schema:")
for k, v in C.items():
    print(f"{k:18s}: {v}")


# ------------------------------------------------
# 4. ROBUST SAMPLE ARRAY PARSER
# ------------------------------------------------

def parse_samples(value):

    if value is None:
        return np.array([], dtype=np.int64)

    if isinstance(value, float) and np.isnan(value):
        return np.array([], dtype=np.int64)

    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value).ravel()
        return np.asarray(arr, dtype=np.int64)

    s = str(value).strip()

    if not s or s.lower() in ["nan", "none", "null", "[]"]:
        return np.array([], dtype=np.int64)

    numbers = re.findall(r"-?\d+", s)

    if not numbers:
        return np.array([], dtype=np.int64)

    return np.asarray(numbers, dtype=np.int64)


def normalise_record(value):

    if pd.isna(value):
        return ""

    return str(value).strip().replace(".0", "")


# ------------------------------------------------
# 5. PREPARE EVALUATION WINDOWS
# ------------------------------------------------

df = windows.copy()

df["dataset_norm"] = (
    df[C["dataset"]].astype(str).str.upper().str.strip()
)

df["record_norm"] = df[C["record"]].apply(normalise_record)

df["channel_norm"] = pd.to_numeric(
    df[C["channel"]], errors="coerce"
)

df["start_norm"] = pd.to_numeric(
    df[C["start"]], errors="coerce"
)

df["group_norm"] = (
    df[C["group"]].astype(str).str.lower().str.strip()
)

df["role_norm"] = (
    df[C["role"]].astype(str).str.lower().str.strip()
)

df["reference_array"] = df[C["reference"]].apply(parse_samples)

df["detected_raw_array"] = df[C["detected"]].apply(parse_samples)

if C["n_reference"]:
    df["metadata_reference_count"] = pd.to_numeric(
        df[C["n_reference"]], errors="coerce"
    )
else:
    df["metadata_reference_count"] = np.nan

if C["n_detected"]:
    df["metadata_detection_count"] = pd.to_numeric(
        df[C["n_detected"]], errors="coerce"
    )
else:
    df["metadata_detection_count"] = np.nan

if C["invalid"]:
    df["invalid_fraction"] = pd.to_numeric(
        df[C["invalid"]], errors="coerce"
    )
else:
    df["invalid_fraction"] = np.nan

if C["valid_segments"]:
    df["valid_segments"] = pd.to_numeric(
        df[C["valid_segments"]], errors="coerce"
    )
else:
    df["valid_segments"] = np.nan

if C["failed_segments"]:
    df["failed_segments"] = pd.to_numeric(
        df[C["failed_segments"]], errors="coerce"
    )
else:
    df["failed_segments"] = np.nan

evaluation = df[
    df["role_norm"].str.contains("evaluation|eval|test", regex=True)
].copy()

if len(evaluation) != 240:
    print(
        "\nWARNING: Expected 240 evaluation windows; found",
        len(evaluation)
    )

if evaluation["start_norm"].isna().any():
    raise ValueError("Some evaluation windows have invalid start_idx.")

if evaluation["channel_norm"].isna().any():
    raise ValueError("Some evaluation windows have invalid channel values.")

evaluation["channel_norm"] = evaluation["channel_norm"].astype(int)
evaluation["start_norm"] = evaluation["start_norm"].astype(int)

# Remove duplicate reference/detection sample positions.
# These should normally not exist, but duplicate samples cannot
# represent two separate beats.
evaluation["reference_array"] = evaluation["reference_array"].apply(
    lambda x: np.unique(x)
)

evaluation["detected_raw_array"] = evaluation["detected_raw_array"].apply(
    lambda x: np.unique(x)
)

print("\nEvaluation windows:", len(evaluation))

print("\nExpected distribution:")
expected_counts = pd.DataFrame([
    ["NSRDB", "nsr_control", 0, 54],
    ["NSRDB", "nsr_control", 1, 54],
    ["SDDB", "distant_negative", 0, 33],
    ["SDDB", "distant_negative", 1, 33],
    ["SDDB", "positive", 0, 33],
    ["SDDB", "positive", 1, 33],
], columns=["dataset_norm", "group_norm", "channel_norm", "expected"])

actual_counts = (
    evaluation.groupby(
        ["dataset_norm", "group_norm", "channel_norm"]
    )
    .size()
    .reset_index(name="actual")
)

count_check = expected_counts.merge(
    actual_counts,
    on=["dataset_norm", "group_norm", "channel_norm"],
    how="outer"
)

count_check["count_difference"] = (
    count_check["actual"] - count_check["expected"]
)

display(count_check)

count_check.to_csv(
    OUT / "evaluation_window_count_check.csv",
    index=False
)


# ------------------------------------------------
# 6. TIMING OFFSETS
# ------------------------------------------------

offset_dataset = resolve_column(offsets, ["dataset"])
offset_channel = resolve_column(offsets, ["channel"])
offset_value = resolve_column(
    offsets, ["median_offset_samples"]
)

offset_lookup = {}

for _, r in offsets.iterrows():

    key = (
        str(r[offset_dataset]).upper().strip(),
        int(r[offset_channel])
    )

    val = pd.to_numeric(r[offset_value], errors="coerce")

    if np.isfinite(val):
        offset_lookup[key] = int(round(val))


def get_offset(dataset, channel):

    return offset_lookup.get(
        (str(dataset).upper(), int(channel)),
        0
    )


print("\nOffsets:")
for key, val in offset_lookup.items():
    print(
        key, val, "samples;",
        round(val / FS * 1000, 2), "ms"
    )


# ------------------------------------------------
# 7. EXPLICIT ONE-TO-ONE PEAK MATCHER
# ------------------------------------------------

def match_peaks(reference, detected, tolerance_samples):

    ref = np.sort(np.asarray(reference, dtype=np.int64))
    det = np.sort(np.asarray(detected, dtype=np.int64))

    i = 0
    j = 0

    matched_ref = []
    matched_det = []

    while i < len(ref) and j < len(det):

        delta = det[j] - ref[i]

        if abs(delta) <= tolerance_samples:

            matched_ref.append(i)
            matched_det.append(j)

            i += 1
            j += 1

        elif det[j] < ref[i] - tolerance_samples:

            j += 1

        else:

            i += 1

    matched_ref = np.asarray(matched_ref, dtype=int)
    matched_det = np.asarray(matched_det, dtype=int)

    unmatched_ref = np.setdiff1d(
        np.arange(len(ref)),
        matched_ref
    )

    unmatched_det = np.setdiff1d(
        np.arange(len(det)),
        matched_det
    )

    return {
        "ref": ref,
        "det": det,
        "matched_ref_idx": matched_ref,
        "matched_det_idx": matched_det,
        "unmatched_ref_idx": unmatched_ref,
        "unmatched_det_idx": unmatched_det
    }


def calculate_detection_metrics(ref, det, tolerance_ms):

    tolerance_samples = int(
        round(tolerance_ms * FS / 1000)
    )

    m = match_peaks(
        ref,
        det,
        tolerance_samples
    )

    tp = len(m["matched_ref_idx"])
    fp = len(m["unmatched_det_idx"])
    fn = len(m["unmatched_ref_idx"])

    sensitivity = (
        tp / (tp + fn) if (tp + fn) > 0 else np.nan
    )

    ppv = (
        tp / (tp + fp) if (tp + fp) > 0 else np.nan
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "sensitivity": sensitivity,
        "PPV": ppv,
        "matching": m
    }


# ------------------------------------------------
# 8. MAIN WINDOW-LEVEL DETECTION AUDIT
# ------------------------------------------------

window_rows = []
unmatched_rows = []
timing_rows = []

# Store reference/detection arrays for downstream plotting.
window_objects = {}

for row_id, row in evaluation.iterrows():

    ds = row["dataset_norm"]
    rec = row["record_norm"]
    ch = int(row["channel_norm"])
    start = int(row["start_norm"])

    ref = row["reference_array"]
    det_raw = row["detected_raw_array"]

    offset = get_offset(ds, ch)

    # Offset convention:
    # detected - reference = estimated offset.
    # Therefore subtract it to obtain corrected detections.
    det_corrected = np.sort(det_raw - offset)

    # Record the status of the reference annotation.
    if len(ref) == 0:
        reference_status = "NO_REFERENCE_BEATS"
    elif len(det_raw) == 0:
        reference_status = "REFERENCE_PRESENT_NO_DETECTIONS"
    else:
        reference_status = "BOTH_PRESENT"

    metadata_ref = row["metadata_reference_count"]
    metadata_det = row["metadata_detection_count"]

    ref_count_mismatch = (
        np.isfinite(metadata_ref) and
        int(metadata_ref) != len(ref)
    )

    det_count_mismatch = (
        np.isfinite(metadata_det) and
        int(metadata_det) != len(det_raw)
    )

    result = {
        "row_id": row_id,
        "dataset": ds,
        "record": rec,
        "channel": ch,
        "group": row["group_norm"],
        "start_idx": start,
        "offset_samples": offset,
        "n_reference": len(ref),
        "n_detected_raw": len(det_raw),
        "n_detected_corrected": len(det_corrected),
        "reference_status": reference_status,
        "reference_count_metadata_mismatch": ref_count_mismatch,
        "detection_count_metadata_mismatch": det_count_mismatch,
        "invalid_fraction": row["invalid_fraction"],
        "n_valid_segments": row["valid_segments"],
        "n_failed_segments": row["failed_segments"]
    }

    for tol in DETECTION_TOLERANCES_MS:

        met = calculate_detection_metrics(
            ref,
            det_corrected,
            tol
        )

        result[f"TP_{tol}ms"] = met["TP"]
        result[f"FP_{tol}ms"] = met["FP"]
        result[f"FN_{tol}ms"] = met["FN"]
        result[f"sensitivity_{tol}ms"] = met["sensitivity"]
        result[f"PPV_{tol}ms"] = met["PPV"]

    window_rows.append(result)

    # Save window arrays for visual inspection.
    window_objects[row_id] = {
        "dataset": ds,
        "record": rec,
        "channel": ch,
        "group": row["group_norm"],
        "start": start,
        "reference": ref,
        "det_raw": det_raw,
        "det_corrected": det_corrected,
        "offset": offset
    }

    # Unmatched beats at the 150 ms comparison tolerance.
    m150 = calculate_detection_metrics(
        ref,
        det_corrected,
        150
    )["matching"]

    for idx in m150["unmatched_det_idx"]:

        unmatched_rows.append({
            "row_id": row_id,
            "dataset": ds,
            "record": rec,
            "channel": ch,
            "group": row["group_norm"],
            "kind": "unmatched_detection",
            "sample_window": int(m150["det"][idx]),
            "sample_global": int(start + m150["det"][idx]),
            "time_global_sec": (start + m150["det"][idx]) / FS
        })

    for idx in m150["unmatched_ref_idx"]:

        unmatched_rows.append({
            "row_id": row_id,
            "dataset": ds,
            "record": rec,
            "channel": ch,
            "group": row["group_norm"],
            "kind": "missed_reference",
            "sample_window": int(m150["ref"][idx]),
            "sample_global": int(start + m150["ref"][idx]),
            "time_global_sec": (start + m150["ref"][idx]) / FS
        })

    # Residual timing using strict 50 ms matching.
    m50 = calculate_detection_metrics(
        ref,
        det_corrected,
        50
    )["matching"]

    for ri, di in zip(
        m50["matched_ref_idx"],
        m50["matched_det_idx"]
    ):

        residual_samples = int(
            m50["det"][di] - m50["ref"][ri]
        )

        timing_rows.append({
            "row_id": row_id,
            "dataset": ds,
            "record": rec,
            "channel": ch,
            "group": row["group_norm"],
            "residual_samples": residual_samples,
            "residual_ms": residual_samples / FS * 1000
        })


window_metrics = pd.DataFrame(window_rows)
unmatched_df = pd.DataFrame(unmatched_rows)
timing_df = pd.DataFrame(timing_rows)

window_metrics.to_csv(
    OUT / "window_detection_metrics.csv",
    index=False
)

unmatched_df.to_csv(
    OUT / "unmatched_beats_150ms.csv",
    index=False
)

timing_df.to_csv(
    OUT / "residual_timing_errors_50ms.csv",
    index=False
)

print("\nReference status counts:")
display(
    window_metrics.groupby(
        ["dataset", "group", "channel", "reference_status"]
    ).size().reset_index(name="windows")
)


# ------------------------------------------------
# 9. REFERENCE ARRAY / METADATA CONSISTENCY
# ------------------------------------------------

consistency = window_metrics[
    window_metrics["reference_count_metadata_mismatch"] |
    window_metrics["detection_count_metadata_mismatch"]
].copy()

consistency.to_csv(
    OUT / "array_metadata_count_mismatches.csv",
    index=False
)

print("\nArray/metadata count mismatches:", len(consistency))


# ------------------------------------------------
# 10. RR INTERVAL AGREEMENT
# ------------------------------------------------

rr_rows = []

for row_id, obj in window_objects.items():

    ref = obj["reference"]
    det_corrected = obj["det_corrected"]

    ds = obj["dataset"]
    rec = obj["record"]
    ch = obj["channel"]
    group = obj["group"]

    if len(ref) < 2:
        for tol in RR_TOLERANCES_MS:
            rr_rows.append({
                "row_id": row_id,
                "dataset": ds,
                "record": rec,
                "channel": ch,
                "group": group,
                "tolerance_ms": tol,
                "eligible_reference_RR": 0,
                "matched_eligible_RR": 0,
                "RR_coverage": np.nan,
                "RR_MAE_ms": np.nan,
                "RR_RMSE_ms": np.nan,
                "RR_bias_ms": np.nan,
                "reference_RMSSD_ms": np.nan,
                "detected_RMSSD_ms": np.nan,
                "successive_RR_pairs": 0
            })
        continue

    ref_rr = np.diff(ref) / FS

    eligible_indices = np.where(
        (ref_rr >= MIN_RR_S) &
        (ref_rr <= MAX_RR_S)
    )[0]

    n_eligible = len(eligible_indices)

    for tol in RR_TOLERANCES_MS:

        tolerance_samples = int(
            round(tol * FS / 1000)
        )

        matching = match_peaks(
            ref,
            det_corrected,
            tolerance_samples
        )

        matched_map = {
            int(ri): int(di)
            for ri, di in zip(
                matching["matched_ref_idx"],
                matching["matched_det_idx"]
            )
        }

        # Map original RR index -> (reference RR, detected RR).
        # The index remains the original reference interval index.
        rr_by_index = {}

        for k in eligible_indices:

            # Both endpoints must have matched detections.
            if k not in matched_map or (k + 1) not in matched_map:
                continue

            ref_rr_k = (ref[k + 1] - ref[k]) / FS

            d0 = matching["det"][matched_map[k]]
            d1 = matching["det"][matched_map[k + 1]]

            det_rr_k = (d1 - d0) / FS

            if not (MIN_RR_S <= det_rr_k <= MAX_RR_S):
                continue

            rr_by_index[int(k)] = (
                float(ref_rr_k),
                float(det_rr_k)
            )

        matched_indices = sorted(rr_by_index.keys())

        ref_values = np.asarray(
            [rr_by_index[k][0] for k in matched_indices],
            dtype=float
        )

        det_values = np.asarray(
            [rr_by_index[k][1] for k in matched_indices],
            dtype=float
        )

        n_matched = len(matched_indices)

        if n_matched:

            errors = det_values - ref_values

            mae = float(np.mean(np.abs(errors)))
            rmse = float(np.sqrt(np.mean(errors ** 2)))
            bias = float(np.mean(errors))

        else:

            mae = np.nan
            rmse = np.nan
            bias = np.nan

        # Calculate RMSSD only from adjacent original RR intervals.
        successive_ref_differences = []
        successive_det_differences = []

        n_successive = 0

        for k in matched_indices:

            if (k + 1) not in rr_by_index:
                continue

            ref_a, det_a = rr_by_index[k]
            ref_b, det_b = rr_by_index[k + 1]

            successive_ref_differences.append(ref_b - ref_a)
            successive_det_differences.append(det_b - det_a)

            n_successive += 1

        if n_successive:

            rmssd_ref = float(
                np.sqrt(
                    np.mean(
                        np.square(successive_ref_differences)
                    )
                )
            )

            rmssd_det = float(
                np.sqrt(
                    np.mean(
                        np.square(successive_det_differences)
                    )
                )
            )

        else:

            rmssd_ref = np.nan
            rmssd_det = np.nan

        rr_rows.append({
            "row_id": row_id,
            "dataset": ds,
            "record": rec,
            "channel": ch,
            "group": group,
            "tolerance_ms": tol,
            "eligible_reference_RR": n_eligible,
            "matched_eligible_RR": n_matched,
            "RR_coverage": (
                n_matched / n_eligible
                if n_eligible > 0 else np.nan
            ),
            "RR_MAE_ms": mae * 1000 if np.isfinite(mae) else np.nan,
            "RR_RMSE_ms": rmse * 1000 if np.isfinite(rmse) else np.nan,
            "RR_bias_ms": bias * 1000 if np.isfinite(bias) else np.nan,
            "reference_RMSSD_ms": (
                rmssd_ref * 1000 if np.isfinite(rmssd_ref) else np.nan
            ),
            "detected_RMSSD_ms": (
                rmssd_det * 1000 if np.isfinite(rmssd_det) else np.nan
            ),
            "successive_RR_pairs": n_successive
        })


rr_df = pd.DataFrame(rr_rows)

rr_df.to_csv(
    OUT / "rr_agreement_25_50ms.csv",
    index=False
)

print("\nRR windows by group/channel/tolerance:")
display(
    rr_df.groupby(
        ["dataset", "group", "channel", "tolerance_ms"]
    ).size().reset_index(name="actual_RR_windows")
)


# ------------------------------------------------
# 11. RR SUMMARY
# ------------------------------------------------

rr_summary = (
    rr_df.groupby(
        ["dataset", "group", "channel", "tolerance_ms"]
    )
    .agg(
        n_windows=("row_id", "nunique"),
        median_RR_coverage=("RR_coverage", "median"),
        mean_RR_coverage=("RR_coverage", "mean"),
        median_RR_MAE_ms=("RR_MAE_ms", "median"),
        median_RR_RMSE_ms=("RR_RMSE_ms", "median"),
        median_RR_bias_ms=("RR_bias_ms", "median"),
        median_reference_RMSSD_ms=("reference_RMSSD_ms", "median"),
        median_detected_RMSSD_ms=("detected_RMSSD_ms", "median"),
        median_successive_RR_pairs=("successive_RR_pairs", "median")
    )
    .reset_index()
)

rr_summary.to_csv(
    OUT / "rr_agreement_summary.csv",
    index=False
)

print("\nRR agreement summary:")
display(rr_summary)


# ------------------------------------------------
# 12. DETECTION SUMMARY
# ------------------------------------------------

pooled_rows = []

for (ds, group, ch), g in window_metrics.groupby(
    ["dataset", "group", "channel"]
):

    row = {
        "dataset": ds,
        "group": group,
        "channel": ch,
        "n_windows": len(g),
        "n_windows_with_reference": int(
            (g["n_reference"] > 0).sum()
        ),
        "n_windows_without_reference": int(
            (g["n_reference"] == 0).sum()
        )
    }

    for tol in DETECTION_TOLERANCES_MS:

        tp = g[f"TP_{tol}ms"].sum()
        fp = g[f"FP_{tol}ms"].sum()
        fn = g[f"FN_{tol}ms"].sum()

        # Only pooled detection statistics where references exist.
        # Empty-reference windows are reported separately.
        g_valid = g[g["n_reference"] > 0]

        tp_valid = g_valid[f"TP_{tol}ms"].sum()
        fp_valid = g_valid[f"FP_{tol}ms"].sum()
        fn_valid = g_valid[f"FN_{tol}ms"].sum()

        row[f"TP_{tol}ms"] = tp_valid
        row[f"FP_{tol}ms"] = fp_valid
        row[f"FN_{tol}ms"] = fn_valid

        row[f"sensitivity_{tol}ms"] = (
            tp_valid / (tp_valid + fn_valid)
            if tp_valid + fn_valid else np.nan
        )

        row[f"PPV_{tol}ms"] = (
            tp_valid / (tp_valid + fp_valid)
            if tp_valid + fp_valid else np.nan
        )

    row["median_window_sensitivity_150ms"] = (
        g.loc[g["n_reference"] > 0, "sensitivity_150ms"].median()
    )

    row["median_window_PPV_150ms"] = (
        g.loc[g["n_reference"] > 0, "PPV_150ms"].median()
    )

    pooled_rows.append(row)


pooled = pd.DataFrame(pooled_rows)

pooled.to_csv(
    OUT / "pooled_detection_summary.csv",
    index=False
)

print("\nPooled detection summary:")
display(pooled)


# ------------------------------------------------
# 13. TIMING ERROR SUMMARY
# ------------------------------------------------

if len(timing_df):

    timing_summary = (
        timing_df.groupby(["dataset", "group", "channel"])
        .agg(
            n_matched=("residual_ms", "size"),
            mean_residual_ms=("residual_ms", "mean"),
            median_residual_ms=("residual_ms", "median"),
            median_absolute_error_ms=(
                "residual_ms",
                lambda x: np.median(np.abs(x))
            ),
            p95_absolute_error_ms=(
                "residual_ms",
                lambda x: np.percentile(np.abs(x), 95)
            )
        )
        .reset_index()
    )

else:

    timing_summary = pd.DataFrame()

timing_summary.to_csv(
    OUT / "timing_error_summary.csv",
    index=False
)

print("\nTiming summary:")
display(timing_summary)


# ------------------------------------------------
# 14. PROVISIONAL LONG REFERENCE GAP AUDIT
# ------------------------------------------------

gap_rows = []

for row_id, obj in window_objects.items():

    ref = obj["reference"]

    if len(ref) < 3:
        continue

    rr = np.diff(ref) / FS

    plausible = rr[
        (rr >= MIN_RR_S) &
        (rr <= MAX_RR_S)
    ]

    if len(plausible) == 0:
        continue

    median_plausible_rr = float(np.median(plausible))

    for i, gap in enumerate(rr):

        if (
            gap > GAP_MIN_S and
            gap > GAP_RR_FACTOR * median_plausible_rr
        ):

            gap_rows.append({
                "row_id": row_id,
                "dataset": obj["dataset"],
                "record": obj["record"],
                "channel": obj["channel"],
                "group": obj["group"],
                "gap_start_sample_window": int(ref[i]),
                "gap_end_sample_window": int(ref[i + 1]),
                "gap_seconds": float(gap),
                "median_plausible_RR_seconds": median_plausible_rr,
                "gap_to_median_ratio": (
                    gap / median_plausible_rr
                ),
                "classification": "suspected_reference_gap_unverified"
            })


gaps = pd.DataFrame(gap_rows)

gaps.to_csv(
    OUT / "suspected_reference_gaps.csv",
    index=False
)

print("\nSuspected reference gaps:", len(gaps))


# ------------------------------------------------
# 15. RECORD-LEVEL POSITIVE VS DISTANT-NEGATIVE
# ------------------------------------------------

# Aggregate channels within each record.
# Each record contributes one observation per group.

record_metrics = (
    window_metrics.groupby(
        ["dataset", "record", "group"]
    )
    .agg(
        n_windows=("row_id", "size"),
        windows_with_reference=("n_reference",
                                lambda x: int((x > 0).sum())),
        TP=("TP_150ms", "sum"),
        FP=("FP_150ms", "sum"),
        FN=("FN_150ms", "sum")
    )
    .reset_index()
)

record_metrics["sensitivity"] = (
    record_metrics["TP"] /
    (record_metrics["TP"] + record_metrics["FN"]).replace(0, np.nan)
)

record_metrics["PPV"] = (
    record_metrics["TP"] /
    (record_metrics["TP"] + record_metrics["FP"]).replace(0, np.nan)
)

record_metrics.to_csv(
    OUT / "record_level_detection_metrics.csv",
    index=False
)

positive_labels = [
    x for x in record_metrics["group"].unique()
    if x == "positive" or "positive" in x
]

negative_labels = [
    x for x in record_metrics["group"].unique()
    if x == "distant_negative" or "distant" in x
]

paired = pd.DataFrame()
paired_stats = pd.DataFrame()

if positive_labels and negative_labels:

    pos = record_metrics[
        record_metrics["group"].isin(positive_labels)
    ].set_index(["dataset", "record"])

    neg = record_metrics[
        record_metrics["group"].isin(negative_labels)
    ].set_index(["dataset", "record"])

    pos = pos[
        ["sensitivity", "PPV"]
    ].rename(columns={
        "sensitivity": "positive_sensitivity",
        "PPV": "positive_PPV"
    })

    neg = neg[
        ["sensitivity", "PPV"]
    ].rename(columns={
        "sensitivity": "negative_sensitivity",
        "PPV": "negative_PPV"
    })

    paired = pos.join(neg, how="inner").reset_index()

    paired["sensitivity_difference"] = (
        paired["positive_sensitivity"] -
        paired["negative_sensitivity"]
    )

    paired["PPV_difference"] = (
        paired["positive_PPV"] -
        paired["negative_PPV"]
    )

    paired.to_csv(
        OUT / "within_record_positive_negative_comparison.csv",
        index=False
    )

    stats_rows = []

    for metric in [
        "sensitivity_difference",
        "PPV_difference"
    ]:

        values = paired[metric].dropna().values

        if len(values) >= 5 and np.any(values != 0):

            try:
                stat, p = wilcoxon(values)
            except Exception:
                stat, p = np.nan, np.nan

        else:

            stat, p = np.nan, np.nan

        stats_rows.append({
            "metric": metric,
            "n_records": len(values),
            "median_difference": (
                np.median(values) if len(values) else np.nan
            ),
            "mean_difference": (
                np.mean(values) if len(values) else np.nan
            ),
            "wilcoxon_statistic": stat,
            "wilcoxon_p": p,
            "status": "exploratory"
        })

    paired_stats = pd.DataFrame(stats_rows)

    paired_stats.to_csv(
        OUT / "within_record_paired_statistics.csv",
        index=False
    )

print("\nWithin-record comparison:")
display(paired)

print("\nPaired statistics:")
display(paired_stats)


# ------------------------------------------------
# 16. ALL 20 VF RECORDS: ANNOTATION AVAILABILITY
# ------------------------------------------------

# This is a record-coverage audit, not a change to the
# modelling cohort.

sddb_evaluation = evaluation[
    evaluation["dataset_norm"] == "SDDB"
]

records_in_validation = set(
    sddb_evaluation["record_norm"].unique()
)

coverage = pd.DataFrame({
    "record": EXPECTED_VF_RECORDS
})

coverage["represented_in_evaluation"] = (
    coverage["record"].isin(records_in_validation)
)

coverage["has_nonempty_reference_window"] = coverage["record"].map(
    sddb_evaluation.groupby("record_norm")["reference_array"].apply(
        lambda s: any(len(x) > 0 for x in s)
    )
).fillna(False)

coverage.to_csv(
    OUT / "SDDB_20_record_annotation_coverage.csv",
    index=False
)

print("\n20-record SDDB cohort coverage:")
display(coverage)

print(
    "\nRecords represented:",
    coverage["represented_in_evaluation"].sum(),
    "/", len(coverage)
)

print(
    "Records with at least one nonempty reference window:",
    coverage["has_nonempty_reference_window"].sum(),
    "/", len(coverage)
)


# ------------------------------------------------
# 17. RECORD 35 SPECIFIC INVESTIGATION
# ------------------------------------------------

record35 = window_metrics[
    (window_metrics["dataset"] == "SDDB") &
    (window_metrics["record"] == "35") &
    (window_metrics["group"] == "positive")
].copy()

record35.to_csv(
    OUT / "record35_positive_reference_investigation.csv",
    index=False
)

print("\nRecord 35 positive windows:")
display(record35[
    [
        "row_id", "channel", "start_idx",
        "n_reference", "n_detected_raw",
        "n_detected_corrected",
        "reference_status",
        "reference_count_metadata_mismatch",
        "detection_count_metadata_mismatch"
    ]
])


# ------------------------------------------------
# 18. RECORD 45 AND 52 INVESTIGATION
# ------------------------------------------------

records_45_52 = window_metrics[
    (window_metrics["dataset"] == "SDDB") &
    (window_metrics["record"].isin(["45", "52"])) &
    (window_metrics["group"] == "positive")
].copy()

records_45_52.to_csv(
    OUT / "record45_52_positive_investigation.csv",
    index=False
)

print("\nRecord 45 and 52 positive windows:")
display(records_45_52[
    [
        "record", "channel", "start_idx",
        "n_reference", "n_detected_corrected",
        "TP_150ms", "FP_150ms", "FN_150ms",
        "sensitivity_150ms", "PPV_150ms"
    ]
])


# ------------------------------------------------
# 19. VISUALISATION
# ------------------------------------------------

# Distribution of PPV and sensitivity among windows with
# at least one reference beat.

valid_reference_windows = window_metrics[
    window_metrics["n_reference"] > 0
]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].hist(
    valid_reference_windows["PPV_150ms"].dropna(),
    bins=20
)
axes[0].set_title("Window-level PPV — 150 ms")
axes[0].set_xlabel("PPV")
axes[0].set_ylabel("Windows")

axes[1].hist(
    valid_reference_windows["sensitivity_150ms"].dropna(),
    bins=20
)
axes[1].set_title("Window-level sensitivity — 150 ms")
axes[1].set_xlabel("Sensitivity")
axes[1].set_ylabel("Windows")

plt.tight_layout()
plt.savefig(
    OUT / "window_metric_distributions.png",
    dpi=160,
    bbox_inches="tight"
)
plt.show()
plt.close()


if len(timing_df):

    plt.figure(figsize=(10, 5))

    plt.hist(
        timing_df["residual_ms"],
        bins=50
    )

    plt.axvline(0, linestyle="--")

    plt.xlabel("Corrected detection minus reference (ms)")
    plt.ylabel("Matched beats")
    plt.title("Residual R-peak timing error — 50 ms matching")

    plt.tight_layout()

    plt.savefig(
        OUT / "residual_timing_distribution.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


# ------------------------------------------------
# 20. SAVE COMPLETE REPORT
# ------------------------------------------------

report = []

report.append("XQRS DETECTOR AUDIT — STEP 2B")
report.append("=" * 65)
report.append("")

report.append(f"Evaluation windows: {len(evaluation)}")
report.append(f"Window metric rows: {len(window_metrics)}")
report.append(f"RR metric rows: {len(rr_df)}")
report.append(f"Unmatched-beat rows: {len(unmatched_df)}")
report.append(f"Timing residual rows: {len(timing_df)}")
report.append(f"Suspected reference gaps: {len(gaps)}")
report.append("")

report.append("Evaluation-window completeness:")
report.append(count_check.to_string(index=False))
report.append("")

report.append("Reference status:")
report.append(
    window_metrics["reference_status"].value_counts().to_string()
)
report.append("")

report.append("Record 35:")
report.append(
    record35[
        ["channel", "start_idx", "n_reference",
         "n_detected_corrected", "reference_status"]
    ].to_string(index=False)
)
report.append("")

report.append("20-record cohort:")
report.append(
    f"Records represented in annotation evaluation: "
    f"{coverage['represented_in_evaluation'].sum()}/20"
)
report.append(
    f"Records with nonempty reference windows: "
    f"{coverage['has_nonempty_reference_window'].sum()}/20"
)
report.append("")

report.append("Interpretation limits:")
report.append(
    "- The primary modelling cohort remains all 20 SDDB VF records."
)
report.append(
    "- Annotation-based detector validation is restricted to records "
    "with usable reference annotations."
)
report.append(
    "- Empty-reference windows are not used to calculate sensitivity "
    "or PPV."
)
report.append(
    "- Unmatched detections in empty-reference windows are not "
    "automatically classified as genuine false positives."
)
report.append(
    "- Matched RR agreement is conditional on successful peak matching."
)
report.append(
    "- Suspected long annotation gaps are not confirmed omissions."
)
report.append(
    "- RR agreement is not equivalent to independent physiological "
    "validation of the ECG detector."
)
report.append(
    "- No final HRV feature generation or model training was performed."
)

with open(OUT / "audit_report.txt", "w") as f:
    f.write("\n".join(report))


# ------------------------------------------------
# 21. FINAL STATUS
# ------------------------------------------------

print("\n" + "=" * 72)
print("STEP 2B AUDIT FINISHED")
print("=" * 72)

print("Evaluation windows:", len(evaluation))
print("Window metrics:", len(window_metrics))
print("RR metrics:", len(rr_df))
print("Timing residuals:", len(timing_df))
print("Annotation coverage:", coverage[
    "has_nonempty_reference_window"
].sum(), "/ 20")

print("\nOutput folder:")
print(OUT)

print("\nV3 preprocessing unchanged.")
print("Step 2A source files unchanged.")
print("Previous Step 2B output unchanged.")
print("No HRV feature dataset generated.")
print("No model training performed.")
