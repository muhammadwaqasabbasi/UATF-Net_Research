"""
Step 2A: annotation-based XQRS R-peak detector validation.

Extracted verbatim from the project Colab notebook (cells 35).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 35 =====================

# ================================================================
# PHASE 2 — STEP 2A
# ANNOTATION-BASED R-PEAK DETECTOR VALIDATION
#
# Detector: WFDB XQRS
# Reference: SDDB / NSRDB .atr annotations
# Evaluation tolerance: 150 ms
#
# SDDB annotation timeline: 250 Hz -> 128 Hz
# NSRDB annotation timeline: 128 Hz
#
# Timing offset:
#   Estimated on calibration windows only.
#   Frozen and applied to separate evaluation windows.
#
# Outputs:
#   experiments/xqrs_validation_windows_v1.csv
#   experiments/xqrs_validation_metrics_v1.csv
#   experiments/xqrs_timing_offsets_v1.csv
#   experiments/xqrs_validation_summary_v1.txt
#
# No model training. No V3 modification.
# ================================================================

import os
import sys
import subprocess
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------
# 1. Install/check WFDB
# ---------------------------

if importlib.util.find_spec("wfdb") is None:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "wfdb"
    ])

import wfdb
from wfdb import processing

# ---------------------------
# 2. Configuration
# ---------------------------

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

FS_TARGET = 128

SOURCE_FS = {
    "SDDB": 250,
    "NSRDB": 128
}

EVAL_TOLERANCE_MS = 150
OFFSET_CALIBRATION_TOLERANCE_MS = 500

# Four windows per record/channel/group:
# one calibration + up to three evaluation windows.
WINDOWS_PER_RECORD_GROUP_CHANNEL = 4

RANDOM_SEED = 2026

INDEX_FILES = {
    "SDDB_positive": (
        ROOT / "metadata_v3" /
        "SDDB_positive_window_index_v3.csv"
    ),
    "SDDB_distant_negative": (
        ROOT / "metadata_v3" /
        "SDDB_distant_negative_window_index_v3.csv"
    ),
    "NSRDB_control": (
        ROOT / "metadata_v3" /
        "NSRDB_control_window_index_v3.csv"
    )
}

OUTPUT_DIR = ROOT / "experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------
# 3. Helpers
# ---------------------------

def resolve_column(df, candidates, description):
    lookup = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Cannot find {description} column. "
        f"Available columns: {list(df.columns)}"
    )


def parse_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


def norm_record(value):
    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


def load_index(path, dataset, window_type):
    df = pd.read_csv(path)

    record_col = resolve_column(
        df,
        ["record_id", "record", "record_name", "record_number"],
        "record ID"
    )

    channel_col = resolve_column(
        df,
        ["channel", "channel_id", "lead", "channel_number"],
        "channel"
    )

    start_col = resolve_column(
        df,
        ["start_idx", "start_index", "start_sample",
         "start_sample_idx", "window_start"],
        "start index"
    )

    end_col = resolve_column(
        df,
        ["end_idx", "end_index", "end_sample",
         "end_sample_idx", "window_end"],
        "end index"
    )

    eligibility_col = None

    for candidate in [
        "eligible", "channel_eligible",
        "quality_eligible", "window_eligible"
    ]:
        if candidate in [str(c).lower() for c in df.columns]:
            eligibility_col = resolve_column(
                df, [candidate], "eligibility"
            )
            break

    if eligibility_col is not None:
        df = df[
            df[eligibility_col].apply(parse_bool)
        ].copy()

    df["record_id_norm"] = df[record_col].apply(norm_record)
    df["channel_norm"] = pd.to_numeric(
        df[channel_col], errors="raise"
    ).astype(int)
    df["start_idx_norm"] = pd.to_numeric(
        df[start_col], errors="raise"
    ).astype(int)
    df["end_idx_norm"] = pd.to_numeric(
        df[end_col], errors="raise"
    ).astype(int)

    df["dataset"] = dataset
    df["window_type"] = window_type

    return df


# ---------------------------
# 4. Load eligible indexes
# ---------------------------

frames = []

for window_type, path in INDEX_FILES.items():

    if not path.exists():
        raise FileNotFoundError(path)

    dataset = (
        "SDDB" if window_type.startswith("SDDB")
        else "NSRDB"
    )

    frames.append(
        load_index(path, dataset, window_type)
    )

windows = pd.concat(frames, ignore_index=True)

# Confirm window lengths.
lengths = (
    windows["end_idx_norm"] -
    windows["start_idx_norm"]
)

if not (lengths == 300 * FS_TARGET).all():
    raise ValueError(
        "Some windows are not exactly 300 seconds."
    )

print("Eligible index rows:", len(windows))
print(windows.groupby(
    ["dataset", "window_type"]
).size())

# ---------------------------
# 5. Find local .atr annotations
# ---------------------------

annotation_roots = [
    ROOT / "datasets" / "SDDB",
    ROOT / "datasets" / "NSRDB"
]

annotation_registry = {}
annotation_inventory = []

for dataset, folder in [
    ("SDDB", annotation_roots[0]),
    ("NSRDB", annotation_roots[1])
]:

    if not folder.exists():
        print("WARNING: dataset folder missing:", folder)
        continue

    for ann_path in folder.rglob("*.atr"):

        record_id = norm_record(ann_path.stem)
        key = (dataset, record_id)

        annotation_registry.setdefault(key, []).append(
            ann_path
        )

        annotation_inventory.append({
            "dataset": dataset,
            "record_id": record_id,
            "annotation_path": str(ann_path)
        })

# Deduplicate identical resolved paths.
for key in list(annotation_registry):
    annotation_registry[key] = list({
        p.resolve() for p in annotation_registry[key]
    })

print("\nAnnotation inventory:")
print("Local .atr files:", len(annotation_inventory))

missing_annotations = []

for dataset, record_id in (
    windows[["dataset", "record_id_norm"]]
    .drop_duplicates()
    .itertuples(index=False, name=None)
):
    paths = annotation_registry.get(
        (dataset, record_id), []
    )

    if len(paths) == 0:
        missing_annotations.append(
            (dataset, record_id, "MISSING")
        )
    elif len(paths) > 1:
        missing_annotations.append(
            (dataset, record_id, "DUPLICATE")
        )

annotation_check = pd.DataFrame(
    missing_annotations,
    columns=["dataset", "record_id", "status"]
)

if len(annotation_check):
    print("\nAnnotation availability issues:")
    display(annotation_check)
else:
    print("All indexed records have exactly one local .atr file.")

# Only records with exactly one annotation file are eligible.
available_keys = {
    key for key, paths in annotation_registry.items()
    if len(paths) == 1
}

windows["annotation_available"] = windows.apply(
    lambda r: (
        r["dataset"], r["record_id_norm"]
    ) in available_keys,
    axis=1
)

windows_available = windows[
    windows["annotation_available"]
].copy()

if windows_available.empty:
    raise RuntimeError(
        "No matching .atr annotations were found. "
        "Check annotation file locations before proceeding."
    )

# ---------------------------
# 6. Read annotation files
# ---------------------------

# Standard WFDB beat annotation symbols.
# These represent beat/QRS annotations, not every annotation type.
BEAT_SYMBOLS = {
    "N", "L", "R", "B",
    "A", "a", "J", "S",
    "V", "r", "F", "e",
    "j", "n", "E", "/",
    "f", "Q", "?"
}

annotation_cache = {}

for dataset, record_id in available_keys:

    ann_path = annotation_registry[
        (dataset, record_id)
    ][0]

    record_base = str(ann_path)[:-4]

    try:
        ann = wfdb.rdann(
            record_base,
            extension="atr"
        )

        source_fs = SOURCE_FS[dataset]

        samples = np.asarray(
            ann.sample, dtype=np.int64
        )

        symbols = np.asarray(
            ann.symbol, dtype=object
        )

        keep = np.array([
            str(s) in BEAT_SYMBOLS
            for s in symbols
        ])

        beat_samples_source = samples[keep]

        # Convert source annotation positions to V3's
        # 128 Hz timeline.
        beat_samples_128 = np.rint(
            beat_samples_source *
            FS_TARGET / source_fs
        ).astype(np.int64)

        beat_samples_128 = np.unique(
            beat_samples_128
        )

        annotation_cache[
            (dataset, record_id)
        ] = {
            "samples_128": beat_samples_128,
            "symbols": symbols[keep],
            "source_fs": source_fs,
            "annotation_path": str(ann_path),
            "n_all_annotations": len(samples),
            "n_beat_annotations": int(keep.sum())
        }

    except Exception as exc:
        print(
            f"ANNOTATION READ ERROR: {dataset} {record_id}: {exc}"
        )

# Remove records whose annotation files could not be read.
readable_keys = set(annotation_cache)

windows_available = windows_available[
    windows_available.apply(
        lambda r: (
            r["dataset"], r["record_id_norm"]
        ) in readable_keys,
        axis=1
    )
].copy()

if windows_available.empty:
    raise RuntimeError(
        "No readable annotation files remain."
    )

print(
    "\nReadable annotation records:",
    len(readable_keys)
)

# ---------------------------
# 7. Deterministic sampling
# ---------------------------

rng = np.random.default_rng(RANDOM_SEED)

sampled_groups = []

group_columns = [
    "dataset",
    "window_type",
    "record_id_norm",
    "channel_norm"
]

for _, group in windows_available.groupby(
    group_columns,
    sort=True
):

    group = group.sort_values(
        "start_idx_norm"
    ).copy()

    n = min(
        WINDOWS_PER_RECORD_GROUP_CHANNEL,
        len(group)
    )

    if len(group) > n:
        chosen_positions = np.sort(
            rng.choice(
                len(group),
                size=n,
                replace=False
            )
        )

        group = group.iloc[
            chosen_positions
        ].copy()

    # First selected window is calibration.
    # Remaining selected windows are evaluation.
    group["validation_role"] = "evaluation"

    if len(group):
        group.iloc[
            0,
            group.columns.get_loc("validation_role")
        ] = "calibration"

    sampled_groups.append(group)

sampled = pd.concat(
    sampled_groups,
    ignore_index=True
)

print("\nSampled validation windows:")
print(sampled.groupby(
    ["dataset", "window_type", "validation_role"]
).size())

# ---------------------------
# 8. Signal file lookup
# ---------------------------

def locate_npz(dataset, record_id, channel):
    folder = (
        ROOT / "preprocessed_v3" /
        f"{dataset}_128Hz"
    )

    candidates = [
        folder / f"{dataset}_{record_id}_ch{channel}.npz",
        folder / f"{dataset}_{int(record_id):03d}_ch{channel}.npz"
    ]

    found = list({
        p.resolve()
        for p in candidates
        if p.exists()
    })

    if len(found) == 0:
        raise FileNotFoundError(
            f"No NPZ: {dataset}, {record_id}, ch{channel}"
        )

    if len(found) > 1:
        raise RuntimeError(
            f"Ambiguous NPZ paths: {found}"
        )

    return found[0]


# ---------------------------
# 9. XQRS detection on valid segments
# ---------------------------

def contiguous_segments(valid_mask):
    changes = np.diff(
        np.r_[False, valid_mask, False].astype(np.int8)
    )

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return list(zip(starts, ends))


def detect_xqrs_window(signal, invalid_mask):
    """
    XQRS runs independently on each valid segment.
    It never bridges invalid gaps.
    """
    all_peaks = []
    segment_count = 0
    failed_segments = 0

    valid_mask = ~np.asarray(
        invalid_mask, dtype=bool
    )

    for seg_start, seg_end in contiguous_segments(
        valid_mask
    ):

        segment = np.asarray(
            signal[seg_start:seg_end],
            dtype=np.float64
        )

        if len(segment) < 5 * FS_TARGET:
            continue

        if not np.isfinite(segment).all():
            continue

        segment_count += 1

        try:
            xqrs = processing.XQRS(
                sig=segment,
                fs=FS_TARGET
            )

            xqrs.detect(
                learn=True,
                verbose=False
            )

            peaks = np.asarray(
                xqrs.qrs_inds,
                dtype=np.int64
            )

            if len(peaks):
                all_peaks.extend(
                    (peaks + seg_start).tolist()
                )

        except Exception:
            failed_segments += 1

    all_peaks = np.asarray(
        sorted(all_peaks),
        dtype=np.int64
    )

    return all_peaks, {
        "n_valid_segments": segment_count,
        "n_failed_segments": failed_segments,
        "n_detected_peaks": len(all_peaks)
    }


# ---------------------------
# 10. Annotation references for each window
# ---------------------------

def get_reference_beats(
    dataset,
    record_id,
    start,
    end,
    invalid_mask
):
    ann = annotation_cache[
        (dataset, record_id)
    ]

    global_samples = ann["samples_128"]

    selected = global_samples[
        (global_samples >= start) &
        (global_samples < end)
    ]

    local_samples = selected - start

    # Exclude reference beats falling on invalid samples.
    valid_reference = (
        (local_samples >= 0) &
        (local_samples < len(invalid_mask))
    )

    local_samples = local_samples[
        valid_reference
    ]

    if len(local_samples):
        valid_at_beat = ~invalid_mask[
            local_samples
        ]

        local_samples = local_samples[
            valid_at_beat
        ]

    return np.asarray(
        local_samples,
        dtype=np.int64
    )


# ---------------------------
# 11. One-to-one matching for offset estimation
# ---------------------------

def one_to_one_pairs(
    reference,
    detected,
    tolerance_samples
):
    """
    Greedy nearest one-to-one matching.

    Returns matched reference and detection arrays.
    Each reference and detection can be used only once.
    """
    reference = np.asarray(
        reference, dtype=np.int64
    )

    detected = np.asarray(
        detected, dtype=np.int64
    )

    reference = np.sort(reference)
    detected = np.sort(detected)

    used_ref = set()
    pairs = []

    for det in detected:

        if len(reference) == 0:
            break

        distances = np.abs(
            reference - det
        )

        order = np.argsort(distances)

        for idx in order:

            if idx in used_ref:
                continue

            if distances[idx] <= tolerance_samples:
                used_ref.add(int(idx))
                pairs.append(
                    (int(reference[idx]), int(det))
                )
                break

    if not pairs:
        return (
            np.array([], dtype=int),
            np.array([], dtype=int)
        )

    pairs = np.asarray(pairs, dtype=int)

    return pairs[:, 0], pairs[:, 1]


# ---------------------------
# 12. Load and detect sampled windows
# ---------------------------

window_results = []

for i, row in sampled.iterrows():

    dataset = row["dataset"]
    record_id = row["record_id_norm"]
    channel = int(row["channel_norm"])

    start = int(row["start_idx_norm"])
    end = int(row["end_idx_norm"])

    npz_path = locate_npz(
        dataset, record_id, channel
    )

    with np.load(
        npz_path, allow_pickle=False
    ) as z:

        signal_full = np.asarray(
            z["signal"], dtype=np.float64
        )

        invalid_full = np.asarray(
            z["invalid_mask"], dtype=bool
        )

        signal = signal_full[start:end].copy()
        invalid_mask = invalid_full[start:end].copy()

    if len(signal) != end - start:
        raise ValueError(
            f"Unexpected signal length: {dataset} {record_id}"
        )

    if len(invalid_mask) != len(signal):
        raise ValueError(
            f"Signal/mask mismatch: {dataset} {record_id}"
        )

    detected, detector_info = detect_xqrs_window(
        signal, invalid_mask
    )

    reference = get_reference_beats(
        dataset,
        record_id,
        start,
        end,
        invalid_mask
    )

    metadata = row.to_dict()

    window_results.append({
        "dataset": dataset,
        "window_type": row["window_type"],
        "record_id": record_id,
        "channel": channel,
        "start_idx": start,
        "end_idx": end,
        "validation_role": row["validation_role"],
        "patient_id": metadata.get("patient_id", np.nan),
        "label": metadata.get("label", np.nan),
        "lead_time_min": metadata.get("lead_time_min", np.nan),
        "prediction_time_sec": metadata.get(
            "prediction_time_sec", np.nan
        ),
        "window_group": metadata.get("window_group", np.nan),
        "vf_onset_time_sec": metadata.get(
            "vf_onset_time_sec", np.nan
        ),
        "n_reference_beats": len(reference),
        "n_detected_beats": len(detected),
        "invalid_sample_fraction": float(
            invalid_mask.mean()
        ),
        "n_valid_segments": detector_info[
            "n_valid_segments"
        ],
        "n_failed_segments": detector_info[
            "n_failed_segments"
        ],
        "reference_samples": reference,
        "detected_samples": detected
    })

    if (len(window_results) % 50) == 0:
        print(
            "Processed sampled windows:",
            len(window_results),
            "/",
            len(sampled)
        )

print(
    "\nDetection completed:",
    len(window_results),
    "sampled windows"
)

# ---------------------------
# 13. Estimate timing offsets
# ---------------------------

offset_calibration_rows = []

offsets = {}

offset_tolerance_samples = int(
    round(
        OFFSET_CALIBRATION_TOLERANCE_MS *
        FS_TARGET / 1000
    )
)

calibration_results = [
    r for r in window_results
    if r["validation_role"] == "calibration"
]

for dataset in ["SDDB", "NSRDB"]:
    for channel in sorted(
        sampled["channel_norm"].unique()
    ):

        all_differences = []
        n_calibration_windows = 0
        n_matched = 0

        for result in calibration_results:

            if (
                result["dataset"] != dataset or
                result["channel"] != channel
            ):
                continue

            ref = result["reference_samples"]
            det = result["detected_samples"]

            ref_matched, det_matched = one_to_one_pairs(
                ref,
                det,
                offset_tolerance_samples
            )

            if len(ref_matched):
                differences = (
                    det_matched - ref_matched
                )

                all_differences.extend(
                    differences.tolist()
                )

                n_matched += len(differences)

            n_calibration_windows += 1

        if len(all_differences) >= 20:
            median_offset = float(
                np.median(all_differences)
            )
            offset_status = "estimated"
        else:
            median_offset = 0.0
            offset_status = (
                "insufficient_calibration_matches"
            )

        offsets[(dataset, channel)] = median_offset

        offset_calibration_rows.append({
            "dataset": dataset,
            "channel": channel,
            "median_offset_samples": median_offset,
            "median_offset_ms": (
                median_offset * 1000 / FS_TARGET
            ),
            "n_calibration_windows": n_calibration_windows,
            "n_matched_beats": n_matched,
            "offset_status": offset_status
        })

offset_df = pd.DataFrame(
    offset_calibration_rows
)

print("\nTiming offsets estimated from calibration windows:")
display(offset_df)

# ---------------------------
# 14. Evaluate separate windows
# ---------------------------

evaluation_rows = []

tolerance_samples = int(
    round(
        EVAL_TOLERANCE_MS *
        FS_TARGET / 1000
    )
)

for result in window_results:

    if result["validation_role"] != "evaluation":
        continue

    dataset = result["dataset"]
    channel = result["channel"]

    reference = result["reference_samples"]
    detected = result["detected_samples"]

    offset = offsets.get(
        (dataset, channel), 0.0
    )

    # If detected - reference = offset,
    # subtract offset from detected samples.
    corrected_detected = np.rint(
        detected - offset
    ).astype(np.int64)

    corrected_detected = np.unique(
        corrected_detected
    )

    # WFDB annotation comparison.
    # The Comparator uses one-to-one matching.
    if len(reference) and len(corrected_detected):

        comparator = processing.compare_annotations(
            ref_sample=np.asarray(
                reference, dtype=np.int64
            ),
            test_sample=np.asarray(
                corrected_detected, dtype=np.int64
            ),
            window_width=tolerance_samples
        )

        comparator.compare()

        tp = int(comparator.tp)
        fp = int(comparator.fp)
        fn = int(comparator.fn)

        sensitivity = float(
            comparator.sensitivity
        )

        ppv = float(
            comparator.positive_predictivity
        )

    else:
        # Explicit handling for empty detection/reference sets.
        tp = 0
        fp = len(corrected_detected)
        fn = len(reference)

        sensitivity = (
            tp / (tp + fn)
            if (tp + fn) > 0 else np.nan
        )

        ppv = (
            tp / (tp + fp)
            if (tp + fp) > 0 else np.nan
        )

    evaluation_rows.append({
        "dataset": dataset,
        "window_type": result["window_type"],
        "record_id": result["record_id"],
        "channel": channel,
        "start_idx": result["start_idx"],
        "end_idx": result["end_idx"],
        "patient_id": result["patient_id"],
        "label": result["label"],
        "lead_time_min": result["lead_time_min"],
        "prediction_time_sec": result[
            "prediction_time_sec"
        ],
        "window_group": result["window_group"],
        "vf_onset_time_sec": result[
            "vf_onset_time_sec"
        ],
        "validation_role": result["validation_role"],
        "n_reference_beats": len(reference),
        "n_detected_beats_raw": len(detected),
        "n_detected_beats_corrected": len(
            corrected_detected
        ),
        "timing_offset_samples": offset,
        "timing_offset_ms": (
            offset * 1000 / FS_TARGET
        ),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "sensitivity": sensitivity,
        "positive_predictivity": ppv,
        "n_valid_segments": result["n_valid_segments"],
        "n_failed_segments": result["n_failed_segments"],
        "invalid_sample_fraction": result[
            "invalid_sample_fraction"
        ]
    })

metrics_windows = pd.DataFrame(
    evaluation_rows
)

if metrics_windows.empty:
    raise RuntimeError(
        "No evaluation windows available. "
        "Increase the sampling count or inspect index groups."
    )

# ---------------------------
# 15. Aggregate metrics
# ---------------------------

def aggregate_metrics(group):
    TP = int(group["TP"].sum())
    FP = int(group["FP"].sum())
    FN = int(group["FN"].sum())

    sensitivity = (
        TP / (TP + FN)
        if (TP + FN) > 0 else np.nan
    )

    ppv = (
        TP / (TP + FP)
        if (TP + FP) > 0 else np.nan
    )

    return pd.Series({
        "n_windows": len(group),
        "n_records": group["record_id"].nunique(),
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "sensitivity": sensitivity,
        "positive_predictivity": ppv,
        "median_window_sensitivity": group[
            "sensitivity"
        ].median(),
        "median_window_ppv": group[
            "positive_predictivity"
        ].median(),
        "mean_invalid_sample_fraction": group[
            "invalid_sample_fraction"
        ].mean(),
        "failed_segment_count": group[
            "n_failed_segments"
        ].sum()
    })


metrics_df = (
    metrics_windows
    .groupby(
        ["dataset", "window_type", "channel"],
        dropna=False
    )
    .apply(aggregate_metrics)
    .reset_index()
)

# ---------------------------
# 16. Save all results
# ---------------------------

def serialise_array(x):
    return ",".join(map(str, np.asarray(x).tolist()))


window_export = []

for result in window_results:

    window_export.append({
        key: (
            serialise_array(value)
            if key in {
                "reference_samples",
                "detected_samples"
            }
            else value
        )
        for key, value in result.items()
    })

window_export_df = pd.DataFrame(
    window_export
)

window_export_path = (
    OUTPUT_DIR /
    "xqrs_validation_windows_v1.csv"
)

metrics_path = (
    OUTPUT_DIR /
    "xqrs_validation_metrics_v1.csv"
)

offset_path = (
    OUTPUT_DIR /
    "xqrs_timing_offsets_v1.csv"
)

window_export_df.to_csv(
    window_export_path,
    index=False
)

metrics_df.to_csv(
    metrics_path,
    index=False
)

offset_df.to_csv(
    offset_path,
    index=False
)

# ---------------------------
# 17. Summary report
# ---------------------------

summary_lines = []

summary_lines.append(
    "XQRS ANNOTATION VALIDATION REPORT"
)

summary_lines.append("=" * 65)

summary_lines.append(
    f"WFDB version: {getattr(wfdb, '__version__', 'unknown')}"
)

summary_lines.append(
    f"Total eligible indexed windows: {len(windows)}"
)

summary_lines.append(
    f"Windows with readable annotations: {len(windows_available)}"
)

summary_lines.append(
    f"Sampled windows: {len(window_results)}"
)

summary_lines.append(
    f"Evaluation windows: {len(metrics_windows)}"
)

summary_lines.append(
    f"Evaluation tolerance: {EVAL_TOLERANCE_MS} ms"
)

summary_lines.append(
    "SDDB annotation conversion: 250 Hz -> 128 Hz"
)

summary_lines.append(
    "NSRDB annotation conversion: 128 Hz -> 128 Hz"
)

summary_lines.append(
    "Timing offset estimated on calibration windows only."
)

summary_lines.append(
    "Evaluation metrics use separate evaluation windows."
)

summary_lines.append(
    "\nTiming offsets:"
)

summary_lines.append(
    offset_df.to_string(index=False)
)

summary_lines.append(
    "\nEvaluation metrics:"
)

summary_lines.append(
    metrics_df.to_string(index=False)
)

summary_lines.append(
    "\nIMPORTANT: These results validate XQRS only on the "
    "sampled windows and available annotations."
)

summary_lines.append(
    "They do not establish clinical-grade detector performance."
)

summary_text = "\n".join(summary_lines)

summary_path = (
    OUTPUT_DIR /
    "xqrs_validation_summary_v1.txt"
)

summary_path.write_text(
    summary_text,
    encoding="utf-8"
)

print("\n" + summary_text)

print("\nSaved:")
print(window_export_path)
print(metrics_path)
print(offset_path)
print(summary_path)

print("\nPHASE 2 STEP 2A COMPLETED")
print("No model training was performed.")
