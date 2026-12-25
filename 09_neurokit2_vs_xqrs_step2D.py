"""
Step 2D: NeuroKit2 vs XQRS benchmark.

Extracted verbatim from the project Colab notebook (cells 45).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 45 =====================

# ================================================================
# PHASE 2 — STEP 2D
# NeuroKit2 vs XQRS: independent QRS detector benchmark
#
# Uses:
#   - Frozen V3 processed ECG and invalid masks
#   - Existing 320-window XQRS validation design
#   - Existing reference annotations saved in validation CSV
#
# Does NOT:
#   - Modify V3 preprocessing or annotation files
#   - Train a prediction model
#   - Generate final HRV features
# ================================================================

# [Colab magic, run in a notebook cell] !pip -q install neurokit2

from pathlib import Path
import ast
import re
import warnings
import numpy as np
import pandas as pd
import neurokit2 as nk

warnings.filterwarnings("ignore")

# ----------------------------- PATHS -----------------------------

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

NPZ_DIR = ROOT / "preprocessed_v3" / "SDDB_128Hz"
VALIDATION_FILE = (
    ROOT / "experiments" / "xqrs_validation_windows_v1.csv"
)

OUT_DIR = ROOT / "experiments" / "qrs_detector_benchmark_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 128
WINDOW_SAMPLES = 300 * FS
TOLERANCES_MS = [25, 50, 75, 100, 150]

# XQRS offsets estimated in the previous calibration experiment.
# Do not apply these offsets to NeuroKit2.
XQRS_OFFSETS = {
    ("SDDB", 0): 7,
    ("SDDB", 1): 7,
    ("NSRDB", 0): 2,
    ("NSRDB", 1): 4,
}

# -------------------------- LOAD INDEX ---------------------------

df = pd.read_csv(VALIDATION_FILE)

required = [
    "dataset", "record_id", "channel", "start_idx", "end_idx",
    "validation_role", "window_group", "reference_samples",
    "detected_samples"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing validation columns: {missing}")

df["record_id"] = df["record_id"].astype(str).str.replace(
    r"\.0$", "", regex=True
)
df["channel"] = pd.to_numeric(df["channel"]).astype(int)
df["start_idx"] = pd.to_numeric(df["start_idx"]).astype(int)
df["end_idx"] = pd.to_numeric(df["end_idx"]).astype(int)
df["validation_role"] = (
    df["validation_role"].astype(str).str.strip().str.lower()
)

print("Validation windows:", len(df))
print("\nValidation roles:")
print(df["validation_role"].value_counts(dropna=False))
print("\nDataset/channel distribution:")
print(df.groupby(["dataset", "channel", "validation_role"]).size())

# -------------------------- HELPERS -------------------------------

def parse_samples(value):
    if value is None or (
        isinstance(value, float) and np.isnan(value)
    ):
        return np.array([], dtype=np.int64)

    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=np.int64).ravel()

    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "[]"}:
        return np.array([], dtype=np.int64)

    try:
        return np.asarray(ast.literal_eval(s), dtype=np.int64).ravel()
    except Exception:
        nums = re.findall(r"-?\d+", s)
        return np.asarray([int(v) for v in nums], dtype=np.int64)


def to_local(samples, start_idx, window_len):
    samples = np.asarray(samples, dtype=np.int64).ravel()

    if len(samples) == 0:
        return samples

    # Support absolute or window-relative reference/detection arrays.
    if np.max(samples) >= window_len:
        candidate = samples - int(start_idx)
        if np.all((candidate >= 0) & (candidate < window_len)):
            return candidate

    return samples[(samples >= 0) & (samples < window_len)]


def load_npz(dataset, record_id, channel):
    folder = (
        ROOT / "preprocessed_v3" /
        ("SDDB_128Hz" if dataset.upper() == "SDDB"
         else "NSRDB_128Hz")
    )

    candidates = [
        folder / f"{dataset}_{record_id}_ch{channel}.npz"
    ]

    try:
        rid = int(record_id)
        candidates += [
            folder / f"{dataset}_{rid:03d}_ch{channel}.npz",
            folder / f"{dataset}_{rid}_ch{channel}.npz"
        ]
    except Exception:
        pass

    existing = list(dict.fromkeys(p for p in candidates if p.exists()))

    if len(existing) != 1:
        raise FileNotFoundError(
            f"Expected one NPZ for {dataset} {record_id} ch{channel}; "
            f"found {existing}"
        )

    z = np.load(existing[0])
    signal = np.asarray(z["signal"], dtype=np.float32).squeeze()
    invalid = np.asarray(z["invalid_mask"], dtype=bool).squeeze()

    if signal.ndim != 1 or invalid.ndim != 1:
        raise ValueError(f"Invalid array dimensions: {existing[0]}")

    if len(signal) != len(invalid):
        raise ValueError(f"Signal/mask mismatch: {existing[0]}")

    return signal, invalid


def contiguous_true_segments(valid_mask, min_length=FS * 3):
    """Return [start,end) ranges for contiguous valid samples."""
    valid_mask = np.asarray(valid_mask, dtype=bool)
    changes = np.diff(
        np.r_[False, valid_mask, False].astype(np.int8)
    )
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return [
        (int(s), int(e))
        for s, e in zip(starts, ends)
        if (e - s) >= min_length
    ]


def detect_neurokit(signal, invalid):
    """
    Detect separately within valid contiguous segments.
    Never join detections across invalid gaps.
    """
    valid = ~invalid & np.isfinite(signal)
    segments = contiguous_true_segments(valid)

    all_peaks = []
    failed_segments = 0

    for s, e in segments:
        segment = np.asarray(signal[s:e], dtype=np.float64)

        # Skip nearly flat or unusable segments.
        if len(segment) < FS * 3 or np.std(segment) < 1e-7:
            failed_segments += 1
            continue

        try:
            _, info = nk.ecg_peaks(
                segment,
                sampling_rate=FS,
                method="neurokit",
                correct_artifacts=False
            )

            peaks = np.asarray(
                info.get("ECG_R_Peaks", []),
                dtype=np.int64
            ).ravel()

            peaks = peaks[
                (peaks >= 0) & (peaks < len(segment))
            ]

            if len(peaks):
                all_peaks.extend((peaks + s).tolist())

        except Exception:
            failed_segments += 1

    return np.asarray(sorted(set(all_peaks)), dtype=np.int64), (
        len(segments), failed_segments
    )


def greedy_match(reference, detected, tolerance_samples):
    """
    One-to-one chronological matching.
    Returns TP, FP, FN and signed detection-reference residuals.
    """
    ref = np.sort(np.asarray(reference, dtype=np.int64))
    det = np.sort(np.asarray(detected, dtype=np.int64))

    i = j = 0
    tp = 0
    residuals = []

    while i < len(ref) and j < len(det):
        delta = int(det[j] - ref[i])

        if abs(delta) <= tolerance_samples:
            tp += 1
            residuals.append(delta)
            i += 1
            j += 1
        elif det[j] < ref[i] - tolerance_samples:
            j += 1
        else:
            i += 1

    fp = len(det) - tp
    fn = len(ref) - tp

    return tp, fp, fn, np.asarray(residuals, dtype=np.int64)


def safe_div(a, b):
    return float(a / b) if b else np.nan


# ---------------------- DETECT ALL WINDOWS ------------------------

# Cache one channel file at a time to avoid loading all records
# into memory simultaneously.
nk_detections = {}
window_errors = []

for idx, row in df.iterrows():
    dataset = str(row["dataset"])
    record_id = str(row["record_id"])
    channel = int(row["channel"])
    start = int(row["start_idx"])
    end = int(row["end_idx"])

    key = (dataset, record_id, channel)

    try:
        signal, invalid = load_npz(dataset, record_id, channel)

        if end - start != WINDOW_SAMPLES:
            raise ValueError(
                f"Unexpected window length: {end-start}"
            )

        if start < 0 or end > len(signal):
            raise ValueError("Window outside signal bounds")

        x = signal[start:end]
        bad = invalid[start:end]

        peaks, segment_info = detect_neurokit(x, bad)

        nk_detections[idx] = {
            "peaks": peaks,
            "n_segments": segment_info[0],
            "n_failed_segments": segment_info[1],
            "invalid_fraction": float(np.mean(bad))
        }

    except Exception as e:
        window_errors.append({
            "row_index": idx,
            "dataset": dataset,
            "record_id": record_id,
            "channel": channel,
            "start_idx": start,
            "error": str(e)
        })

    if (len(nk_detections) % 20 == 0) and len(nk_detections):
        print(f"Processed {len(nk_detections)} windows...")

print("\nNeuroKit2 detection completed.")
print("Successful windows:", len(nk_detections))
print("Failed windows:", len(window_errors))

# ------------------ CALIBRATION: NEUROKIT2 ------------------------

# Estimate a separate offset for each dataset/channel using
# calibration windows only. Evaluation data are not used here.

nk_offsets = {}
calibration_summary = []

for (dataset, channel), group in df.groupby(["dataset", "channel"]):
    group = group[
        group["validation_role"].str.contains("calib", na=False)
    ]

    offset_candidates = []

    for idx, row in group.iterrows():
        if idx not in nk_detections:
            continue

        ref = to_local(
            parse_samples(row["reference_samples"]),
            int(row["start_idx"]),
            WINDOW_SAMPLES
        )

        det = nk_detections[idx]["peaks"]

        if len(ref) == 0 or len(det) == 0:
            continue

        # Broad preliminary matching only to estimate timing offset.
        tp, fp, fn, residuals = greedy_match(
            ref, det, int(round(150 * FS / 1000))
        )

        if len(residuals):
            offset_candidates.extend(residuals.tolist())

    if len(offset_candidates):
        # Robust calibration: median detector-minus-reference offset.
        offset = int(np.rint(np.median(offset_candidates)))
        status = "ESTIMATED"
    else:
        offset = 0
        status = "NO_CALIBRATION_MATCHES_DEFAULT_ZERO"

    nk_offsets[(str(dataset), int(channel))] = offset

    calibration_summary.append({
        "dataset": dataset,
        "channel": int(channel),
        "offset_samples": offset,
        "offset_ms": offset * 1000 / FS,
        "n_calibration_residuals": len(offset_candidates),
        "status": status
    })

calibration_df = pd.DataFrame(calibration_summary)
calibration_df.to_csv(
    OUT_DIR / "neurokit_timing_offsets.csv", index=False
)

print("\nNeuroKit2 calibration offsets:")
display(calibration_df)

# ----------------------- EVALUATION -------------------------------

evaluation = df[
    df["validation_role"].str.contains("eval", na=False)
].copy()

if len(evaluation) == 0:
    raise RuntimeError(
        "No evaluation rows found. Inspect validation_role values."
    )

window_results = []

for idx, row in evaluation.iterrows():
    if idx not in nk_detections:
        continue

    dataset = str(row["dataset"])
    record_id = str(row["record_id"])
    channel = int(row["channel"])
    start = int(row["start_idx"])

    ref = to_local(
        parse_samples(row["reference_samples"]),
        start,
        WINDOW_SAMPLES
    )

    xqrs_raw = to_local(
        parse_samples(row["detected_samples"]),
        start,
        WINDOW_SAMPLES
    )

    # XQRS: frozen timing offset from Step 2A.
    xqrs_offset = XQRS_OFFSETS.get((dataset.upper(), channel), 0)
    xqrs_corrected = xqrs_raw - xqrs_offset
    xqrs_corrected = xqrs_corrected[
        (xqrs_corrected >= 0) &
        (xqrs_corrected < WINDOW_SAMPLES)
    ]

    # NeuroKit2: independently calibrated offset.
    nk_offset = nk_offsets.get((dataset, channel), 0)
    nk_raw = nk_detections[idx]["peaks"]
    nk_corrected = nk_raw - nk_offset
    nk_corrected = nk_corrected[
        (nk_corrected >= 0) &
        (nk_corrected < WINDOW_SAMPLES)
    ]

    # Reference-free windows are retained in audit but cannot
    # contribute to reference-based sensitivity/PPV.
    for detector, detected, offset in [
        ("XQRS", xqrs_corrected, xqrs_offset),
        ("NeuroKit2", nk_corrected, nk_offset)
    ]:
        base = {
            "dataset": dataset,
            "record_id": record_id,
            "channel": channel,
            "window_group": row["window_group"],
            "start_idx": start,
            "detector": detector,
            "n_reference": len(ref),
            "n_detected": len(detected),
            "offset_samples": offset,
            "offset_ms": offset * 1000 / FS,
            "invalid_fraction": nk_detections[idx]["invalid_fraction"],
            "n_valid_segments": nk_detections[idx]["n_segments"],
            "n_failed_segments": nk_detections[idx]["n_failed_segments"]
        }

        if len(ref) == 0:
            base.update({
                "reference_status": "NO_REFERENCE_BEATS",
                "tolerance_ms": np.nan,
                "TP": np.nan,
                "FP": np.nan,
                "FN": np.nan,
                "sensitivity": np.nan,
                "PPV": np.nan,
                "F1": np.nan,
                "median_abs_residual_ms": np.nan
            })
            window_results.append(base)
            continue

        for tol_ms in TOLERANCES_MS:
            tol_samples = int(round(tol_ms * FS / 1000))
            tp, fp, fn, residuals = greedy_match(
                ref, detected, tol_samples
            )

            sensitivity = safe_div(tp, tp + fn)
            ppv = safe_div(tp, tp + fp)
            f1 = (
                2 * sensitivity * ppv / (sensitivity + ppv)
                if np.isfinite(sensitivity)
                and np.isfinite(ppv)
                and (sensitivity + ppv) > 0
                else np.nan
            )

            base_row = base.copy()
            base_row.update({
                "reference_status": "REFERENCE_PRESENT",
                "tolerance_ms": tol_ms,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "sensitivity": sensitivity,
                "PPV": ppv,
                "F1": f1,
                "median_abs_residual_ms": (
                    float(np.median(np.abs(residuals))) * 1000 / FS
                    if len(residuals) else np.nan
                )
            })

            window_results.append(base_row)

window_df = pd.DataFrame(window_results)
window_df.to_csv(
    OUT_DIR / "per_window_detector_metrics.csv", index=False
)

# ---------------------- POOLED METRICS ----------------------------

valid = window_df[
    (window_df["reference_status"] == "REFERENCE_PRESENT") &
    window_df["tolerance_ms"].notna()
].copy()

pooled_rows = []

group_cols = ["dataset", "window_group", "channel", "detector",
              "tolerance_ms"]

for keys, g in valid.groupby(group_cols):
    dataset, group, channel, detector, tol = keys

    tp = int(g["TP"].sum())
    fp = int(g["FP"].sum())
    fn = int(g["FN"].sum())

    sensitivity = safe_div(tp, tp + fn)
    ppv = safe_div(tp, tp + fp)
    f1 = (
        2 * sensitivity * ppv / (sensitivity + ppv)
        if np.isfinite(sensitivity)
        and np.isfinite(ppv)
        and (sensitivity + ppv) > 0
        else np.nan
    )

    pooled_rows.append({
        "dataset": dataset,
        "window_group": group,
        "channel": channel,
        "detector": detector,
        "tolerance_ms": tol,
        "n_evaluation_windows": int(g["start_idx"].nunique()),
        "n_windows_with_reference": int(
            g.loc[g["n_reference"] > 0, "start_idx"].nunique()
        ),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "sensitivity": sensitivity,
        "PPV": ppv,
        "F1": f1,
        "median_window_sensitivity": g["sensitivity"].median(),
        "median_window_PPV": g["PPV"].median()
    })

pooled_df = pd.DataFrame(pooled_rows)
pooled_df.to_csv(
    OUT_DIR / "pooled_detector_metrics.csv", index=False
)

# -------------------- PAIRED DETECTOR COMPARISON ------------------

# Compare XQRS and NeuroKit2 on the exact same evaluation windows.
# The primary comparison tolerance is 50 ms.
paired_source = valid[valid["tolerance_ms"] == 50].copy()

index_cols = [
    "dataset", "record_id", "channel", "window_group", "start_idx"
]

paired_rows = []

for keys, g in paired_source.groupby(index_cols):
    if set(g["detector"]) != {"XQRS", "NeuroKit2"}:
        continue

    x = g[g["detector"] == "XQRS"].iloc[0]
    n = g[g["detector"] == "NeuroKit2"].iloc[0]

    paired_rows.append({
        **dict(zip(index_cols, keys)),
        "XQRS_sensitivity": x["sensitivity"],
        "NeuroKit2_sensitivity": n["sensitivity"],
        "sensitivity_difference_NK_minus_XQRS":
            n["sensitivity"] - x["sensitivity"],
        "XQRS_PPV": x["PPV"],
        "NeuroKit2_PPV": n["PPV"],
        "PPV_difference_NK_minus_XQRS":
            n["PPV"] - x["PPV"],
        "XQRS_FP": x["FP"],
        "NeuroKit2_FP": n["FP"],
        "XQRS_FN": x["FN"],
        "NeuroKit2_FN": n["FN"]
    })

paired_df = pd.DataFrame(paired_rows)
paired_df.to_csv(
    OUT_DIR / "paired_detector_comparison_50ms.csv",
    index=False
)

# -------------------------- AUDIT FILES ---------------------------

pd.DataFrame(window_errors).to_csv(
    OUT_DIR / "window_processing_errors.csv", index=False
)

# Reference-free windows, separately documented.
no_reference = window_df[
    window_df["reference_status"] == "NO_REFERENCE_BEATS"
].copy()

no_reference.to_csv(
    OUT_DIR / "windows_without_reference_beats.csv", index=False
)

# ----------------------------- REPORT ----------------------------

print("\n" + "=" * 70)
print("PHASE 2 — STEP 2D COMPLETED")
print("=" * 70)

print("Validation windows:", len(df))
print("Evaluation windows:", len(evaluation))
print("NeuroKit2 successful windows:", len(nk_detections))
print("Processing failures:", len(window_errors))
print("Evaluation rows without reference beats:", len(no_reference))
print("Paired 50 ms comparisons:", len(paired_df))

print("\nPOOLED DETECTOR METRICS")
display(
    pooled_df.sort_values(
        ["dataset", "window_group", "channel",
         "tolerance_ms", "detector"]
    )
)

print("\nPAIRED 50 ms COMPARISON")
display(paired_df.head(30))

print("\nNEUROKIT2 OFFSETS")
display(calibration_df)

print("\nOutput folder:")
print(OUT_DIR)

print("\nFiles:")
for p in sorted(OUT_DIR.glob("*")):
    print("-", p.name)

print("\nIMPORTANT INTERPRETATION RULES:")
print("1. 50 ms is the primary timing comparison; 150 ms is supplementary.")
print("2. Windows without reference beats are not scored for sensitivity/PPV.")
print("3. Calibration offsets were estimated without evaluation windows.")
print("4. Channels remain separate.")
print("5. This benchmark does not yet authorize final HRV extraction.")
