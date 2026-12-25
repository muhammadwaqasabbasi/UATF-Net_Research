"""
Preprocessing V3 (causal 0.5-40 Hz Butterworth, causal polyphase 250->128 Hz, validity masks) and window indexing.

Extracted verbatim from the project Colab notebook (cells 28).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 28 =====================

# ============================================================
# UATF-VF THESIS — PREPROCESSING V3 (CORRECTED)
#
# Objective:
# Early VF prediction using 5-minute ECG history.
#
# Positive timestamps:
#   10–30 minutes before VF onset, inclusive.
#
# Distant-negative timestamps:
#   >= 90 minutes before VF onset, extending back to record start.
#
# NSRDB:
#   Independent control cohort; never mixed into SDDB patient folds.
#
# Key safeguards:
#   1. Causal Butterworth filtering.
#   2. Gain-correct causal 250 -> 128 Hz FIR resampling.
#   3. Globally aligned resampling segments.
#   4. Exact causal FIR support mask (20/21 samples as appropriate).
#   5. Short-gap interpolation only.
#   6. Long missing/clipped gaps split processing segments.
#   7. Filter settling invalidation after segment starts and short gaps.
#   8. Window-level missing/clipping quality.
#   9. Strict patient-level outer-fold assignment.
#  10. Paired-channel eligibility.
#  11. Amplitude sanity test.
#
# This cell creates candidate indexes. It does NOT train a model.
# ============================================================

# [Colab magic, run in a notebook cell] !pip -q install wfdb

import os
import glob
import json
import warnings
import numpy as np
import pandas as pd
import wfdb

from scipy.signal import (
    butter, sosfilt, sosfilt_zi, firwin, upfirdn
)

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

ROOT = os.environ.get(
    "UATF_ROOT",
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

SDDB_DIR = os.path.join(ROOT, "datasets", "SDDB")
NSRDB_DIR = os.path.join(ROOT, "datasets", "NSRDB")

META = os.path.join(ROOT, "metadata")
OUT_META = os.path.join(ROOT, "metadata_v3")

OUT_SDDB = os.path.join(
    ROOT, "preprocessed_v3", "SDDB_128Hz"
)
OUT_NSRDB = os.path.join(
    ROOT, "preprocessed_v3", "NSRDB_128Hz"
)

for folder in [OUT_META, OUT_SDDB, OUT_NSRDB]:
    os.makedirs(folder, exist_ok=True)

ONSET_FILE = os.path.join(
    META, "vf_onset_manifest.csv"
)

CLIP_FILE = os.path.join(
    META, "adc_clipping_intervals.csv"
)

FOLD_FILE = os.path.join(
    META, "patient_level_folds.csv"
)

TARGET_FS = 128
WINDOW_SEC = 300
STEP_SEC = 60
WINDOW_N = WINDOW_SEC * TARGET_FS

MAX_SHORT_GAP_SEC = 0.10
FILTER_TRANSIENT_SEC = 1.0

MAX_INVALID_PERCENT = 1.0
MAX_CLIPPING_PERCENT = 1.0

# Frozen prediction protocol
POSITIVE_LEAD_MIN = 10
POSITIVE_LEAD_MAX = 30

NEG_LEAD_MIN = 90
NEG_LEAD_MAX = None

# ECG filter
LOWCUT = 0.5
HIGHCUT = 40.0
FILTER_ORDER = 4

# SDDB: 250 Hz -> 128 Hz
SOURCE_FS_SDDB = 250
UP = 64
DOWN = 125

assert SOURCE_FS_SDDB * UP == TARGET_FS * DOWN

assert (
    NEG_LEAD_MIN - WINDOW_SEC / 60
    > POSITIVE_LEAD_MAX
), "Distant-negative input windows overlap positive input windows."

# ------------------------------------------------------------
# 2. CHECK REQUIRED FILES
# ------------------------------------------------------------

for path in [ONSET_FILE, CLIP_FILE]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required metadata file not found: {path}"
        )

if not os.path.isdir(SDDB_DIR):
    raise FileNotFoundError(SDDB_DIR)

if not os.path.isdir(NSRDB_DIR):
    raise FileNotFoundError(NSRDB_DIR)

# ------------------------------------------------------------
# 3. LOAD VF ONSET MANIFEST
# ------------------------------------------------------------

onsets = pd.read_csv(ONSET_FILE)

required_onset_cols = {
    "record",
    "fs",
    "signal_samples",
    "vf_onset_sample",
    "onset_within_record"
}

missing = required_onset_cols - set(onsets.columns)

if missing:
    raise ValueError(
        f"Onset manifest missing columns: {sorted(missing)}"
    )


def parse_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


onsets["onset_within_record"] = (
    onsets["onset_within_record"].map(parse_bool)
)

onsets = onsets[
    onsets["onset_within_record"]
].copy()

onsets["record"] = onsets["record"].astype(int)

if onsets["record"].duplicated().any():
    raise ValueError("Duplicate VF record IDs in onset manifest.")

if not (onsets["fs"] == SOURCE_FS_SDDB).all():
    raise ValueError("Unexpected SDDB sampling rate in onset manifest.")

if (onsets["vf_onset_sample"] < 0).any():
    raise ValueError("Negative VF onset sample found.")

if (
    onsets["vf_onset_sample"]
    >= onsets["signal_samples"]
).any():
    raise ValueError("VF onset sample exceeds record length.")

print("VF records:", len(onsets))
print("VF record IDs:", sorted(onsets["record"].tolist()))

# ------------------------------------------------------------
# 4. LOAD CLIPPING INTERVALS
# ------------------------------------------------------------

clip_df = pd.read_csv(CLIP_FILE)

if clip_df.empty:
    raise ValueError(
        "Clipping audit exists but contains no intervals. "
        "Confirm this is intentional before continuing."
    )


def find_col(df, candidates, required=True):
    lookup = {
        str(c).lower().strip(): c
        for c in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    if required:
        raise ValueError(
            f"Cannot identify column from {candidates}. "
            f"Available columns: {list(df.columns)}"
        )

    return None


clip_record_col = find_col(
    clip_df,
    ["record", "record_id", "record_name"]
)

clip_channel_col = find_col(
    clip_df,
    ["channel", "channel_index", "ch"]
)

clip_start_col = find_col(
    clip_df,
    ["start_sample", "start", "sample_start"]
)

clip_end_col = find_col(
    clip_df,
    ["end_sample", "end", "sample_end"]
)

clip_df[clip_record_col] = (
    clip_df[clip_record_col]
    .astype(str)
    .str.strip()
)

clip_df[clip_channel_col] = (
    clip_df[clip_channel_col].astype(int)
)

clip_df[clip_start_col] = (
    clip_df[clip_start_col].astype(int)
)

clip_df[clip_end_col] = (
    clip_df[clip_end_col].astype(int)
)

if (
    clip_df[clip_end_col] < clip_df[clip_start_col]
).any():
    raise ValueError("Invalid clipping interval: end before start.")

print("Known clipping intervals:", len(clip_df))

# ------------------------------------------------------------
# 5. CAUSAL FIR RESAMPLER
# ------------------------------------------------------------

MAX_RATE = max(UP, DOWN)

FIR_LEN = 10 * MAX_RATE + 1

resample_fir = firwin(
    FIR_LEN,
    cutoff=1.0 / MAX_RATE,
    window=("kaiser", 5.0)
).astype(np.float64)

# Gain correction for upfirdn.
resample_fir *= UP

# Group delay in seconds.
RESAMPLE_DELAY_SEC = (
    (FIR_LEN - 1) / 2
) / (SOURCE_FS_SDDB * UP)

# ------------------------------------------------------------
# 6. RESAMPLER AMPLITUDE SELF-TEST
# ------------------------------------------------------------

test_fs = SOURCE_FS_SDDB
test_duration = 10.0
test_freq = 10.0

t = np.arange(
    int(test_fs * test_duration)
) / test_fs

test_signal = np.sin(
    2 * np.pi * test_freq * t
)

test_output = upfirdn(
    resample_fir,
    test_signal,
    up=UP,
    down=DOWN
)

test_output = test_output[
    :int(np.ceil(len(test_signal) * UP / DOWN))
]

# Ignore initial FIR transient.
test_output_steady = test_output[TARGET_FS:]

test_input_rms = np.sqrt(
    np.mean(test_signal[int(test_fs):] ** 2)
)

test_output_rms = np.sqrt(
    np.mean(test_output_steady ** 2)
)

rms_ratio = test_output_rms / test_input_rms

print("\nRESAMPLER AMPLITUDE SELF-TEST")
print("Input RMS:", round(test_input_rms, 5))
print("Output RMS:", round(test_output_rms, 5))
print("RMS ratio:", round(rms_ratio, 5))

if not (0.95 <= rms_ratio <= 1.05):
    raise ValueError(
        "Resampler amplitude test failed. "
        "Do not process the datasets."
    )

# ------------------------------------------------------------
# 7. GENERAL HELPERS
# ------------------------------------------------------------

def runs(mask):
    """Return True-run starts and exclusive ends."""
    mask = np.asarray(mask, dtype=bool)

    padded = np.r_[False, mask, False]

    changes = np.diff(
        padded.astype(np.int8)
    )

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return starts, ends


def get_clipping_mask(record, channel, n_samples):
    """Sample-level mask from known clipping intervals."""
    mask = np.zeros(n_samples, dtype=bool)

    r = clip_df[
        (clip_df[clip_record_col] == str(record)) &
        (clip_df[clip_channel_col] == int(channel))
    ]

    for _, row in r.iterrows():
        a = max(0, int(row[clip_start_col]))
        b = min(n_samples - 1, int(row[clip_end_col]))

        # The clipping audit uses inclusive endpoints.
        if b >= a:
            mask[a:b + 1] = True

    return mask


def interpolate_only_short_gaps(
    x,
    valid_mask,
    fs,
    max_gap_sec
):
    """
    Interpolate only short internal invalid gaps.

    Long gaps and edge gaps remain invalid.
    """
    x = np.asarray(x, dtype=np.float64).copy()
    valid_mask = np.asarray(valid_mask, dtype=bool)

    filled_mask = np.zeros(len(x), dtype=bool)

    max_gap = max(
        1,
        int(round(max_gap_sec * fs))
    )

    starts, ends = runs(~valid_mask)

    for a, e in zip(starts, ends):

        gap_length = e - a

        if (
            gap_length <= max_gap
            and a > 0
            and e < len(x)
            and valid_mask[a - 1]
            and valid_mask[e]
        ):
            x[a:e] = np.interp(
                np.arange(a, e),
                [a - 1, e],
                [x[a - 1], x[e]]
            )

            filled_mask[a:e] = True

    return x, filled_mask


def causal_filter_segment(x, fs):
    """Causal Butterworth bandpass."""
    sos = butter(
        FILTER_ORDER,
        [LOWCUT, HIGHCUT],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    zi = sosfilt_zi(sos) * float(x[0])

    y, _ = sosfilt(
        sos,
        x,
        zi=zi
    )

    return y


def causal_resample_250_to_128(x):
    """Gain-correct causal polyphase resampling."""
    y = upfirdn(
        resample_fir,
        x,
        up=UP,
        down=DOWN
    )

    expected_n = int(
        np.ceil(len(x) * UP / DOWN)
    )

    return y[:expected_n]


# ------------------------------------------------------------
# 8. EXACT CAUSAL FIR INVALIDITY PROPAGATION
# ------------------------------------------------------------

def map_source_mask_to_output(source_mask, count):
    """
    Exact causal FIR support.

    For output j, upfirdn uses source indices k satisfying:

        0 <= j*DOWN - k*UP <= FIR_LEN-1

    Thus:

        lo = ceil((j*DOWN - (FIR_LEN-1))/UP)
        hi = floor(j*DOWN/UP)

    The support can contain 20 or 21 samples depending on phase.
    """

    source_mask = np.asarray(
        source_mask,
        dtype=bool
    )

    if len(source_mask) == 0:
        return np.ones(count, dtype=bool)

    j = np.arange(
        count,
        dtype=np.int64
    )

    numerator = (
        j * DOWN - (FIR_LEN - 1)
    )

    # Exact integer ceiling division.
    lo_raw = -((-numerator) // UP)

    hi = (
        j * DOWN
    ) // UP

    lo = np.maximum(
        lo_raw,
        0
    )

    hi = np.minimum(
        hi,
        len(source_mask) - 1
    )

    cumulative = np.r_[
        0,
        np.cumsum(
            source_mask,
            dtype=np.int64
        )
    ]

    mapped = (
        cumulative[hi + 1] -
        cumulative[lo]
    ) > 0

    # Initial causal FIR history is zero-padded.
    mapped |= lo_raw < 0

    # Defensive support check.
    mapped |= hi >= len(source_mask)

    return mapped


# ------------------------------------------------------------
# 9. PROCESS ONE CHANNEL
# ------------------------------------------------------------

def process_channel(raw, fs, record, channel):

    raw = np.asarray(
        raw,
        dtype=np.float64
    )

    n = len(raw)

    finite_mask = np.isfinite(raw)

    clipping_mask = get_clipping_mask(
        record,
        channel,
        n
    )

    source_valid = (
        finite_mask &
        ~clipping_mask
    )

    # Interpolate only short internal gaps.
    filled, filled_mask = interpolate_only_short_gaps(
        raw,
        source_valid,
        fs,
        MAX_SHORT_GAP_SEC
    )

    # Long gaps and clipped intervals remain NaN.
    long_bad = (
        ~source_valid &
        ~filled_mask
    )

    filled[long_bad] = np.nan

    seg_starts, seg_ends = runs(
        np.isfinite(filled)
    )

    filtered = np.full(
        n,
        np.nan,
        dtype=np.float64
    )

    # Source invalidity includes original missing/clipped samples.
    expanded_bad = ~source_valid

    transient_n = int(
        round(FILTER_TRANSIENT_SEC * fs)
    )

    min_seg_n = max(
        int(2 * fs),
        transient_n + 1
    )

    # Mark post-interpolation filter settling period.
    filled_starts, filled_ends = runs(
        filled_mask
    )

    for a, b in zip(filled_starts, filled_ends):
        expanded_bad[
            a:min(n, b + transient_n)
        ] = True

    good_segments = []

    # Causal filtering is applied independently to valid segments.
    for a, b in zip(seg_starts, seg_ends):

        if (b - a) < min_seg_n:
            expanded_bad[a:b] = True
            continue

        try:
            filtered[a:b] = causal_filter_segment(
                filled[a:b],
                fs
            )

            # Filter startup transient after each segment start.
            expanded_bad[
                a:min(b, a + transient_n)
            ] = True

            good_segments.append((a, b))

        except Exception as exc:
            warnings.warn(
                f"Filtering failed: record={record}, "
                f"channel={channel}: {exc}"
            )

            expanded_bad[a:b] = True

    # --------------------------------------------------------
    # SDDB: 250 -> 128 Hz
    # --------------------------------------------------------

    if fs == SOURCE_FS_SDDB:

        out_n = int(
            np.ceil(n * UP / DOWN)
        )

        output = np.full(
            out_n,
            np.nan,
            dtype=np.float64
        )

        output_bad = np.ones(
            out_n,
            dtype=bool
        )

        for a, b in good_segments:

            # Align segment start to global 125-sample boundary.
            a_aligned = (
                -(-a // DOWN)
            ) * DOWN

            if (b - a_aligned) < 2 * DOWN:
                continue

            if a_aligned >= n:
                continue

            # Exact global output-grid index.
            y_start = (
                a_aligned * UP // DOWN
            )

            if y_start >= out_n:
                continue

            segment = filtered[
                a_aligned:b
            ]

            resampled = causal_resample_250_to_128(
                segment
            )

            count = min(
                len(resampled),
                out_n - y_start
            )

            if count <= 0:
                continue

            output[
                y_start:y_start + count
            ] = resampled[:count]

            # Propagate exact FIR support invalidity.
            output_bad[
                y_start:y_start + count
            ] = map_source_mask_to_output(
                expanded_bad[a_aligned:b],
                count
            )

        delay_sec = RESAMPLE_DELAY_SEC

    # --------------------------------------------------------
    # NSRDB: already 128 Hz
    # --------------------------------------------------------

    elif fs == TARGET_FS:

        output = filtered.copy()

        output_bad = expanded_bad.copy()

        delay_sec = 0.0

    else:
        raise ValueError(
            f"Unexpected sampling rate {fs} "
            f"for record {record}"
        )

    output_bad |= ~np.isfinite(output)

    # Zero is only a storage placeholder.
    # invalid_mask remains authoritative.
    output_clean = np.nan_to_num(
        output,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return {
        "signal": output_clean.astype(np.float32),

        "invalid_mask": output_bad.astype(np.uint8),

        "source_missing_mask": (
            ~finite_mask
        ).astype(np.uint8),

        "source_clipping_mask": (
            clipping_mask
        ).astype(np.uint8),

        "delay_sec": float(delay_sec),

        "source_fs": int(fs)
    }


# ------------------------------------------------------------
# 10. WINDOW QUALITY
# ------------------------------------------------------------

def window_quality(p, start_idx, end_idx):

    invalid = p["invalid_mask"][
        start_idx:end_idx
    ].astype(bool)

    if len(invalid) == 0:
        return 100.0, 100.0

    invalid_pct = (
        100.0 * invalid.mean()
    )

    clip = p["source_clipping_mask"]

    source_fs = p["source_fs"]

    source_start = max(
        0,
        min(
            int(np.floor(
                start_idx * source_fs / TARGET_FS
            )),
            len(clip)
        )
    )

    source_end = max(
        source_start,
        min(
            int(np.ceil(
                end_idx * source_fs / TARGET_FS
            )),
            len(clip)
        )
    )

    clipping_pct = (
        100.0 * clip[source_start:source_end].mean()
        if source_end > source_start
        else 0.0
    )

    return (
        float(invalid_pct),
        float(clipping_pct)
    )


# ------------------------------------------------------------
# 11. SAVE PROCESSED RECORD
# ------------------------------------------------------------

def save_processed_record(
    dataset,
    record,
    channel,
    processed
):

    folder = (
        OUT_SDDB
        if dataset == "SDDB"
        else OUT_NSRDB
    )

    path = os.path.join(
        folder,
        f"{dataset}_{record}_ch{channel}.npz"
    )

    np.savez_compressed(
        path,
        signal=processed["signal"],
        invalid_mask=processed["invalid_mask"],
        source_missing_mask=processed["source_missing_mask"],
        source_clipping_mask=processed["source_clipping_mask"],
        target_fs=TARGET_FS,
        source_fs=processed["source_fs"],
        delay_sec=processed["delay_sec"]
    )

    return path


# ------------------------------------------------------------
# 12. PROCESS ALL RECORDS
# ------------------------------------------------------------

processed_cache = {}
record_manifest = []
record_n_channels = {}


def process_record(
    dataset,
    record,
    record_path,
    expected_fs=None
):

    header = wfdb.rdheader(record_path)

    fs = int(round(header.fs))

    if (
        expected_fs is not None and
        fs != int(expected_fs)
    ):
        raise ValueError(
            f"Sampling-rate mismatch: {dataset} {record}"
        )

    rec = wfdb.rdrecord(
        record_path,
        physical=True
    )

    sig = np.asarray(
        rec.p_signal,
        dtype=np.float64
    )

    if sig.ndim == 1:
        sig = sig[:, None]

    if sig.shape[1] != len(header.sig_name):
        raise ValueError(
            f"Channel metadata mismatch: {dataset} {record}"
        )

    record_n_channels[
        (dataset, str(record))
    ] = sig.shape[1]

    for ch in range(sig.shape[1]):

        p = process_channel(
            sig[:, ch],
            fs,
            str(record),
            ch
        )

        output_file = save_processed_record(
            dataset,
            record,
            ch,
            p
        )

        processed_cache[
            (dataset, str(record), ch)
        ] = {
            "invalid_mask": p["invalid_mask"],

            "source_clipping_mask":
                p["source_clipping_mask"],

            "source_fs": p["source_fs"],

            "n_out": len(p["signal"]),

            "delay_sec": p["delay_sec"]
        }

        record_manifest.append({
            "dataset": dataset,
            "record": str(record),
            "channel": ch,
            "channel_name": header.sig_name[ch],
            "source_fs": fs,
            "target_fs": TARGET_FS,
            "source_samples": len(sig),
            "processed_samples": len(p["signal"]),
            "source_duration_sec": len(sig) / fs,
            "invalid_percent_total":
                100.0 * p["invalid_mask"].mean(),
            "processing_delay_sec": p["delay_sec"],
            "output_file": output_file
        })

        del p

    del sig
    del rec


# Process SDDB VF records.
for _, row in onsets.iterrows():

    record = int(row["record"])

    record_path = os.path.join(
        SDDB_DIR,
        str(record)
    )

    if not os.path.exists(record_path + ".hea"):
        raise FileNotFoundError(
            f"Missing SDDB header: {record_path}.hea"
        )

    process_record(
        "SDDB",
        record,
        record_path,
        expected_fs=int(row["fs"])
    )


# Process NSRDB controls.
nsr_headers = sorted(
    glob.glob(
        os.path.join(NSRDB_DIR, "*.hea")
    )
)

if not nsr_headers:
    raise FileNotFoundError(
        f"No NSRDB headers found in {NSRDB_DIR}"
    )

for header_path in nsr_headers:

    record_path = os.path.splitext(
        header_path
    )[0]

    record = os.path.basename(record_path)

    process_record(
        "NSRDB",
        record,
        record_path,
        expected_fs=TARGET_FS
    )


record_manifest_df = pd.DataFrame(
    record_manifest
)

record_manifest_df.to_csv(
    os.path.join(
        OUT_META,
        "preprocessed_record_manifest_v3.csv"
    ),
    index=False
)

print("\nPROCESSED RECORDS")
print(
    record_manifest_df.groupby(
        "dataset"
    )["record"].nunique().to_dict()
)

print(
    "Processed channels:",
    len(record_manifest_df)
)


# ------------------------------------------------------------
# 13. BUILD WINDOW ROW
# ------------------------------------------------------------

def make_window_row(p, prediction_time):

    """
    The window ends at the prediction timestamp.

    Output sample k uses source samples at or before
    its corresponding time. No future samples are used.

    The causal FIR group delay is recorded but not subtracted
    from the prediction timestamp.
    """

    end_idx = int(
        np.floor(
            prediction_time * TARGET_FS + 1e-9
        )
    )

    start_idx = end_idx - WINDOW_N

    if start_idx < 0:
        return None

    if end_idx > p["n_out"]:
        return None

    invalid_pct, clipping_pct = window_quality(
        p,
        start_idx,
        end_idx
    )

    eligible = (
        invalid_pct <= MAX_INVALID_PERCENT
        and
        clipping_pct <= MAX_CLIPPING_PERCENT
    )

    return {
        "prediction_time_sec":
            end_idx / TARGET_FS,

        "start_sample": start_idx,

        "end_sample": end_idx,

        "window_samples":
            end_idx - start_idx,

        "invalid_percent": invalid_pct,

        "known_clipping_percent": clipping_pct,

        "quality_eligible": bool(eligible),

        "processing_delay_sec": p["delay_sec"]
    }


# ------------------------------------------------------------
# 14. GENERATE SDDB POSITIVE AND NEGATIVE WINDOWS
# ------------------------------------------------------------

positive_rows = []
negative_rows = []

for _, row in onsets.iterrows():

    record = str(int(row["record"]))

    onset_time_sec = (
        int(row["vf_onset_sample"]) /
        int(row["fs"])
    )

    for key, p in processed_cache.items():

        if (
            key[0] != "SDDB"
            or key[1] != record
        ):
            continue

        ch = key[2]

        base = {
            "dataset": "SDDB",
            "record": record,
            "patient_id": f"SDDB_{record}",
            "channel": ch,
            "vf_onset_time_sec": onset_time_sec
        }

        # POSITIVES: 30 -> 10 minutes before VF.
        for lead_min in range(
            POSITIVE_LEAD_MAX,
            POSITIVE_LEAD_MIN - 1,
            -1
        ):

            prediction_time = (
                onset_time_sec - lead_min * 60
            )

            w = make_window_row(
                p,
                prediction_time
            )

            if w is not None:

                positive_rows.append({
                    **base,
                    **w,
                    "lead_time_min": lead_min,
                    "window_group": "positive",
                    "label": 1
                })

        # DISTANT NEGATIVES:
        # >=90 minutes before VF, extending to earliest
        # available complete 5-minute history.
        max_lead = int(
            np.floor(
                (onset_time_sec - WINDOW_SEC) / 60
            )
        )

        if NEG_LEAD_MAX is not None:
            max_lead = min(
                max_lead,
                NEG_LEAD_MAX
            )

        for lead_min in range(
            NEG_LEAD_MIN,
            max_lead + 1
        ):

            prediction_time = (
                onset_time_sec - lead_min * 60
            )

            w = make_window_row(
                p,
                prediction_time
            )

            if w is not None:

                negative_rows.append({
                    **base,
                    **w,
                    "lead_time_min": lead_min,
                    "window_group": "distant_negative",
                    "label": 0
                })


positive_df = pd.DataFrame(positive_rows)
negative_df = pd.DataFrame(negative_rows)


# ------------------------------------------------------------
# 15. GENERATE NSRDB CONTROL WINDOWS
# ------------------------------------------------------------

control_rows = []

for (dataset, record, ch), p in processed_cache.items():

    if dataset != "NSRDB":
        continue

    base = {
        "dataset": "NSRDB",
        "record": record,
        "patient_id": f"NSRDB_{record}",
        "channel": ch
    }

    # First window covers [0, 300) seconds.
    # Subsequent windows advance by 60 seconds.
    for end_idx in range(
        WINDOW_N,
        p["n_out"] + 1,
        STEP_SEC * TARGET_FS
    ):

        prediction_time = (
            end_idx / TARGET_FS
        )

        w = make_window_row(
            p,
            prediction_time
        )

        if w is not None:

            control_rows.append({
                **base,
                **w,
                "window_group": "nsr_control",
                "label": 0
            })


control_df = pd.DataFrame(control_rows)


# ------------------------------------------------------------
# 16. ROBUST PATIENT-LEVEL FOLD ASSIGNMENT
# ------------------------------------------------------------

def normalize_record_id(value):

    value = str(value).strip()

    value = value.replace(
        "SDDB_", ""
    ).replace(
        "sddb_", ""
    )

    value = os.path.splitext(value)[0]

    return value


def build_test_fold_mapping(fold_file):

    """
    Supports either:
      A. One patient-to-fold row per patient.
      B. Long format with fold + patient + split/role,
         where only test rows define the held-out fold.

    It deliberately refuses ambiguous fold files.
    """

    folds = pd.read_csv(fold_file)

    patient_col = find_col(
        folds,
        [
            "patient_id",
            "record",
            "record_id",
            "subject",
            "subject_id",
            "vf_subject"
        ]
    )

    fold_col = find_col(
        folds,
        ["fold", "fold_id", "cv_fold"]
    )

    split_col = find_col(
        folds,
        ["split", "partition", "set", "role", "subset"],
        required=False
    )

    dataset_col = find_col(
        folds,
        ["dataset", "db", "source"],
        required=False
    )

    f = folds.copy()

    if split_col is not None:

        split_values = (
            f[split_col]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        test_mask = split_values.isin({
            "test",
            "testing",
            "heldout",
            "held-out",
            "holdout",
            "validation_test"
        })

        if not test_mask.any():
            raise ValueError(
                "Fold file has a split/role column, but no "
                "recognisable test rows. Inspect the split values: "
                f"{sorted(split_values.unique())}"
            )

        f = f.loc[test_mask].copy()

    f["record"] = (
        f[patient_col].map(normalize_record_id)
    )

    f["fold"] = f[fold_col]

    # Keep only SDDB assignments if dataset is specified.
    if dataset_col is not None:

        f["dataset"] = (
            f[dataset_col]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        f = f[
            f["dataset"].isin(
                ["SDDB", "SD"]
            )
        ].copy()

    if f.empty:
        raise ValueError(
            "No SDDB patient assignments found in fold file."
        )

    # Every patient must have exactly one held-out fold.
    counts = f.groupby("record")["fold"].nunique()

    ambiguous = counts[counts > 1]

    if len(ambiguous):
        raise ValueError(
            "Some patients have multiple held-out fold assignments. "
            "The fold file may contain training rows without a "
            "recognisable split column. Ambiguous records: "
            f"{ambiguous.index.tolist()}"
        )

    mapping = (
        f[["record", "fold"]]
        .drop_duplicates()
        .copy()
    )

    if mapping["record"].duplicated().any():
        raise ValueError(
            "Duplicate patient assignments remain after fold parsing."
        )

    mapping["fold"] = mapping["fold"].astype(int)

    return mapping


if not os.path.exists(FOLD_FILE):
    raise FileNotFoundError(
        f"Patient-level fold file not found: {FOLD_FILE}"
    )

fold_mapping = build_test_fold_mapping(
    FOLD_FILE
)

print("\nPATIENT-LEVEL TEST FOLD MAPPING")
print(fold_mapping.sort_values("record").to_string(index=False))


def attach_folds(df):

    if df.empty:
        return df

    out = df.merge(
        fold_mapping,
        on="record",
        how="left",
        validate="many_to_one"
    )

    missing_records = sorted(
        out.loc[
            out["fold"].isna(),
            "record"
        ].astype(str).unique()
    )

    if missing_records:
        raise ValueError(
            "Missing patient-level test-fold assignment for "
            f"records: {missing_records}"
        )

    return out


positive_df = attach_folds(positive_df)
negative_df = attach_folds(negative_df)

# NSRDB is independent and is NOT assigned SDDB VF folds.


# ------------------------------------------------------------
# 17. PAIRED-CHANNEL INDEX
# ------------------------------------------------------------

def build_paired(df):

    if df.empty:
        return df.copy()

    grouping_cols = [
        c for c in [
            "dataset",
            "record",
            "patient_id",
            "prediction_time_sec",
            "start_sample",
            "end_sample",
            "lead_time_min",
            "vf_onset_time_sec",
            "window_group",
            "label",
            "fold"
        ]
        if c in df.columns
    ]

    grouped = (
        df.groupby(
            grouping_cols,
            dropna=False
        )
        .agg(
            n_channels=("channel", "nunique"),

            n_channels_eligible=(
                "quality_eligible",
                "sum"
            ),

            max_invalid_percent=(
                "invalid_percent",
                "max"
            ),

            max_known_clipping_percent=(
                "known_clipping_percent",
                "max"
            )
        )
        .reset_index()
    )

    grouped["expected_channels"] = [
        record_n_channels[(d, r)]
        for d, r in zip(
            grouped["dataset"],
            grouped["record"]
        )
    ]

    grouped["paired_eligible"] = (
        (
            grouped["n_channels"] ==
            grouped["expected_channels"]
        )
        &
        (
            grouped["n_channels_eligible"] ==
            grouped["expected_channels"]
        )
    )

    return grouped


positive_paired = build_paired(
    positive_df
)

negative_paired = build_paired(
    negative_df
)

control_paired = build_paired(
    control_df
)


# ------------------------------------------------------------
# 18. SAVE ALL INDEX FILES
# ------------------------------------------------------------

def save_index(df, filename):

    path = os.path.join(
        OUT_META,
        filename
    )

    df.to_csv(
        path,
        index=False
    )

    print("Saved:", path)


save_index(
    positive_df,
    "SDDB_positive_window_index_v3.csv"
)

save_index(
    negative_df,
    "SDDB_distant_negative_window_index_v3.csv"
)

save_index(
    control_df,
    "NSRDB_control_window_index_v3.csv"
)

sddb_index = pd.concat(
    [positive_df, negative_df],
    ignore_index=True
)

save_index(
    sddb_index,
    "SDDB_window_index_v3.csv"
)

save_index(
    positive_paired,
    "SDDB_positive_paired_index_v3.csv"
)

save_index(
    negative_paired,
    "SDDB_distant_negative_paired_index_v3.csv"
)

save_index(
    control_paired,
    "NSRDB_control_paired_index_v3.csv"
)


# ------------------------------------------------------------
# 19. QUALITY REPORTS
# ------------------------------------------------------------

def report_quality(name, df):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    if df.empty:
        print("NO WINDOWS")
        return

    print("Candidate windows:", len(df))

    print(
        "Quality eligible:",
        int(df["quality_eligible"].sum())
    )

    print(
        "Quality ineligible:",
        int((~df["quality_eligible"]).sum())
    )

    print(
        "Unique records:",
        df["record"].nunique()
    )

    print(
        "Unique patient IDs:",
        df["patient_id"].nunique()
    )

    print(
        "Mean invalid percentage:",
        round(df["invalid_percent"].mean(), 5)
    )

    print(
        "Maximum invalid percentage:",
        round(df["invalid_percent"].max(), 5)
    )

    print(
        "Mean known clipping percentage:",
        round(df["known_clipping_percent"].mean(), 5)
    )

    print(
        "Maximum known clipping percentage:",
        round(df["known_clipping_percent"].max(), 5)
    )


def report_paired(name, df):

    print("\n" + name)

    if df.empty:
        print("No paired windows.")
        return

    print(
        "Paired time points:",
        len(df)
    )

    print(
        "Both-channel eligible:",
        int(df["paired_eligible"].sum())
    )

    print(
        "Both-channel ineligible:",
        int((~df["paired_eligible"]).sum())
    )


report_quality(
    "SDDB POSITIVE WINDOWS",
    positive_df
)

report_quality(
    "SDDB DISTANT-NEGATIVE WINDOWS",
    negative_df
)

report_quality(
    "NSRDB CONTROL WINDOWS",
    control_df
)

report_paired(
    "SDDB POSITIVE PAIRED",
    positive_paired
)

report_paired(
    "SDDB DISTANT-NEGATIVE PAIRED",
    negative_paired
)

report_paired(
    "NSRDB CONTROL PAIRED",
    control_paired
)


# ------------------------------------------------------------
# 20. PER-RECORD POSITIVE ELIGIBILITY
# ------------------------------------------------------------

print("\nPOSITIVE ELIGIBILITY PER RECORD")

if not positive_paired.empty:

    positive_record_report = (
        positive_paired
        .groupby("record")
        .agg(
            candidate_time_points=(
                "paired_eligible",
                "size"
            ),

            eligible_time_points=(
                "paired_eligible",
                "sum"
            )
        )
    )

    positive_record_report[
        "excluded_time_points"
    ] = (
        positive_record_report["candidate_time_points"]
        -
        positive_record_report["eligible_time_points"]
    )

    print(
        positive_record_report.to_string()
    )


print("\nDISTANT-NEGATIVE ELIGIBILITY PER RECORD")

if not negative_paired.empty:

    negative_record_report = (
        negative_paired
        .groupby("record")
        .agg(
            candidate_time_points=(
                "paired_eligible",
                "size"
            ),

            eligible_time_points=(
                "paired_eligible",
                "sum"
            )
        )
    )

    negative_record_report[
        "excluded_time_points"
    ] = (
        negative_record_report["candidate_time_points"]
        -
        negative_record_report["eligible_time_points"]
    )

    print(
        negative_record_report.to_string()
    )


# ------------------------------------------------------------
# 21. FOLD DISTRIBUTION
# ------------------------------------------------------------

print("\nPOSITIVE WINDOWS BY OUTER TEST FOLD")

if not positive_paired.empty:

    print(
        positive_paired.groupby(
            "fold"
        )["paired_eligible"].agg(
            ["sum", "count"]
        ).to_string()
    )


print("\nDISTANT-NEGATIVE WINDOWS BY OUTER TEST FOLD")

if not negative_paired.empty:

    print(
        negative_paired.groupby(
            "fold"
        )["paired_eligible"].agg(
            ["sum", "count"]
        ).to_string()
    )


# ------------------------------------------------------------
# 22. PROTOCOL AND INDEX ASSERTIONS
# ------------------------------------------------------------

# Positive horizon must be 10–30 minutes.
if not positive_df.empty:

    assert positive_df[
        "lead_time_min"
    ].between(
        POSITIVE_LEAD_MIN,
        POSITIVE_LEAD_MAX
    ).all()


# Distant negatives must be at least 90 minutes before VF.
if not negative_df.empty:

    assert (
        negative_df["lead_time_min"] >= NEG_LEAD_MIN
    ).all()

    # Five-minute negative input must finish earlier than
    # the earliest positive input begins.
    assert (
        negative_df["lead_time_min"] -
        WINDOW_SEC / 60
        > POSITIVE_LEAD_MAX
    ).all()


# Every input window must have exactly 300 seconds.
for df in [
    positive_df,
    negative_df,
    control_df
]:

    if not df.empty:

        assert (
            df["window_samples"] == WINDOW_N
        ).all()

        assert (
            df["start_sample"] >= 0
        ).all()

        assert (
            df["end_sample"] <= df["start_sample"] + WINDOW_N
        ).all()


# Every SDDB VF patient must have a held-out fold assignment.
expected_vf_records = set(
    onsets["record"].astype(str)
)

assigned_records = set(
    fold_mapping["record"].astype(str)
)

missing_fold_records = (
    expected_vf_records - assigned_records
)

if missing_fold_records:

    raise ValueError(
        "Some VF records are missing from fold assignment: "
        f"{sorted(missing_fold_records)}"
    )


# ------------------------------------------------------------
# 23. AMPLITUDE SANITY REPORT
# ------------------------------------------------------------

amplitude_rows = []

for item in record_manifest:

    with np.load(
        item["output_file"]
    ) as d:

        sig = d["signal"]

        invalid = d[
            "invalid_mask"
        ].astype(bool)

        valid_signal = sig[~invalid]

        if len(valid_signal) > 0:

            amplitude_rows.append({
                "dataset": item["dataset"],
                "record": item["record"],
                "channel": item["channel"],
                "valid_samples": len(valid_signal),
                "signal_std": float(
                    np.std(valid_signal)
                ),
                "signal_min": float(
                    np.min(valid_signal)
                ),
                "signal_max": float(
                    np.max(valid_signal)
                )
            })


amplitude_df = pd.DataFrame(
    amplitude_rows
)

save_index(
    amplitude_df,
    "channel_amplitude_summary_v3.csv"
)

print("\nMEDIAN VALID SIGNAL STANDARD DEVIATION")

print(
    amplitude_df.groupby(
        "dataset"
    )["signal_std"].median().to_string()
)


# ------------------------------------------------------------
# 24. SAVE CONFIGURATION
# ------------------------------------------------------------

config = {

    "version": "V3_CORRECTED",

    "prediction_protocol": {
        "input_history_sec": WINDOW_SEC,
        "update_interval_sec": STEP_SEC,
        "positive_lead_min": POSITIVE_LEAD_MIN,
        "positive_lead_max": POSITIVE_LEAD_MAX,
        "distant_negative_min_lead": NEG_LEAD_MIN,
        "distant_negative_max_lead": NEG_LEAD_MAX,
        "negative_windows_extend_to_record_start": True
    },

    "filter": {
        "type": "causal Butterworth bandpass",
        "order": FILTER_ORDER,
        "lowcut_hz": LOWCUT,
        "highcut_hz": HIGHCUT
    },

    "resampling": {
        "method": "causal polyphase FIR using upfirdn",
        "source_fs": SOURCE_FS_SDDB,
        "target_fs": TARGET_FS,
        "up": UP,
        "down": DOWN,
        "fir_length": FIR_LEN,
        "kaiser_beta": 5.0,
        "gain_multiplier": UP,
        "group_delay_sec": RESAMPLE_DELAY_SEC,
        "exact_support_mask": True,
        "global_segment_alignment": True
    },

    "missing_data": {
        "maximum_interpolated_gap_sec": MAX_SHORT_GAP_SEC,
        "long_gaps_split_segments": True,
        "interpolated_gaps_marked_invalid": True
    },

    "filter_transient_sec": FILTER_TRANSIENT_SEC,

    "quality": {
        "maximum_invalid_percent": MAX_INVALID_PERCENT,
        "maximum_known_clipping_percent": MAX_CLIPPING_PERCENT,
        "paired_channel_required": True
    },

    "outer_folds_file": FOLD_FILE,

    "outer_fold_assignment": (
        "Held-out test patients only"
    ),

    "nsrdb_role": (
        "Independent control cohort; not assigned SDDB VF folds"
    )
}


with open(
    os.path.join(
        OUT_META,
        "preprocessing_config_v3.json"
    ),
    "w"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )


# ------------------------------------------------------------
# 25. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("UATF-VF PREPROCESSING V3 COMPLETE")
print("=" * 65)

print("SDDB VF records:", len(onsets))

print(
    "SDDB positive channel windows:",
    len(positive_df)
)

print(
    "SDDB distant-negative channel windows:",
    len(negative_df)
)

print(
    "NSRDB control channel windows:",
    len(control_df)
)

print(
    "SDDB positive paired time points:",
    len(positive_paired)
)

print(
    "SDDB negative paired time points:",
    len(negative_paired)
)

print(
    "NSRDB paired control time points:",
    len(control_paired)
)

print("\nMetadata folder:", OUT_META)

print("SDDB processed folder:", OUT_SDDB)

print("NSRDB processed folder:", OUT_NSRDB)

print("\nNo model training was performed.")
