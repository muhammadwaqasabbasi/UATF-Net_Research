"""
Step 3A: fold-wise modelling manifests, patient-wise separation.

Extracted verbatim from the project Colab notebook (cells 73).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 73 =====================
# ================================================================
# STEP 3A — FINAL FOLD-WISE MODELLING DATASET PREPARATION (v3)
# UATF-VF | Frozen V3 | Patient-wise outer and inner splits
#
# Purpose:
#   1. Prepare fold-wise modelling manifests.
#   2. Enforce patient-wise separation.
#   3. Check positive VF events, not merely positive windows.
#   4. Prepare paired two-channel ECG manifests.
#   5. Keep NSRDB separate from SDDB model development.
#
# No preprocessing is modified. No model is trained.
# ================================================================

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, GroupKFold

# ------------------------- CONFIGURATION -------------------------

ROOT = Path(
    "/content/drive_rec_fresh/MyDrive/"
    "UATF_VF_Prediction_Thesis_Part_II"
)

HRV_FILE = (
    ROOT / "experiments" / "hrv_features_v1"
    / "hrv_features_all_windows.csv"
)

OUT_DIR = ROOT / "experiments" / "step3A_model_manifests_v3"

SEED = 20261209
MAX_SPLIT_ATTEMPTS = 500

MODEL_INPUT_MODE = "paired"
EXPECTED_CHANNELS = 2

WINDOW_SAMPLES = 38400
MAX_INVALID_PERCENT = 1.0
MIN_VALID_SIGNAL_FRACTION = 0.99

# Operational HRV availability threshold for this modelling stage.
MIN_CLEAN_RR = 30

# Event-level requirements.
MIN_POS_TIMEPOINTS_PER_EVENT = 5
MIN_NEG_TIMEPOINTS_PER_PATIENT = 5

SPLIT_REQUIREMENTS = {
    "train": {
        "min_positive_events": 8,
        "min_negative_patients": 8
    },
    "validation": {
        "min_positive_events": 2,
        "min_negative_patients": 2
    },
    "test": {
        "min_positive_events": 1,
        "min_negative_patients": 1
    }
}

RECOMMENDED_TEST_POSITIVE_EVENTS = 2
MAX_SHARE_FROM_ONE_EVENT_WARN = 0.50

N_INNER_TRAIN_PATIENTS = 12
N_VALIDATION_PATIENTS = 4
N_INNER_CV_FOLDS = 4

# Frozen outer test records — DO NOT CHANGE.
OUTER_TEST_RECORDS = {
    "F1": ["30", "31", "47", "50"],
    "F2": ["33", "35", "38", "43"],
    "F3": ["32", "45", "48", "51"],
    "F4": ["34", "39", "44", "52"],
    "F5": ["36", "37", "41", "46"],
}

EXPECTED_RECORDS = sorted({
    r for records in OUTER_TEST_RECORDS.values()
    for r in records
})

WATCH_RECORDS = {
    "35": "No reference beat annotations in pre-VF windows; HRV unvalidated there.",
    "45": "Weakest XQRS detection among validated records."
}

HRV_CORE_COLUMNS = [
    "mean_rr_ms",
    "sdnn_ms",
    "rmssd_ms",
    "mean_hr_bpm",
    "sd1_ms",
    "sd2_ms"
]

TIMEPOINT_COLUMNS = [
    "dataset", "record_id", "patient_id",
    "start_idx", "end_idx", "window_samples",
    "window_group", "label", "lead_time_min",
    "prediction_time_sec", "vf_onset_time_sec", "fold"
]

CHANNEL_COLUMNS = [
    "use_for_model",
    "quality_eligible",
    "ecg_mask_quality_ok",
    "invalid_percent",
    "known_clipping_percent",
    "valid_signal_fraction",
    "hrv_available",
    "n_rr",
    "ecg_npz_path"
]

assert MODEL_INPUT_MODE in {"paired", "single_channel"}
assert EXPECTED_CHANNELS == 2

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------- HELPERS -------------------------------

def check(condition, message):
    if not condition:
        raise AssertionError(message)


def to_bool(series):
    if series.dtype == bool:
        return series

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )


def npz_path(dataset, record, channel):
    return str(
        ROOT
        / "preprocessed_v3"
        / f"{dataset}_128Hz"
        / f"{dataset}_{record}_ch{int(channel)}.npz"
    )


def add_quality_and_hrv_flags(frame, fraction_scale):
    frame = frame.copy()

    frame["quality_eligible"] = to_bool(
        frame["quality_eligible"]
    )

    frame["invalid_percent"] = pd.to_numeric(
        frame["invalid_percent"], errors="coerce"
    )

    frame["known_clipping_percent"] = pd.to_numeric(
        frame["known_clipping_percent"], errors="coerce"
    )

    frame["valid_signal_fraction"] = (
        pd.to_numeric(
            frame["valid_signal_fraction"], errors="coerce"
        ) / fraction_scale
    )

    frame["ecg_mask_quality_ok"] = (
        (frame["invalid_percent"] <= MAX_INVALID_PERCENT)
        &
        (frame["valid_signal_fraction" ] >= MIN_VALID_SIGNAL_FRACTION)
    )

    frame["use_for_model"] = (
        frame["quality_eligible"]
        & frame["ecg_mask_quality_ok"]
    )

    for col in HRV_CORE_COLUMNS:
        frame[col] = pd.to_numeric(
            frame[col], errors="coerce"
        )

    if "hrv_status" in frame.columns:
        frame["hrv_available"] = (
            frame["hrv_status"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("ok")
        )
        frame["hrv_availability_rule"] = "hrv_status == ok"

    else:
        frame["hrv_available"] = (
            (frame["n_rr"] >= MIN_CLEAN_RR)
            &
            frame[HRV_CORE_COLUMNS].notna().all(axis=1)
        )

        frame["hrv_availability_rule"] = (
            f"n_rr >= {MIN_CLEAN_RR} and all six core HRV features present"
        )

    frame["hrv_missing"] = (
        ~frame["hrv_available"]
    ).astype(int)

    # Amplitude-collapse quality is not assessed by this stage.
    frame["amplitude_quality_assessed"] = False

    frame["ecg_npz_path"] = [
        npz_path(d, r, c)
        for d, r, c in zip(
            frame["dataset"],
            frame["record_id"],
            frame["channel"]
        )
    ]

    return frame


def build_paired_table(channel_frame):
    """
    Creates exactly one row per record/time point.

    Both channels must exist and independently pass the
    model eligibility rule for paired_use_for_model=True.
    """

    key = [
        "dataset",
        "record_id",
        "start_idx",
        "end_idx"
    ]

    tp_cols = [
        c for c in TIMEPOINT_COLUMNS
        if c in channel_frame.columns
    ]

    per_ch = [
        c for c in CHANNEL_COLUMNS + HRV_CORE_COLUMNS
        if c in channel_frame.columns
    ]

    # Confirm time-point metadata agrees between channels.
    compare_cols = [
        c for c in tp_cols if c not in key
    ]

    agree = (
        channel_frame.groupby(key)[compare_cols]
        .nunique(dropna=False)
    )

    bad = agree[(agree > 1).any(axis=1)]

    check(
        bad.empty,
        "Channels disagree on time-point metadata:\n"
        f"{bad.head()}"
    )

    # Strict pivot: duplicate rows must not be silently aggregated.
    wide = channel_frame.pivot(
        index=key,
        columns="channel",
        values=per_ch
    )

    wide.columns = [
        f"ch{int(ch)}_{col}"
        for col, ch in wide.columns
    ]

    wide = wide.reset_index()

    base = (
        channel_frame.groupby(key, as_index=False)[tp_cols]
        .first()
    )

    paired = base.merge(
        wide,
        on=key,
        how="left",
        validate="one_to_one"
    )

    n_present = (
        channel_frame.groupby(key)["channel"]
        .nunique()
        .rename("n_channels_present")
        .reset_index()
    )

    paired = paired.merge(
        n_present,
        on=key,
        how="left",
        validate="one_to_one"
    )

    # Explicitly require channel IDs 0 and 1.
    channel_sets = (
        channel_frame.groupby(key)["channel"]
        .agg(lambda x: tuple(sorted(pd.unique(x))))
        .rename("channel_ids_present")
        .reset_index()
    )

    paired = paired.merge(
        channel_sets,
        on=key,
        how="left",
        validate="one_to_one"
    )

    paired_ok = (
        (paired["n_channels_present"] == EXPECTED_CHANNELS)
        &
        (paired["channel_ids_present"] == (0, 1))
    )

    for ch in range(EXPECTED_CHANNELS):

         use_col = f"ch{ch}_use_for_model"
         path_col = f
