"""
Direct annotation inspection, VF-onset manifest, ADC clipping intervals and patient-wise fold assignment.

Extracted verbatim from the project Colab notebook (cells 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 16 =====================

# ============================================================
# STEP 2: DIRECT WFDB ANNOTATION INSPECTION
# ============================================================

# [Colab magic, run in a notebook cell] !pip -q install wfdb

import os
from pathlib import Path
from collections import Counter
import pandas as pd
import wfdb

PROJECT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

DATASETS = {
    "SDDB": PROJECT / "datasets" / "SDDB",
    "NSRDB": PROJECT / "datasets" / "NSRDB"
}

annotation_summary = []
annotation_events = []
annotation_errors = []

for dataset, folder in DATASETS.items():

    print("\n" + "=" * 75)
    print(f"{dataset}: ANNOTATION FILE INSPECTION")
    print("=" * 75)

    records = sorted(folder.glob("*.hea"))

    for hea_file in records:

        record = hea_file.stem

        # Inspect both annotation extensions where available.
        for ext in ["ari", "atr"]:

            ann_file = folder / f"{record}.{ext}"

            if not ann_file.exists():
                continue

            try:
                ann = wfdb.rdann(
                    str(folder / record),
                    extension=ext
                )

                symbols = list(ann.symbol)
                aux_notes = list(ann.aux_note)

                symbol_counts = Counter(symbols)
                nonempty_aux = [
                    str(x).strip()
                    for x in aux_notes
                    if x is not None and str(x).strip()
                ]

                annotation_summary.append({
                    "dataset": dataset,
                    "record": record,
                    "extension": ext,
                    "total_annotations": len(ann.sample),
                    "unique_symbols": len(symbol_counts),
                    "symbols": str(dict(symbol_counts)),
                    "nonempty_aux_count": len(nonempty_aux),
                    "aux_notes": str(Counter(nonempty_aux))
                })

                # Save every annotation containing auxiliary text.
                for i, sample in enumerate(ann.sample):

                    aux = (
                        str(aux_notes[i]).strip()
                        if i < len(aux_notes) and aux_notes[i] is not None
                        else ""
                    )

                    if aux:
                        annotation_events.append({
                            "dataset": dataset,
                            "record": record,
                            "extension": ext,
                            "sample": int(sample),
                            "time_minutes": round(
                                int(sample) /
                                wfdb.rdheader(str(folder / record)).fs /
                                60, 3
                            ),
                            "symbol": symbols[i],
                            "aux_note": aux,
                            "subtype": int(ann.subtype[i]),
                            "channel": int(ann.chan[i]),
                            "num": int(ann.num[i])
                        })

                print(
                    f"{record}.{ext}: "
                    f"{len(ann.sample)} annotations | "
                    f"Symbols: {dict(symbol_counts)} | "
                    f"Aux notes: {Counter(nonempty_aux)}"
                )

            except Exception as e:
                annotation_errors.append({
                    "dataset": dataset,
                    "record": record,
                    "extension": ext,
                    "error": str(e)
                })

                print(f"ERROR reading {record}.{ext}: {e}")


# Convert results to tables
summary_df = pd.DataFrame(annotation_summary)
events_df = pd.DataFrame(annotation_events)
errors_df = pd.DataFrame(annotation_errors)

print("\n\n========== ANNOTATION SUMMARY ==========")
display(summary_df)

print("\n========== ALL NON-EMPTY AUXILIARY NOTES ==========")
display(events_df)

print("\n========== ANNOTATION READING ERRORS ==========")
display(errors_df)

# Save audit outputs
OUT = PROJECT / "metadata"
OUT.mkdir(parents=True, exist_ok=True)

summary_df.to_csv(
    OUT / "annotation_summary.csv",
    index=False
)

events_df.to_csv(
    OUT / "annotation_auxiliary_events.csv",
    index=False
)

errors_df.to_csv(
    OUT / "annotation_reading_errors.csv",
    index=False
)

print("\nAudit tables saved in:", OUT)

# %% ===================== notebook cell 17 =====================
import wfdb
import pandas as pd
from pathlib import Path

PROJECT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

SDDB = PROJECT / "datasets" / "SDDB"
METADATA = PROJECT / "metadata"
METADATA.mkdir(parents=True, exist_ok=True)

# Official VF onset times from the PhysioNet SDDB record table
vf_onsets = {
    "30": "07:54:33",
    "31": "13:42:24",
    "32": "16:45:18",
    "33": "04:46:19",
    "34": "06:35:44",
    "35": "24:34:56",
    "36": "18:59:01",
    "37": "01:31:13",
    "38": "08:01:54",
    "39": "04:37:51",
    "41": "02:59:24",
    "43": "15:37:11",
    "44": "19:38:45",
    "45": "18:09:17",
    "46": "03:41:47",
    "47": "06:13:01",
    "48": "02:29:40",
    "50": "11:45:43",
    "51": "22:58:23",
    "52": "02:32:40"
}

no_vf_records = ["40", "42", "49"]

rows = []

for record, onset in vf_onsets.items():

    header = wfdb.rdheader(str(SDDB / record))

    fs = header.fs
    signal_samples = header.sig_len

    h, m, s = map(int, onset.split(":"))
    onset_seconds = h * 3600 + m * 60 + s

    record_duration = signal_samples / fs
    onset_sample = round(onset_seconds * fs)

    rows.append({
        "record": record,
        "official_vf_onset": onset,
        "fs": fs,
        "signal_samples": signal_samples,
        "record_duration_min": record_duration / 60,
        "vf_onset_min": onset_seconds / 60,
        "vf_onset_sample": onset_sample,
        "pre_vf_duration_min": onset_seconds / 60,
        "onset_within_record": onset_seconds <= record_duration,
        "has_35min_history": onset_seconds >= 35 * 60,
        "has_95min_history": onset_seconds >= 95 * 60
    })

manifest = pd.DataFrame(rows)

manifest.to_csv(
    METADATA / "vf_onset_manifest.csv",
    index=False
)

print("VF onset manifest:")
display(manifest)

print("\nEligibility checks:")
print("VF records:", len(manifest))
print("Onset within signal:",
      manifest["onset_within_record"].sum())
print("Records with 35-min history:",
      manifest["has_35min_history"].sum())
print("Records with 95-min history:",
      manifest["has_95min_history"].sum())

print("\nRecords without documented VF onset:", no_vf_records)
print("\nSaved:", METADATA / "vf_onset_manifest.csv")

# %% ===================== notebook cell 18 =====================

import wfdb
import pandas as pd
from pathlib import Path

PROJECT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)
SDDB = PROJECT / "datasets" / "SDDB"
NSRDB = PROJECT / "datasets" / "NSRDB"
METADATA = PROJECT / "metadata"

rows = []

for dataset, folder in [("SDDB", SDDB), ("NSRDB", NSRDB)]:

    for hea_path in sorted(folder.glob("*.hea")):

        record = hea_path.stem
        header = wfdb.rdheader(str(folder / record))

        for ch in range(header.n_sig):
            rows.append({
                "dataset": dataset,
                "record": record,
                "fs": header.fs,
                "duration_min": header.sig_len / header.fs / 60,
                "channel_index": ch,
                "channel_name": header.sig_name[ch],
                "unit": header.units[ch],
                "adc_gain": header.adc_gain[ch],
                "baseline": header.baseline[ch],
                "adc_resolution": header.adc_res[ch],
                "format": header.fmt[ch],
                "skew": header.skew[ch],
                "signal_file": header.file_name[ch],
                "comments": " | ".join(header.comments or [])
            })

channel_df = pd.DataFrame(rows)

channel_df.to_csv(
    METADATA / "ecg_channel_metadata.csv",
    index=False
)

print("Channel metadata:")
display(channel_df)

print("\nChannel names by dataset:")
display(
    channel_df.groupby(
        ["dataset", "channel_name", "unit"]
    ).size().reset_index(name="channel_count")
)

print("\nSaved:", METADATA / "ecg_channel_metadata.csv")

# %% ===================== notebook cell 19 =====================

import wfdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

SDDB = PROJECT / "datasets" / "SDDB"
NSRDB = PROJECT / "datasets" / "NSRDB"
METADATA = PROJECT / "metadata"

# Representative records
selected = [
    ("SDDB", SDDB, "30"),  # VF record
    ("SDDB", SDDB, "37"),  # Early VF onset
    ("SDDB", SDDB, "35"),  # Late VF onset
    ("NSRDB", NSRDB, "16265"),  # Normal control
]

summary = []

for dataset, folder, record in selected:

    header = wfdb.rdheader(str(folder / record))
    fs = header.fs

    # Read a 60-second segment from the beginning.
    signal = wfdb.rdrecord(
        str(folder / record),
        sampfrom=0,
        sampto=int(60 * fs),
        physical=True
    )

    ecg = signal.p_signal

    print(f"\n{dataset} | Record {record}")
    print("Sampling rate:", fs)
    print("Channels:", signal.sig_name)
    print("Units:", signal.units)
    print("Shape:", ecg.shape)

    for ch in range(ecg.shape[1]):

        x = ecg[:, ch]
        valid = np.isfinite(x)

        summary.append({
            "dataset": dataset,
            "record": record,
            "channel": signal.sig_name[ch],
            "unit": signal.units[ch],
            "valid_fraction": valid.mean(),
            "missing_samples": (~valid).sum(),
            "mean_mV": np.nanmean(x),
            "std_mV": np.nanstd(x),
            "min_mV": np.nanmin(x),
            "max_mV": np.nanmax(x),
            "p01_mV": np.nanpercentile(x, 1),
            "p99_mV": np.nanpercentile(x, 99)
        })

        plt.figure(figsize=(14, 3))
        t = np.arange(len(x)) / fs

        plt.plot(t, x, linewidth=0.6)
        plt.title(
            f"{dataset} Record {record} - "
            f"{signal.sig_name[ch]} (first 60 seconds)"
        )
        plt.xlabel("Time (seconds)")
        plt.ylabel("Amplitude (mV)")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    METADATA / "signal_quality_initial.csv",
    index=False
)

print("\nInitial signal-quality summary:")
display(summary_df)

print(
    "\nSaved:",
    METADATA / "signal_quality_initial.csv"
)

# %% ===================== notebook cell 20 =====================

import wfdb
import numpy as np
import pandas as pd
import warnings
from pathlib import Path

# Suppress only the known WFDB deprecation warning.
warnings.filterwarnings("ignore", category=DeprecationWarning)

PROJECT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

SDDB = PROJECT / "datasets" / "SDDB"
NSRDB = PROJECT / "datasets" / "NSRDB"
METADATA = PROJECT / "metadata"

def longest_run(mask):
    """Return the longest consecutive True run."""
    if len(mask) == 0 or not np.any(mask):
        return 0

    changes = np.diff(
        np.r_[False, mask, False].astype(int)
    )
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return int(np.max(ends - starts))


rows = []

for dataset, folder in [
    ("SDDB", SDDB),
    ("NSRDB", NSRDB)
]:

    print(f"\nAuditing {dataset}...")

    for hea_path in sorted(folder.glob("*.hea")):

        record = hea_path.stem

        try:
            header = wfdb.rdheader(str(folder / record))

            signal = wfdb.rdrecord(
                str(folder / record),
                physical=True
            )

            ecg = signal.p_signal

            for ch in range(ecg.shape[1]):

                x = ecg[:, ch]
                valid = np.isfinite(x)
                xv = x[valid]

                if len(xv) == 0:
                    continue

                gain = header.adc_gain[ch]
                baseline = header.baseline[ch]
                resolution = header.adc_res[ch]

                # Estimate ADC physical limits from header metadata.
                adc_min = -(2 ** (resolution - 1))
                adc_max = (2 ** (resolution - 1)) - 1

                rail_min = (adc_min - baseline) / gain
                rail_max = (adc_max - baseline) / gain

                tolerance = 0.5 / gain

                # Possible samples at ADC limits.
                lower_rail = (
                    np.abs(xv - rail_min) <= tolerance
                )
                upper_rail = (
                    np.abs(xv - rail_max) <= tolerance
                )

                # Exact repeated-value runs.
                same_as_previous = np.diff(xv) == 0

                longest_identical_run = longest_run(
                    np.r_[False, same_as_previous]
                )

                rows.append({
                    "dataset": dataset,
                    "record": record,
                    "channel_index": ch,
                    "channel": header.sig_name[ch],
                    "fs": header.fs,
                    "duration_min": header.sig_len / header.fs / 60,

                    "total_samples": len(x),
                    "valid_samples": int(valid.sum()),
                    "missing_samples": int((~valid).sum()),
                    "missing_percent": 100 * (~valid).mean(),

                    "mean_mV": np.mean(xv),
                    "std_mV": np.std(xv),
                    "min_mV": np.min(xv),
                    "max_mV": np.max(xv),
                    "p01_mV": np.percentile(xv, 1),
                    "p50_mV": np.percentile(xv, 50),
                    "p99_mV": np.percentile(xv, 99),

                    "adc_rail_min_mV": rail_min,
                    "adc_rail_max_mV": rail_max,
                    "lower_rail_samples": int(lower_rail.sum()),
                    "upper_rail_samples": int(upper_rail.sum()),
                    "lower_rail_percent": 100 * lower_rail.mean(),
                    "upper_rail_percent": 100 * upper_rail.mean(),

                    "longest_identical_run_samples":
                        longest_identical_run,

                    "longest_identical_run_seconds":
                        longest_identical_run / header.fs
                })

        except Exception as e:
            print(f"ERROR: {dataset} record {record}: {e}")


quality_df = pd.DataFrame(rows)

output_file = METADATA / "full_record_signal_quality.csv"

quality_df.to_csv(output_file, index=False)

print("\nFull-record audit completed.")
print("Channels audited:", len(quality_df))
print("Records audited:", quality_df["record"].nunique())

print("\nMissing-data summary:")
display(
    quality_df[
        quality_df["missing_samples"] > 0
    ][[
        "dataset", "record", "channel",
        "missing_samples", "missing_percent"
    ]]
)

print("\nPossible ADC saturation:")
display(
    quality_df[
        (quality_df["upper_rail_samples"] > 0) |
        (quality_df["lower_rail_samples"] > 0)
    ][[
        "dataset", "record", "channel",
        "lower_rail_samples", "upper_rail_samples",
        "lower_rail_percent", "upper_rail_percent"
    ]]
)

print("\nChannel-level summary:")
display(
    quality_df.groupby(
        ["dataset", "channel"]
    ).agg(
        records=("record", "nunique"),
        mean_std_mV=("std_mV", "mean"),
        median_std_mV=("std_mV", "median"),
        max_missing_percent=("missing_percent", "max"),
        total_missing=("missing_samples", "sum"),
        total_upper_rail=("upper_rail_samples", "sum"),
        total_lower_rail=("lower_rail_samples", "sum")
    ).reset_index()
)

print("\nSaved:", output_file)

# %% ===================== notebook cell 21 =====================

import wfdb
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

SDDB = PROJECT / "datasets" / "SDDB"
NSRDB = PROJECT / "datasets" / "NSRDB"
METADATA = PROJECT / "metadata"

rows = []

for dataset, folder in [
    ("SDDB", SDDB),
    ("NSRDB", NSRDB)
]:

    for hea_path in sorted(folder.glob("*.hea")):

        record = hea_path.stem
        header = wfdb.rdheader(str(folder / record))

        # Read digital values, not physical mV values
        signal = wfdb.rdrecord(
            str(folder / record),
            physical=False
        )

        for ch in range(header.n_sig):

            x = signal.d_signal[:, ch]
            valid = np.isfinite(x)

            if not valid.any():
                continue

            values = x[valid]
            adc_res = header.adc_res[ch]

            # Nominal signed ADC limits.
            # Verify against WFDB header conventions and actual
            # digital values before treating these as clipping.
            lower_limit = -(2 ** (adc_res - 1))
            upper_limit = (2 ** (adc_res - 1)) - 1

            lower_count = np.sum(values == lower_limit)
            upper_count = np.sum(values == upper_limit)

            # Longest consecutive run at either nominal rail
            rail_mask = (
                (x == lower_limit) |
                (x == upper_limit)
            ) & valid

            padded = np.r_[False, rail_mask, False]
            changes = np.diff(padded.astype(int))

            starts = np.where(changes == 1)[0]
            ends = np.where(changes == -1)[0]

            longest_run = (
                int(np.max(ends - starts))
                if len(starts) else 0
            )

            rows.append({
                "dataset": dataset,
                "record": record,
                "channel_index": ch,
                "channel_name": header.sig_name[ch],
                "adc_resolution": adc_res,
                "digital_min": np.min(values),
                "digital_max": np.max(values),
                "nominal_lower_limit": lower_limit,
                "nominal_upper_limit": upper_limit,
                "valid_samples": len(values),
                "lower_rail_count": int(lower_count),
                "upper_rail_count": int(upper_count),
                "lower_rail_percent": (
                    100 * lower_count / len(values)
                ),
                "upper_rail_percent": (
                    100 * upper_count / len(values)
                ),
                "longest_rail_run_samples": longest_run,
                "longest_rail_run_seconds": (
                    longest_run / header.fs
                )
            })

rail_df = pd.DataFrame(rows)

rail_df.to_csv(
    METADATA / "adc_saturation_verification.csv",
    index=False
)

print("Channels with the highest upper-rail percentages:")

display(
    rail_df.sort_values(
        "upper_rail_percent",
        ascending=False
    ).head(20)
)

print("\nSaved:")
print(METADATA / "adc_saturation_verification.csv")

# %% ===================== notebook cell 22 =====================

import wfdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

SDDB = PROJECT / "datasets" / "SDDB"
METADATA = PROJECT / "metadata"

# Records requiring closer inspection
flagged = {
    "39": [0, 1],
    "41": [0, 1],
    "42": [0, 1],
    "34": [0],
    "35": [0, 1],
    "52": [0, 1]
}

interval_rows = []

for record, channels in flagged.items():

    header = wfdb.rdheader(str(SDDB / record))
    signal = wfdb.rdrecord(
        str(SDDB / record),
        physical=False
    )

    fs = header.fs

    for ch in channels:

        x = signal.d_signal[:, ch]
        valid = np.isfinite(x)

        lower = -(2 ** (header.adc_res[ch] - 1))
        upper = (2 ** (header.adc_res[ch] - 1)) - 1

        rail = (
            ((x == lower) | (x == upper)) & valid
        )

        padded = np.r_[False, rail, False]
        changes = np.diff(padded.astype(int))

        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]

        runs = []

        for start, end in zip(starts, ends):

            duration = (end - start) / fs

            # Save all runs of at least 0.1 seconds
            if duration >= 0.1:

                runs.append((start, end, duration))

                interval_rows.append({
                    "record": record,
                    "channel_index": ch,
                    "start_sample": start,
                    "end_sample": end,
                    "start_seconds": start / fs,
                    "end_seconds": end / fs,
                    "duration_seconds": duration,
                    "rail_type": (
                        "upper" if np.any(x[start:end] == upper)
                        else "lower"
                    )
                })

        if not runs:
            continue

        # Visualize the longest clipping interval
        start, end, duration = max(
            runs, key=lambda r: r[2]
        )

        # Include 5 seconds before and after the interval
        left = max(0, start - int(5 * fs))
        right = min(len(x), end + int(5 * fs))

        t = np.arange(left, right) / fs

        plt.figure(figsize=(15, 4))
        plt.plot(t, x[left:right], linewidth=0.7)
        plt.axvspan(
            start / fs,
            end / fs,
            alpha=0.2,
            label="ADC rail interval"
        )

        plt.title(
            f"SDDB {record} | Channel {ch} | "
            f"Longest rail run: {duration:.3f} seconds"
        )
        plt.xlabel("Time (seconds)")
        plt.ylabel("Digital amplitude")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

interval_df = pd.DataFrame(interval_rows)

interval_df.to_csv(
    METADATA / "adc_clipping_intervals.csv",
    index=False
)

print("Clipping intervals of at least 0.1 seconds:")
display(interval_df)

print(
    "\nSaved:",
    METADATA / "adc_clipping_intervals.csv"
)

# %% ===================== notebook cell 23 =====================

import pandas as pd
from pathlib import Path

PROJECT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

METADATA = PROJECT / "metadata"

intervals = pd.read_csv(
    METADATA / "adc_clipping_intervals.csv"
)

# Total duration and interval count per record/channel
summary = (
    intervals
    .groupby(["record", "channel_index"])
    .agg(
        interval_count=("duration_seconds", "count"),
        total_clipping_seconds=("duration_seconds", "sum"),
        longest_interval_seconds=("duration_seconds", "max"),
        median_interval_seconds=("duration_seconds", "median")
    )
    .reset_index()
)

# Add total record/channel duration in seconds
summary["recording_duration_seconds"] = summary["record"].map(
    lambda r: None
)

# Recover actual recording duration from headers
import wfdb

SDDB = PROJECT / "datasets" / "SDDB"

for idx, row in summary.iterrows():
    header = wfdb.rdheader(
        str(SDDB / str(row["record"]))
    )
    summary.loc[idx, "recording_duration_seconds"] = (
        header.sig_len / header.fs
    )

summary["clipping_duration_percent"] = (
    100 * summary["total_clipping_seconds"] /
    summary["recording_duration_seconds"]
)

summary = summary.sort_values(
    "clipping_duration_percent",
    ascending=False
)

summary.to_csv(
    METADATA / "adc_clipping_record_summary.csv",
    index=False
)

display(summary)

print(
    "\nSaved:",
    METADATA / "adc_clipping_record_summary.csv"
)

# %% ===================== notebook cell 24 =====================
import pandas as pd
from pathlib import Path

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

files = [
    ROOT / "metadata" / "adc_clipping_intervals.csv",
    ROOT / "metadata" / "vf_onset_manifest.csv",
    ROOT / "metadata" / "full_record_signal_quality.csv"
]

for file in files:
    df = pd.read_csv(file)
    print("\nFILE:", file.name)
    print("Columns:", df.columns.tolist())
    print(df.head(2).to_string(index=False))

# %% ===================== notebook cell 25 =====================

import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)
META = ROOT / "metadata"

clip_path = META / "adc_clipping_intervals.csv"
onset_path = META / "vf_onset_manifest.csv"

clips = pd.read_csv(clip_path)
onsets = pd.read_csv(onset_path)

# Only records with a documented VF onset
onsets = onsets[onsets["onset_within_record"] == True].copy()

# Sort clipping intervals for efficient overlap calculations
clips = clips.sort_values(
    ["record", "channel_index", "start_seconds"]
)

window_rows = []

for _, event in onsets.iterrows():

    record = int(event["record"])
    fs = float(event["fs"])
    vf_time_sec = float(event["vf_onset_min"]) * 60
    record_duration_sec = float(event["record_duration_min"]) * 60

    # Positive prediction timestamps:
    # T-30, T-29, ..., T-10 minutes
    positive_times = [
        vf_time_sec - minute * 60
        for minute in range(30, 9, -1)
    ]

    # Distant-negative prediction timestamps:
    # From minute 5 through T-90, at 1-minute intervals.
    last_negative_time = vf_time_sec - 90 * 60

    negative_times = (
        np.arange(300, last_negative_time + 0.001, 60)
        if last_negative_time >= 300
        else np.array([])
    )

    candidate_windows = [
        ("positive", t) for t in positive_times
    ] + [
        ("distant_negative", float(t)) for t in negative_times
    ]

    for channel in [0, 1]:

        channel_clips = clips[
            (clips["record"] == record) &
            (clips["channel_index"] == channel)
        ].copy()

        starts = channel_clips["start_seconds"].to_numpy()
        ends = channel_clips["end_seconds"].to_numpy()

        for window_class, prediction_time in candidate_windows:

            window_start = prediction_time - 300
            window_end = prediction_time

            # Find clipping intervals that begin before this window ends
            candidate_end_idx = np.searchsorted(
                starts, window_end, side="left"
            )

            candidate_starts = starts[:candidate_end_idx]
            candidate_ends = ends[:candidate_end_idx]

            # Calculate exact overlap with the five-minute input
            overlaps = np.maximum(
                0,
                np.minimum(candidate_ends, window_end) -
                np.maximum(candidate_starts, window_start)
            )

            positive_overlaps = overlaps[overlaps > 0]

            clipped_seconds = float(positive_overlaps.sum())
            clipped_percent = clipped_seconds / 300 * 100

            window_rows.append({
                "record": record,
                "channel_index": channel,
                "window_class": window_class,
                "vf_onset_min": event["vf_onset_min"],
                "prediction_time_min": prediction_time / 60,
                "window_start_min": window_start / 60,
                "window_end_min": window_end / 60,
                "clipped_seconds": clipped_seconds,
                "clipped_percent": clipped_percent,
                "overlapping_clip_intervals": int(
                    np.sum(positive_overlaps > 0)
                ),
                "has_clipping": clipped_seconds > 0
            })

window_audit = pd.DataFrame(window_rows)

# Save detailed window-level results
detail_path = META / "candidate_window_clipping_audit.csv"
window_audit.to_csv(detail_path, index=False)

# Summarize by record, channel and window class
summary = (
    window_audit
    .groupby(
        ["record", "channel_index", "window_class"],
        as_index=False
    )
    .agg(
        total_windows=("has_clipping", "size"),
        windows_with_clipping=("has_clipping", "sum"),
        mean_clipped_percent=("clipped_percent", "mean"),
        maximum_clipped_percent=("clipped_percent", "max"),
        total_clipped_seconds=("clipped_seconds", "sum")
    )
)

summary["windows_with_clipping_percent"] = (
    summary["windows_with_clipping"] /
    summary["total_windows"] * 100
)

summary_path = META / "candidate_window_clipping_summary.csv"
summary.to_csv(summary_path, index=False)

print("Detailed audit saved:", detail_path)
print("Summary saved:", summary_path)

print("\nWINDOW COUNTS")
print(
    window_audit.groupby(
        ["window_class"]
    ).size()
)

print("\nSUMMARY")
display(
    summary.sort_values(
        ["window_class", "record", "channel_index"]
    ).round(4)
)

print("\nMOST AFFECTED WINDOWS")
display(
    window_audit[
        window_audit["has_clipping"]
    ].sort_values(
        "clipped_percent", ascending=False
    ).head(25).round(4)
)

# %% ===================== notebook cell 26 =====================

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import KFold

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)
META = ROOT / "metadata"

manifest = pd.read_csv(META / "vf_onset_manifest.csv")

# Only documented VF records
vf = manifest[
    manifest["onset_within_record"].astype(bool)
].copy()

# SDDB record number corresponds to the subject number
vf["patient_id"] = vf["record"].astype(str)

# Verify one record per patient
assert vf["patient_id"].is_unique
assert len(vf) == 20, f"Expected 20 VF subjects, found {len(vf)}"

# Reproducible patient-level five-fold split
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

vf["fold"] = -1

for fold, (_, test_idx) in enumerate(kf.split(vf)):
    vf.loc[vf.index[test_idx], "fold"] = fold + 1

# Save fold assignment
fold_path = META / "patient_level_folds.csv"

vf[[
    "record",
    "patient_id",
    "official_vf_onset",
    "vf_onset_min",
    "has_95min_history",
    "fold"
]].sort_values("fold").to_csv(fold_path, index=False)

print("Patient-level folds saved:", fold_path)
print("\nFOLD DISTRIBUTION")

for fold in sorted(vf["fold"].unique()):
    test_records = vf.loc[
        vf["fold"] == fold, "record"
    ].tolist()

    train_records = vf.loc[
        vf["fold"] != fold, "record"
    ].tolist()

    print(f"\nFold {fold}")
    print("Test VF subjects:", test_records)
    print("Training VF subjects:", len(train_records))

print("\nTotal VF subjects:", len(vf))
print("Unique patients:", vf["patient_id"].nunique())
print("Folds:", vf["fold"].nunique())
