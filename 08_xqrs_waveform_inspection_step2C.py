"""
Step 2C: targeted waveform/annotation inspection (records 35, 45, 52).

Extracted verbatim from the project Colab notebook (cells 42).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 42 =====================

# ================================================================
# PHASE 2 — STEP 2C
# Targeted XQRS waveform + annotation inspection
# Records 35, 45 and 52
# READ-ONLY: does not modify V3, XQRS outputs, or annotations
# ================================================================

from pathlib import Path
import re
import ast
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wfdb

warnings.filterwarnings("ignore")

# -------------------------- PATHS -------------------------------

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

NPZ_DIR = ROOT / "preprocessed_v3" / "SDDB_128Hz"
AUDIT_DIR = ROOT / "experiments" / "xqrs_audit_v3"
VALIDATION_FILE = ROOT / "experiments" / "xqrs_validation_windows_v1.csv"
OFFSET_FILE = ROOT / "experiments" / "xqrs_timing_offsets_v1.csv"

OUT_DIR = ROOT / "experiments" / "xqrs_waveform_inspection_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 128
WINDOW_SAMPLES = 300 * FS

# ---------------------- LOAD VALIDATION -------------------------

if not VALIDATION_FILE.exists():
    raise FileNotFoundError(VALIDATION_FILE)

df = pd.read_csv(VALIDATION_FILE)

print("Validation file:", VALIDATION_FILE)
print("Rows:", len(df))
print("Columns:", df.columns.tolist())

required = [
    "record_id", "channel", "start_idx",
    "reference_samples", "detected_samples"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Required columns missing: {missing}")

df["record_id"] = df["record_id"].astype(str).str.replace(
    r"\.0$", "", regex=True
)
df["channel"] = pd.to_numeric(df["channel"], errors="coerce").astype("Int64")
df["start_idx"] = pd.to_numeric(df["start_idx"], errors="coerce")

# ---------------------- HELPER FUNCTIONS ------------------------

def parse_samples(value):
    """Parse sample arrays saved as lists, NumPy strings or JSON-like text."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.array([], dtype=np.int64)

    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=np.int64).ravel()

    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "[]"}:
        return np.array([], dtype=np.int64)

    try:
        parsed = ast.literal_eval(s)
        return np.asarray(parsed, dtype=np.int64).ravel()
    except Exception:
        nums = re.findall(r"-?\d+", s)
        return np.asarray([int(x) for x in nums], dtype=np.int64)


def find_npz(record_id, channel):
    candidates = [
        NPZ_DIR / f"SDDB_{record_id}_ch{channel}.npz",
        NPZ_DIR / f"SDDB_{int(record_id):03d}_ch{channel}.npz",
        NPZ_DIR / f"SDDB_{int(record_id)}_ch{channel}.npz",
    ]
    unique = list(dict.fromkeys(p for p in candidates if p.exists()))
    if len(unique) != 1:
        raise FileNotFoundError(
            f"Expected one NPZ for record {record_id}, channel {channel}; "
            f"found: {unique}"
        )
    return unique[0]


def load_signal(record_id, channel):
    path = find_npz(record_id, channel)
    z = np.load(path)
    signal = np.asarray(z["signal"], dtype=np.float32).squeeze()
    invalid = np.asarray(z["invalid_mask"], dtype=bool).squeeze()

    if signal.ndim != 1 or invalid.ndim != 1:
        raise ValueError(f"Unexpected array dimensions in {path}")

    if len(signal) != len(invalid):
        raise ValueError(f"Signal/mask length mismatch: {path}")

    return signal, invalid, path


def normalize_to_window(samples, start_idx, window_len):
    """
    Convert peak positions to window-relative sample indices.
    Supports arrays saved as either local or absolute positions.
    """
    samples = np.asarray(samples, dtype=np.int64).ravel()
    if len(samples) == 0:
        return samples

    # If positions are beyond the window length, test absolute indexing.
    if np.max(samples) >= window_len:
        local = samples - int(start_idx)
        if np.all((local >= 0) & (local < window_len)):
            return local

    return samples[(samples >= 0) & (samples < window_len)]


def find_annotation_file(record_id):
    """Find an existing SDDB .atr file for this record."""
    dataset_dir = ROOT / "datasets" / "SDDB"
    matches = []

    for p in dataset_dir.rglob("*.atr"):
        digits = re.findall(r"\d+", p.stem)
        if digits and digits[-1] == str(int(record_id)):
            matches.append(p)

    # Prefer an exact stem match if available.
    exact = [p for p in matches if p.stem == str(record_id)]
    if exact:
        matches = exact

    return matches[0] if len(matches) == 1 else None


def get_row(record_id, channel, start_idx=None, group=None):
    sub = df[
        (df["record_id"] == str(record_id)) &
        (df["channel"].astype("Int64") == int(channel))
    ].copy()

    if group is not None and "window_group" in sub.columns:
        sub = sub[
            sub["window_group"].astype(str).str.lower()
            .str.contains(group.lower(), na=False)
        ]

    if start_idx is not None:
        exact = sub[
            np.isclose(sub["start_idx"], int(start_idx), atol=0)
        ]
        if len(exact):
            return exact.iloc[0]

    if len(sub):
        return sub.sort_values("start_idx").iloc[0]

    return None


# ----------------------- TIMING OFFSETS -------------------------

# Frozen Step 2A offsets in samples at 128 Hz.
# These are detector-minus-reference offsets estimated on calibration data.
offsets = {
    ("SDDB", 0): 7,
    ("SDDB", 1): 7,
}

# --------------------- SELECT WINDOWS ---------------------------

selected = []

# Record 35: all six positive windows.
record35_starts = {
    0: [11081728, 11181568, 11196928],
    1: [11127808, 11135488, 11143168],
}

for ch, starts in record35_starts.items():
    for start in starts:
        row = get_row("35", ch, start_idx=start)
        if row is not None:
            selected.append(("R35_positive", row))

# Record 35: one distant-negative comparison per channel.
for ch in [0, 1]:
    row = get_row("35", ch, group="distant")
    if row is not None:
        selected.append(("R35_distant_negative", row))

# Record 45: two severe channel-1 windows plus one comparison.
for start in [8150656, 8196736, 8104576]:
    row = get_row("45", 1, start_idx=start)
    if row is not None:
        selected.append(("R45_channel1_positive", row))

# Record 45: select a channel-0 positive comparison.
r45_ch0 = df[
    (df["record_id"] == "45") &
    (df["channel"].astype("Int64") == 0)
].copy()

if "window_group" in r45_ch0.columns:
    r45_ch0 = r45_ch0[
        r45_ch0["window_group"].astype(str).str.lower()
        .str.contains("positive", na=False)
    ]

if len(r45_ch0):
    selected.append(("R45_channel0_comparison",
                     r45_ch0.sort_values("start_idx").iloc[0]))

# Record 52: the sampled positive windows.
record52_starts = {
    0: [972800, 980480, 1003520],
    1: [980480, 995840, 1003520],
}

for ch, starts in record52_starts.items():
    for start in starts:
        row = get_row("52", ch, start_idx=start)
        if row is not None:
            selected.append(("R52_positive", row))

if not selected:
    raise RuntimeError(
        "No requested windows matched the validation CSV. "
        "Check the printed schema and start_idx values."
    )

print("\nSelected windows:", len(selected))
for label, row in selected:
    print(
        label,
        "| record:", row["record_id"],
        "| channel:", int(row["channel"]),
        "| start:", int(row["start_idx"])
    )

# --------------------- ANNOTATION AUDIT -------------------------

annotation_rows = []

for record_id in ["35", "45", "52"]:
    ann_path = find_annotation_file(record_id)

    if ann_path is None:
        annotation_rows.append({
            "record_id": record_id,
            "annotation_file": None,
            "status": "ANNOTATION_FILE_NOT_FOUND_OR_AMBIGUOUS",
            "total_annotations": np.nan,
            "symbol_counts": None
        })
        continue

    try:
        ann = wfdb.rdann(str(ann_path.with_suffix("")), "atr")
        symbols = np.asarray(ann.symbol, dtype=object)
        counts = pd.Series(symbols).value_counts().to_dict()

        annotation_rows.append({
            "record_id": record_id,
            "annotation_file": str(ann_path),
            "status": "READ_OK",
            "total_annotations": len(ann.sample),
            "symbol_counts": json.dumps(counts)
        })

        print(f"\nRecord {record_id} annotation file:", ann_path)
        print("Total annotation symbols:", len(ann.sample))
        print("Symbol counts:", counts)

    except Exception as e:
        annotation_rows.append({
            "record_id": record_id,
            "annotation_file": str(ann_path),
            "status": f"READ_ERROR: {e}",
            "total_annotations": np.nan,
            "symbol_counts": None
        })

annotation_audit = pd.DataFrame(annotation_rows)
annotation_audit.to_csv(
    OUT_DIR / "annotation_symbol_inventory.csv", index=False
)

# ----------------------- PLOT WINDOWS ---------------------------

diagnostics = []

def make_plot(label, row, plot_number):
    record_id = str(row["record_id"])
    channel = int(row["channel"])
    start_idx = int(row["start_idx"])

    signal, invalid, npz_path = load_signal(record_id, channel)

    end_idx = start_idx + WINDOW_SAMPLES
    if start_idx < 0 or end_idx > len(signal):
        print(
            f"SKIP out-of-range: record {record_id}, channel {channel}, "
            f"start {start_idx}"
        )
        return

    x = signal[start_idx:end_idx].copy()
    bad = invalid[start_idx:end_idx].copy()

    ref_raw = parse_samples(row["reference_samples"])
    det_raw = parse_samples(row["detected_samples"])

    ref = normalize_to_window(ref_raw, start_idx, len(x))
    det = normalize_to_window(det_raw, start_idx, len(x))

    # Apply the already-estimated timing offset to detections.
    offset = offsets.get(("SDDB", channel), 0)
    det_corrected = det - offset
    det_corrected = det_corrected[
        (det_corrected >= 0) & (det_corrected < len(x))
    ]

    # Select a 20-second plot region around the greatest local
    # detection/reference count discrepancy, where references exist.
    plot_len = 20 * FS

    if len(ref) > 0:
        bins = np.arange(0, len(x) + plot_len, plot_len)
        ref_hist, _ = np.histogram(ref, bins=bins)
        det_hist, _ = np.histogram(det_corrected, bins=bins)
        discrepancy = np.abs(ref_hist - det_hist)
        best_bin = int(np.argmax(discrepancy))
        center = min(best_bin * plot_len + plot_len // 2, len(x)-1)
    elif len(det_corrected) > 0:
        center = int(np.median(det_corrected))
    else:
        center = len(x) // 2

    left = max(0, center - plot_len // 2)
    right = min(len(x), left + plot_len)
    left = max(0, right - plot_len)

    xx = np.arange(left, right) / FS
    yy = x[left:right]
    yy_plot = yy.copy()
    yy_plot[bad[left:right]] = np.nan

    ref_local = ref[(ref >= left) & (ref < right)]
    det_local = det_corrected[
        (det_corrected >= left) & (det_corrected < right)
    ]

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(xx, yy_plot, linewidth=0.8, label="Processed ECG")

    if len(ref_local):
        ax.scatter(
            ref_local / FS, x[ref_local],
            marker="|", s=100, linewidths=1.8,
            label="Reference annotations"
        )

    if len(det_local):
        ax.scatter(
            det_local / FS, x[det_local],
            marker="x", s=28, linewidths=1.1,
            label=f"XQRS corrected detections (offset {offset} samples)"
        )

    ax.set_title(
        f"{label} | SDDB record {record_id} | channel {channel} "
        f"| window start {start_idx}"
    )
    ax.set_xlabel("Seconds within 5-minute window")
    ax.set_ylabel("ECG amplitude (mV)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()

    filename = (
        f"{plot_number:02d}_{label}_R{record_id}_ch{channel}_"
        f"{start_idx}.png"
    )
    fig.savefig(OUT_DIR / filename, dpi=160)
    plt.close(fig)

    diagnostics.append({
        "inspection_label": label,
        "record_id": record_id,
        "channel": channel,
        "start_idx": start_idx,
        "n_reference_samples_raw": len(ref_raw),
        "n_reference_samples_in_window": len(ref),
        "n_detected_samples_raw": len(det_raw),
        "n_detected_samples_in_window": len(det),
        "n_detected_after_offset_correction": len(det_corrected),
        "offset_samples": offset,
        "invalid_fraction": float(np.mean(bad)),
        "npz_file": str(npz_path),
        "plot_file": filename
    })


for i, (label, row) in enumerate(selected, start=1):
    try:
        make_plot(label, row, i)
    except Exception as e:
        print(
            f"Plot failed for {label}, record {row['record_id']}, "
            f"channel {row['channel']}: {e}"
        )

# ------------------- RECORD 35 ANNOTATION TIMELINE --------------

# Inspect the actual annotation samples and symbols within each
# selected record-35 positive window. Original annotation fs = 250 Hz.
r35_timeline = []
ann_path = find_annotation_file("35")

if ann_path is not None:
    try:
        ann = wfdb.rdann(str(ann_path.with_suffix("")), "atr")

        ann_samples_128 = np.rint(
            np.asarray(ann.sample, dtype=float) * FS / 250.0
        ).astype(np.int64)

        for label, row in selected:
            if str(row["record_id"]) != "35":
                continue

            start = int(row["start_idx"])
            end = start + WINDOW_SAMPLES
            mask = (ann_samples_128 >= start) & (ann_samples_128 < end)

            symbols_in_window = np.asarray(ann.symbol, dtype=object)[mask]
            samples_in_window = ann_samples_128[mask]

            counts = pd.Series(symbols_in_window).value_counts().to_dict()

            r35_timeline.append({
                "inspection_label": label,
                "record_id": "35",
                "channel": int(row["channel"]),
                "start_idx_128hz": start,
                "end_idx_128hz": end,
                "n_all_annotation_symbols": int(mask.sum()),
                "symbol_counts": json.dumps(counts),
                "first_10_annotation_samples_128hz":
                    json.dumps(samples_in_window[:10].tolist())
            })

    except Exception as e:
        print("Record 35 timeline audit error:", e)

pd.DataFrame(r35_timeline).to_csv(
    OUT_DIR / "record35_window_annotation_timeline.csv",
    index=False
)

# ----------------------- SAVE SUMMARY ---------------------------

diagnostics_df = pd.DataFrame(diagnostics)
diagnostics_df.to_csv(
    OUT_DIR / "waveform_inspection_summary.csv", index=False
)

print("\n" + "=" * 65)
print("STEP 2C WAVEFORM INSPECTION COMPLETED")
print("=" * 65)
print("Output folder:", OUT_DIR)
print("Plots generated:", len(diagnostics_df))
print("Annotation inventory:", OUT_DIR / "annotation_symbol_inventory.csv")
print("Record 35 timeline:",
      OUT_DIR / "record35_window_annotation_timeline.csv")
print("Window summary:",
      OUT_DIR / "waveform_inspection_summary.csv")

if len(diagnostics_df):
    display(diagnostics_df)

display(annotation_audit)

print("\nIMPORTANT:")
print("- No preprocessing or annotation files were changed.")
print("- XQRS detections are shown after the frozen timing-offset correction.")
print("- Reference annotations are shown as stored in the validation windows.")
print("- Visual inspection is diagnostic, not detector approval.")
