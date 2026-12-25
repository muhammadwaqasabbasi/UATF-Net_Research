"""
Dataset inventory, WFDB header audit and annotation-term search (SDDB, NSRDB).

Extracted verbatim from the project Colab notebook (cells 8, 9, 10, 11, 12, 13, 14, 15).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 8 =====================
PROJECT_ROOT = "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"

SDDB_DIR = f"{PROJECT_ROOT}/datasets/SDDB"
NSRDB_DIR = f"{PROJECT_ROOT}/datasets/NSRDB"

# %% ===================== notebook cell 9 =====================
# [Colab magic, run in a notebook cell] !pip -q install wfdb

import os
import csv
import json
import wfdb
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter
from datetime import datetime

print("WFDB version:", wfdb.__version__)
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)

# %% ===================== notebook cell 10 =====================
PROJECT_ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

SDDB_DIR = PROJECT_ROOT / "datasets" / "SDDB"
NSRDB_DIR = PROJECT_ROOT / "datasets" / "NSRDB"

METADATA_DIR = PROJECT_ROOT / "metadata"
RESULTS_DIR = PROJECT_ROOT / "results"

METADATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

assert SDDB_DIR.exists(), f"SDDB folder not found: {SDDB_DIR}"
assert NSRDB_DIR.exists(), f"NSRDB folder not found: {NSRDB_DIR}"

print("Project:", PROJECT_ROOT)
print("SDDB:", SDDB_DIR)
print("NSRDB:", NSRDB_DIR)
print("Metadata:", METADATA_DIR)
print("Results:", RESULTS_DIR)

# %% ===================== notebook cell 11 =====================
def inventory_dataset(dataset_dir, dataset_name):

    headers = sorted(dataset_dir.glob("*.hea"))

    rows = []

    for header in headers:

        record_name = header.stem
        record_path = dataset_dir / record_name

        related_files = sorted(
            dataset_dir.glob(record_name + ".*")
        )

        extensions = [
            f.suffix.lower().replace(".", "")
            for f in related_files
        ]

        rows.append({
            "dataset": dataset_name,
            "record": record_name,
            "header_exists": header.exists(),
            "signal_files": [
                ext for ext in extensions
                if ext in ["dat", "mat", "wav"]
            ],
            "annotation_extensions": [
                ext for ext in extensions
                if ext not in ["hea", "dat", "mat", "wav"]
            ],
            "all_extensions": extensions
        })

    return pd.DataFrame(rows)


sddb_inventory = inventory_dataset(SDDB_DIR, "SDDB")
nsrdb_inventory = inventory_dataset(NSRDB_DIR, "NSRDB")

print("SDDB records:", len(sddb_inventory))
print("NSRDB records:", len(nsrdb_inventory))

display(sddb_inventory)
display(nsrdb_inventory)

sddb_inventory.to_csv(
    METADATA_DIR / "SDDB_file_inventory.csv",
    index=False
)

nsrdb_inventory.to_csv(
    METADATA_DIR / "NSRDB_file_inventory.csv",
    index=False
)

# %% ===================== notebook cell 12 =====================
def audit_headers(dataset_dir, dataset_name):

    results = []

    for header_file in sorted(dataset_dir.glob("*.hea")):

        record_name = header_file.stem
        record_path = str(dataset_dir / record_name)

        row = {
            "dataset": dataset_name,
            "record": record_name,
            "header_read_success": False,
            "fs": None,
            "n_sig": None,
            "sig_len": None,
            "duration_seconds": None,
            "duration_minutes": None,
            "sig_names": None,
            "units": None,
            "formats": None,
            "comments": None,
            "error": None
        }

        try:
            header = wfdb.rdheader(record_path)

            duration_seconds = (
                header.sig_len / header.fs
                if header.fs and header.sig_len
                else None
            )

            row.update({
                "header_read_success": True,
                "fs": header.fs,
                "n_sig": header.n_sig,
                "sig_len": header.sig_len,
                "duration_seconds": duration_seconds,
                "duration_minutes": (
                    duration_seconds / 60
                    if duration_seconds is not None
                    else None
                ),
                "sig_names": json.dumps(header.sig_name),
                "units": json.dumps(header.units),
                "formats": json.dumps(header.fmt),
                "comments": json.dumps(header.comments)
            })

        except Exception as e:
            row["error"] = str(e)

        results.append(row)

    return pd.DataFrame(results)


sddb_headers = audit_headers(SDDB_DIR, "SDDB")
nsrdb_headers = audit_headers(NSRDB_DIR, "NSRDB")

print("SDDB header audit")
display(sddb_headers)

print("NSRDB header audit")
display(nsrdb_headers)

sddb_headers.to_csv(
    METADATA_DIR / "SDDB_header_audit.csv",
    index=False
)

nsrdb_headers.to_csv(
    METADATA_DIR / "NSRDB_header_audit.csv",
    index=False
)

# %% ===================== notebook cell 13 =====================
def summarize_headers(df, dataset_name):

    print("\n" + "=" * 60)
    print(dataset_name)
    print("=" * 60)

    print("Total records:", len(df))
    print("Successfully read headers:",
          df["header_read_success"].sum())

    print("\nSampling frequencies:")
    print(df["fs"].value_counts(dropna=False))

    print("\nChannel counts:")
    print(df["n_sig"].value_counts(dropna=False))

    print("\nDuration statistics (minutes):")
    print(df["duration_minutes"].describe())

    print("\nRecords with header errors:")
    display(
        df.loc[
            ~df["header_read_success"],
            ["record", "error"]
        ]
    )


summarize_headers(sddb_headers, "SDDB")
summarize_headers(nsrdb_headers, "NSRDB")

# %% ===================== notebook cell 14 =====================
def safe_item(values, index, default=None):
    if values is None or index >= len(values):
        return default
    return values[index]


def inspect_annotations(dataset_dir, dataset_name):

    annotation_summary = []
    annotation_details = []

    for header_file in sorted(dataset_dir.glob("*.hea")):

        record_name = header_file.stem
        record_path = str(dataset_dir / record_name)

        try:
            header = wfdb.rdheader(record_path)
            fs = header.fs
        except Exception:
            fs = None

        for extension in ["atr", "ari"]:

            annotation_path = dataset_dir / f"{record_name}.{extension}"

            if not annotation_path.exists():
                continue

            summary = {
                "dataset": dataset_name,
                "record": record_name,
                "extension": extension,
                "read_success": False,
                "annotation_count": 0,
                "symbol_counts": None,
                "error": None
            }

            try:
                ann = wfdb.rdann(
                    record_path,
                    extension=extension
                )

                symbols = ann.symbol if ann.symbol is not None else []
                counts = Counter(symbols)

                summary.update({
                    "read_success": True,
                    "annotation_count": len(ann.sample),
                    "symbol_counts": json.dumps(dict(counts))
                })

                for i, sample in enumerate(ann.sample):

                    symbol = safe_item(ann.symbol, i, "")
                    aux_note = safe_item(ann.aux_note, i, "")
                    subtype = safe_item(ann.subtype, i, None)
                    chan = safe_item(ann.chan, i, None)
                    num = safe_item(ann.num, i, None)

                    annotation_details.append({
                        "dataset": dataset_name,
                        "record": record_name,
                        "extension": extension,
                        "sample": int(sample),
                        "time_seconds": (
                            float(sample) / fs
                            if fs else None
                        ),
                        "time_minutes": (
                            float(sample) / fs / 60
                            if fs else None
                        ),
                        "symbol": symbol,
                        "aux_note": aux_note,
                        "subtype": subtype,
                        "channel": chan,
                        "num": num
                    })

            except Exception as e:
                summary["error"] = str(e)

            annotation_summary.append(summary)

    return (
        pd.DataFrame(annotation_summary),
        pd.DataFrame(annotation_details)
    )


sddb_ann_summary, sddb_ann_details = inspect_annotations(
    SDDB_DIR, "SDDB"
)

nsrdb_ann_summary, nsrdb_ann_details = inspect_annotations(
    NSRDB_DIR, "NSRDB"
)

print("SDDB annotation summary")
display(sddb_ann_summary)

print("NSRDB annotation summary")
display(nsrdb_ann_summary)

print("SDDB annotation details — first 50 rows")
display(sddb_ann_details.head(50))

print("NSRDB annotation details — first 50 rows")
display(nsrdb_ann_details.head(50))

sddb_ann_summary.to_csv(
    METADATA_DIR / "SDDB_annotation_summary.csv",
    index=False
)

nsrdb_ann_summary.to_csv(
    METADATA_DIR / "NSRDB_annotation_summary.csv",
    index=False
)

sddb_ann_details.to_csv(
    METADATA_DIR / "SDDB_annotation_details.csv",
    index=False
)

nsrdb_ann_details.to_csv(
    METADATA_DIR / "NSRDB_annotation_details.csv",
    index=False
)

print("Annotation inspection files saved.")

# %% ===================== notebook cell 15 =====================
def search_vf_terms(details, dataset_name):

    if details.empty:
        print(f"No readable annotations found for {dataset_name}.")
        return pd.DataFrame()

    text = (
        details["symbol"].fillna("").astype(str)
        + " "
        + details["aux_note"].fillna("").astype(str)
    )

    # Broad search to identify candidate VF-related annotations.
    pattern = r"\b(VF|VFL|VENTRICULAR FIBRILLATION|FIBRILLATION)\b"

    matches = details[text.str.contains(
        pattern,
        case=False,
        regex=True
    )].copy()

    print(f"{dataset_name}: possible VF-related annotation rows:",
          len(matches))

    return matches


sddb_vf_candidates = search_vf_terms(
    sddb_ann_details, "SDDB"
)

nsrdb_vf_candidates = search_vf_terms(
    nsrdb_ann_details, "NSRDB"
)

print("\nSDDB candidate annotations")
display(sddb_vf_candidates)

print("\nNSRDB candidate annotations")
display(nsrdb_vf_candidates)

sddb_vf_candidates.to_csv(
    METADATA_DIR / "SDDB_possible_VF_annotations.csv",
    index=False
)

nsrdb_vf_candidates.to_csv(
    METADATA_DIR / "NSRDB_possible_VF_annotations.csv",
    index=False
)
