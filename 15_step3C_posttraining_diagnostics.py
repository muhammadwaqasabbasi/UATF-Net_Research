"""
Read-only post-training diagnostics and row-alignment analysis.

Extracted verbatim from the project Colab notebook (cells 87, 88).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 87 =====================
# =============================================================================
# STEP 3C — NON-DESTRUCTIVE POST-TRAINING DIAGNOSTIC
# UATF-VF | Reads saved validation/test predictions only
#
# Does NOT:
#   - train or retrain models
#   - modify checkpoints, predictions, manifests, or frozen preprocessing
#   - tune thresholds on test data
#
# Creates a new diagnostic output directory.
# =============================================================================

from pathlib import Path
import re
import json
import warnings
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
)

warnings.filterwarnings("ignore")

# ------------------------------- PATHS ---------------------------------------
ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)
STEP3C = ROOT / "experiments" / "step3C_model_development_v3"

if not STEP3C.exists():
    raise FileNotFoundError(f"Step 3C folder not found: {STEP3C}")

# Never overwrite an existing diagnostic directory.
BASE_OUT = ROOT / "experiments" / "step3C_posthoc_diagnostic_v1"
OUT = BASE_OUT
suffix = 2
while OUT.exists():
    OUT = BASE_OUT.with_name(f"{BASE_OUT.name}_{suffix:02d}")
    suffix += 1
OUT.mkdir(parents=True, exist_ok=False)

print("=" * 90)
print("STEP 3C — POST-TRAINING DIAGNOSTIC")
print("=" * 90)
print("Step 3C source:", STEP3C)
print("New diagnostic output:", OUT)

# -------------------------- DISCOVER PREDICTIONS -----------------------------
prediction_dirs = sorted(STEP3C.glob("F*/predictions"))
if not prediction_dirs:
    raise FileNotFoundError(
        "No F*/predictions directories found under Step 3C."
    )

csv_files = []
for folder in prediction_dirs:
    csv_files.extend(folder.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "Prediction directories exist, but no CSV files were found."
    )

print("\nPrediction CSV files discovered:", len(csv_files))
for p in csv_files:
    print(" -", p.relative_to(STEP3C))

# -------------------------- LOAD PREDICTION FILES ----------------------------
frames = []
file_inventory = []

for path in csv_files:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        file_inventory.append({
            "file": str(path.relative_to(STEP3C)),
            "status": "READ_ERROR",
            "rows": None,
            "columns": str(e),
        })
        continue

    # Normalize column names without changing source files.
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Keep only prediction tables containing the essential fields.
    if not {"label", "probability"}.issubset(df.columns):
        file_inventory.append({
            "file": str(path.relative_to(STEP3C)),
            "status": "SKIPPED_NOT_PREDICTION_TABLE",
            "rows": len(df),
            "columns": ", ".join(df.columns),
        })
        continue

    # Infer fold from the path.
    fold_match = re.search(r"(F[1-5])", str(path.relative_to(STEP3C)))
    fold = fold_match.group(1) if fold_match else "UNKNOWN"

    # Infer split from column first, then filename.
    if "split" not in df.columns:
        low_name = path.name.lower()
        if "validation" in low_name or "val_" in low_name:
            df["split"] = "validation"
        elif "test" in low_name:
            df["split"] = "test"
        else:
            df["split"] = "unknown"

    df["split"] = (
        df["split"].astype(str).str.lower().str.strip()
        .replace({
            "val": "validation",
            "valid": "validation",
            "testing": "test",
        })
    )

    df["fold"] = fold
    df["source_file"] = str(path.relative_to(STEP3C))

    # A model name should normally be present in the saved prediction table.
    if "model" not in df.columns:
        df["model"] = path.stem

    frames.append(df)
    file_inventory.append({
        "file": str(path.relative_to(STEP3C)),
        "status": "LOADED_PREDICTIONS",
        "rows": len(df),
        "columns": ", ".join(df.columns),
    })

inventory_df = pd.DataFrame(file_inventory)
inventory_df.to_csv(OUT / "prediction_file_inventory.csv", index=False)

if not frames:
    raise RuntimeError(
        "No usable prediction CSVs found. See prediction_file_inventory.csv."
    )

data = pd.concat(frames, ignore_index=True, sort=False)

# ---------------------------- TYPE VALIDATION --------------------------------
required = ["fold", "split", "model", "label", "probability"]
missing = [c for c in required if c not in data.columns]
if missing:
    raise ValueError(f"Missing essential prediction columns: {missing}")

data["label"] = pd.to_numeric(data["label"], errors="coerce")
data["probability"] = pd.to_numeric(data["probability"], errors="coerce")

if "threshold" in data.columns:
    data["threshold"] = pd.to_numeric(data["threshold"], errors="coerce")
if "predicted_label" in data.columns:
    data["predicted_label"] = pd.to_numeric(
        data["predicted_label"], errors="coerce"
    )

invalid_rows = (
    data["label"].isna()
    | data["probability"].isna()
    | ~data["label"].isin([0, 1])
    | ~data["probability"].between(0, 1)
)

invalid_df = data.loc[invalid_rows].copy()
invalid_df.to_csv(OUT / "invalid_prediction_rows.csv", index=False)

data = data.loc[~invalid_rows].copy()
data["label"] = data["label"].astype(int)

data = data[data["split"].isin(["validation", "test"])].copy()

if data.empty:
    raise RuntimeError(
        "No rows labelled validation/val or test were found. "
        "Inspect prediction_file_inventory.csv and the saved split column."
    )

print("\nUsable prediction rows:", len(data))
print("Folds:", sorted(data["fold"].unique()))
print("Models:", sorted(data["model"].astype(str).unique()))
print("Splits:", sorted(data["split"].unique()))
print("Invalid rows excluded from metrics:", len(invalid_df))

# ---------------------------- DUPLICATE AUDIT --------------------------------
key_candidates = [
    "fold", "split", "model", "dataset", "record_id",
    "patient_id", "start_idx", "end_idx"
]
key_cols = [c for c in key_candidates if c in data.columns]

if len(key_cols) < 5:
    print(
        "\nWARNING: Not all expected identity columns exist. "
        "Duplicate detection will use available columns:",
        key_cols
    )

duplicate_mask = data.duplicated(subset=key_cols, keep=False)
duplicates = data.loc[duplicate_mask].sort_values(key_cols)
duplicates.to_csv(OUT / "duplicate_prediction_rows.csv", index=False)

duplicate_summary = (
    data.groupby(["fold", "split", "model"], dropna=False)
    .apply(
        lambda g: pd.Series({
            "rows": len(g),
            "duplicate_rows": int(
                g.duplicated(
                    subset=[c for c in key_cols if c not in ["fold", "split", "model"]],
                    keep=False
                ).sum()
            )
        }),
        include_groups=False
    )
    .reset_index()
)
duplicate_summary.to_csv(
    OUT / "duplicate_summary_by_fold_model.csv", index=False
)

# -------------------------- PREDICTION CONSISTENCY ----------------------------
consistency_rows = []

for (fold, split, model), g in data.groupby(
    ["fold", "split", "model"], dropna=False
):
    row = {
        "fold": fold,
        "split": split,
        "model": model,
        "n_rows": len(g),
        "n_patients": (
            g["patient_id"].nunique()
            if "patient_id" in g.columns else np.nan
        ),
        "n_records": (
            g["record_id"].nunique()
            if "record_id" in g.columns else np.nan
        ),
        "positive_windows": int(g["label"].sum()),
        "negative_windows": int((g["label"] == 0).sum()),
        "prevalence": float(g["label"].mean()),
        "prob_min": float(g["probability"].min()),
        "prob_max": float(g["probability"].max()),
        "threshold_unique_count": (
            int(g["threshold"].nunique(dropna=True))
            if "threshold" in g.columns else np.nan
        ),
        "predicted_label_mismatch_count": np.nan,
    }

    if "threshold" in g.columns and "predicted_label" in g.columns:
        valid = g["threshold"].notna() & g["predicted_label"].notna()
        expected = (
            g.loc[valid, "probability"].to_numpy()
            >= g.loc[valid, "threshold"].to_numpy()
        ).astype(int)
        actual = g.loc[valid, "predicted_label"].astype(int).to_numpy()
        row["predicted_label_mismatch_count"] = int(
            np.sum(expected != actual)
        )

    consistency_rows.append(row)

consistency_df = pd.DataFrame(consistency_rows)
consistency_df.to_csv(
    OUT / "prediction_consistency_by_fold_model.csv", index=False
)

# ----------------------- VALIDATION-TO-TEST THRESHOLDS ------------------------
threshold_rows = []

if "threshold" in data.columns:
    for (fold, model), g in data.groupby(["fold", "model"], dropna=False):
        v = g.loc[g["split"] == "validation", "threshold"].dropna()
        t = g.loc[g["split"] == "test", "threshold"].dropna()

        v_unique = np.sort(v.unique())
        t_unique = np.sort(t.unique())

        validation_threshold = (
            float(v_unique[0]) if len(v_unique) == 1 else np.nan
        )
        test_threshold = (
            float(t_unique[0]) if len(t_unique) == 1 else np.nan
        )

        threshold_rows.append({
            "fold": fold,
            "model": model,
            "validation_threshold_values": "|".join(
                map(str, v_unique.tolist())
            ),
            "test_threshold_values": "|".join(
                map(str, t_unique.tolist())
            ),
            "validation_threshold_unique_count": len(v_unique),
            "test_threshold_unique_count": len(t_unique),
            "single_validation_threshold": validation_threshold,
            "single_test_threshold": test_threshold,
            "threshold_transfer_match": (
                bool(np.isclose(validation_threshold, test_threshold))
                if len(v_unique) == 1 and len(t_unique) == 1
                else False
            ),
        })

threshold_df = pd.DataFrame(threshold_rows)
threshold_df.to_csv(
    OUT / "validation_to_test_threshold_audit.csv", index=False
)

# ------------------------------ METRICS ---------------------------------------
def safe_ap(y, p):
    if len(np.unique(y)) < 2:
        return np.nan
    return float(average_precision_score(y, p))

def safe_auc(y, p):
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, p))

def calculate_metrics(g, threshold=None):
    y = g["label"].to_numpy(dtype=int)
    p = g["probability"].to_numpy(dtype=float)
    prevalence = float(y.mean())

    result = {
        "n": len(g),
        "positive_windows": int(y.sum()),
        "negative_windows": int((y == 0).sum()),
        "prevalence": prevalence,
        "prevalence_pr_auc_reference": prevalence,
        "pr_auc": safe_ap(y, p),
        "roc_auc": safe_auc(y, p),
        "brier_score": float(brier_score_loss(y, p)),
        # Brier score for a constant predictor equal to the observed prevalence.
        "prevalence_brier_reference": float(prevalence * (1 - prevalence)),
    }

    if threshold is not None and np.isfinite(threshold):
        pred = (p >= threshold).astype(int)
        result.update({
            "threshold": float(threshold),
            "precision": float(precision_score(
                y, pred, zero_division=0
            )),
            "recall_sensitivity": float(recall_score(
                y, pred, zero_division=0
            )),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "predicted_positive_windows": int(pred.sum()),
        })
    else:
        result.update({
            "threshold": np.nan,
            "precision": np.nan,
            "recall_sensitivity": np.nan,
            "f1": np.nan,
            "predicted_positive_windows": np.nan,
        })

    return result

fold_metric_rows = []

for (fold, split, model), g in data.groupby(
    ["fold", "split", "model"], dropna=False
):
    threshold = np.nan

    if "threshold" in g.columns:
        vals = g["threshold"].dropna().unique()
        if len(vals) == 1:
            threshold = float(vals[0])

    m = calculate_metrics(g, threshold)
    m.update({"fold": fold, "split": split, "model": model})
    fold_metric_rows.append(m)

fold_metrics = pd.DataFrame(fold_metric_rows)
fold_metrics.to_csv(OUT / "fold_level_metrics.csv", index=False)

# -------------------------- PATIENT-LEVEL METRICS -----------------------------
patient_rows = []

if "patient_id" in data.columns:
    for (fold, split, model, patient), g in data.groupby(
        ["fold", "split", "model", "patient_id"], dropna=False
    ):
        threshold = np.nan

        if "threshold" in g.columns:
            vals = g["threshold"].dropna().unique()
            if len(vals) == 1:
                threshold = float(vals[0])

        m = calculate_metrics(g, threshold)
        m.update({
            "fold": fold,
            "split": split,
            "model": model,
            "patient_id": patient,
            "record_ids": (
                "|".join(sorted(g["record_id"].astype(str).unique()))
                if "record_id" in g.columns else ""
            ),
        })
        patient_rows.append(m)

patient_metrics = pd.DataFrame(patient_rows)
if not patient_metrics.empty:
    patient_metrics.to_csv(
        OUT / "patient_level_metrics.csv", index=False
    )

# --------------------- POSITIVE-PATIENT EVENT DETECTION -----------------------
# This is a patient/event-level warning indicator:
# Did the model predict at least one positive window for that positive patient?
# It is NOT yet a full alarm-system evaluation or false alarms/hour analysis.

event_rows = []

if "patient_id" in data.columns:
    for (fold, split, model, patient), g in data.groupby(
        ["fold", "split", "model", "patient_id"], dropna=False
    ):
        true_positive_patient = bool((g["label"] == 1).any())

        threshold = np.nan
        if "threshold" in g.columns:
            vals = g["threshold"].dropna().unique()
            if len(vals) == 1:
                threshold = float(vals[0])

        if np.isfinite(threshold):
            any_positive_prediction = bool(
                (g["probability"] >= threshold).any()
            )
        else:
            any_positive_prediction = np.nan

        event_rows.append({
            "fold": fold,
            "split": split,
            "model": model,
            "patient_id": patient,
            "has_positive_forecast_windows": true_positive_patient,
            "any_positive_prediction_in_patient": any_positive_prediction,
            "positive_windows": int(g["label"].sum()),
            "total_windows": len(g),
            "record_ids": (
                "|".join(sorted(g["record_id"].astype(str).unique()))
                if "record_id" in g.columns else ""
            ),
        })

event_df = pd.DataFrame(event_rows)
if not event_df.empty:
    event_df.to_csv(
        OUT / "patient_event_detection_detail.csv", index=False
    )

    event_summary = (
        event_df.groupby(["fold", "split", "model"], dropna=False)
        .apply(
            lambda g: pd.Series({
                "positive_patients": int(
                    g["has_positive_forecast_windows"].sum()
                ),
                "positive_patients_detected": int(
                    (
                        g["has_positive_forecast_windows"]
                        & g["any_positive_prediction_in_patient"].eq(True)
                    ).sum()
                ),
                "positive_patient_event_sensitivity": (
                    float(
                        (
                            g["has_positive_forecast_windows"]
                            & g["any_positive_prediction_in_patient"].eq(True)
                        ).sum()
                        / g["has_positive_forecast_windows"].sum()
                    )
                    if g["has_positive_forecast_windows"].sum() > 0
                    else np.nan
                ),
            }),
            include_groups=False
        )
        .reset_index()
    )
    event_summary.to_csv(
        OUT / "patient_event_detection_summary.csv", index=False
    )

# --------------------- MACRO FOLD SUMMARY (TEST ONLY) -------------------------
test_metrics = fold_metrics[fold_metrics["split"] == "test"].copy()

macro_rows = []
for model, g in test_metrics.groupby("model"):
    macro_rows.append({
        "model": model,
        "folds": int(g["fold"].nunique()),
        "macro_mean_pr_auc": float(g["pr_auc"].mean()),
        "macro_sd_pr_auc": float(g["pr_auc"].std(ddof=1)),
        "macro_mean_roc_auc": float(g["roc_auc"].mean()),
        "macro_mean_brier": float(g["brier_score"].mean()),
        "macro_mean_prevalence_reference": float(
            g["prevalence_pr_auc_reference"].mean()
        ),
        "macro_mean_prevalence_brier_reference": float(
            g["prevalence_brier_reference"].mean()
        ),
        "folds_pr_auc_above_prevalence": int(
            (g["pr_auc"] > g["prevalence_pr_auc_reference"]).sum()
        ),
        "folds_brier_better_than_prevalence": int(
            (g["brier_score"] < g["prevalence_brier_reference"]).sum()
        ),
        "folds_with_pr_auc": int(g["pr_auc"].notna().sum()),
    })

macro_df = pd.DataFrame(macro_rows).sort_values(
    "macro_mean_pr_auc", ascending=False
)
macro_df.to_csv(OUT / "test_macro_fold_summary.csv", index=False)

# ------------------------ VALIDATION/TEST ROW COUNTS -------------------------
split_counts = (
    data.groupby(["fold", "split", "model"], dropna=False)
    .agg(
        rows=("label", "size"),
        positive_windows=("label", "sum"),
        prevalence=("label", "mean"),
        patients=("patient_id", "nunique")
        if "patient_id" in data.columns else ("label", "size"),
        records=("record_id", "nunique")
        if "record_id" in data.columns else ("label", "size"),
    )
    .reset_index()
)
split_counts.to_csv(OUT / "split_counts.csv", index=False)

# ---------------------------- SUMMARY REPORT --------------------------------
summary = {
    "status": "DIAGNOSTIC_COMPLETE",
    "source_directory": str(STEP3C),
    "diagnostic_directory": str(OUT),
    "prediction_csv_files_found": len(csv_files),
    "usable_prediction_rows": int(len(data)),
    "invalid_rows_excluded": int(len(invalid_df)),
    "duplicate_rows_flagged": int(len(duplicates)),
    "folds_found": sorted(data["fold"].astype(str).unique().tolist()),
    "models_found": sorted(data["model"].astype(str).unique().tolist()),
    "splits_found": sorted(data["split"].astype(str).unique().tolist()),
    "threshold_column_available": "threshold" in data.columns,
    "predicted_label_column_available": "predicted_label" in data.columns,
    "patient_id_available": "patient_id" in data.columns,
    "record_id_available": "record_id" in data.columns,
    "important_interpretation": [
        "Macro fold PR-AUC is the primary comparison in this diagnostic.",
        "Fold prevalence is the no-skill PR-AUC reference.",
        "Prevalence Brier reference is calculated using each fold's observed prevalence.",
        "Patient-level event sensitivity means at least one positive window was predicted for that positive patient.",
        "This is not a false-alarms-per-hour or lead-time alarm-system evaluation.",
        "Do not tune thresholds using test labels."
    ],
}

with open(OUT / "diagnostic_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# ------------------------------- DISPLAY --------------------------------------
print("\n" + "=" * 90)
print("TEST PERFORMANCE — MACRO FOLD SUMMARY")
print("=" * 90)
display(macro_df.round(4))

print("\n" + "=" * 90)
print("VALIDATION-TO-TEST THRESHOLD TRANSFER")
print("=" * 90)
if not threshold_df.empty:
    display(threshold_df)
else:
    print("No threshold column was available in the saved prediction CSVs.")

print("\n" + "=" * 90)
print("DUPLICATE ROW AUDIT")
print("=" * 90)
print("Rows flagged as duplicates:", len(duplicates))
display(duplicate_summary)

print("\n" + "=" * 90)
print("PREDICTION CONSISTENCY")
print("=" * 90)
display(consistency_df)

print("\n" + "=" * 90)
print("PATIENT EVENT DETECTION SUMMARY")
print("=" * 90)
if (OUT / "patient_event_detection_summary.csv").exists():
    display(pd.read_csv(OUT / "patient_event_detection_summary.csv"))
else:
    print("Patient-level event summary unavailable.")

print("\n" + "=" * 90)
print("DIAGNOSTIC FINISHED — ORIGINAL STEP 3C FILES NOT MODIFIED")
print("=" * 90)
print("Reports saved to:", OUT)
print("Key files:")
for name in [
    "prediction_file_inventory.csv",
    "duplicate_prediction_rows.csv",
    "prediction_consistency_by_fold_model.csv",
    "validation_to_test_threshold_audit.csv",
    "fold_level_metrics.csv",
    "patient_level_metrics.csv",
    "patient_event_detection_detail.csv",
    "patient_event_detection_summary.csv",
    "test_macro_fold_summary.csv",
    "diagnostic_summary.json",
]:
    p = OUT / name
    if p.exists():
        print(" -", p.name)

# %% ===================== notebook cell 88 =====================
# =============================================================================
# STEP 3C — FOCUSED PATIENT / EVENT / ROW-ALIGNMENT ANALYSIS
# Read-only analysis of existing prediction files. No training or overwriting.
# =============================================================================

from pathlib import Path
import numpy as np
import pandas as pd
import json

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)
STEP3C = ROOT / "experiments" / "step3C_model_development_v3"

# Use aggregate/single models only; exclude M1-M5 individual ensemble members.
TARGETS = [
    "B1_HRV_RBF_SVM",
    "B3_ECG_CNN",
    "B5_Concat_Single",
    "B5_Concat_Ensemble",
    "B6_UATF_Single",
    "B6_UATF_Ensemble",
    "B6_UATF_MCDropout",
]

BASE_OUT = ROOT / "experiments" / "step3C_focused_patient_analysis_v1"
OUT = BASE_OUT
i = 2
while OUT.exists():
    OUT = BASE_OUT.with_name(f"{BASE_OUT.name}_{i:02d}")
    i += 1
OUT.mkdir(parents=True)

# Identity fields used to compare whether models were evaluated on identical rows.
IDENTITY = [
    "dataset", "record_id", "patient_id", "start_idx", "end_idx"
]

def read_prediction(fold, model, split):
    path = (
        STEP3C / fold / "predictions" /
        f"{model}_{split}_predictions.csv"
    )
    if not path.exists():
        return None

    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = {"label", "probability"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing label/probability in {path}")

    for c in ["label", "probability", "threshold", "predicted_label"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "predicted_label" not in df.columns:
        if "threshold" not in df.columns:
            raise ValueError(
                f"No predicted_label or threshold column in {path}"
            )
        df["predicted_label"] = (
            df["probability"] >= df["threshold"]
        ).astype(int)

    df["fold"] = fold
    df["model"] = model
    df["split"] = split
    return df

# -------------------------- LOAD TARGET PREDICTIONS --------------------------
all_data = []
missing_files = []

for fold in [f"F{i}" for i in range(1, 6)]:
    for model in TARGETS:
        for split in ["validation", "test"]:
            df = read_prediction(fold, model, split)
            if df is None:
                missing_files.append(
                    f"{fold}/{model}_{split}_predictions.csv"
                )
            else:
                all_data.append(df)

if not all_data:
    raise RuntimeError("No target prediction files were loaded.")

data = pd.concat(all_data, ignore_index=True, sort=False)

print("Loaded rows:", len(data))
print("Missing files:", len(missing_files))
for f in missing_files:
    print("MISSING:", f)

# -------------------------- ROW / LABEL ALIGNMENT ----------------------------
alignment_rows = []

available_identity = [c for c in IDENTITY if c in data.columns]
if not {"patient_id", "record_id"}.issubset(available_identity):
    print(
        "WARNING: patient_id and/or record_id missing. "
        "Alignment check will use the available identity fields."
    )

if not available_identity:
    raise RuntimeError(
        "No usable identity columns found; cannot perform row-alignment audit."
    )

for fold in [f"F{i}" for i in range(1, 6)]:
    for split in ["validation", "test"]:
        subset = data[
            (data["fold"] == fold) & (data["split"] == split)
        ]

        reference_model = "B5_Concat_Ensemble"
        ref = subset[subset["model"] == reference_model].copy()

        if ref.empty:
            reference_model = "B6_UATF_Ensemble"
            ref = subset[subset["model"] == reference_model].copy()

        if ref.empty:
            continue

        ref = ref[available_identity + ["label"]].copy()
        ref = ref.sort_values(available_identity).reset_index(drop=True)

        for model in TARGETS:
            current = subset[subset["model"] == model].copy()
            if current.empty:
                continue

            cur = current[available_identity + ["label"]].copy()
            cur = cur.sort_values(available_identity).reset_index(drop=True)

            same_rows = (
                len(cur) == len(ref)
                and cur[available_identity].equals(ref[available_identity])
            )
            same_labels = (
                same_rows
                and np.array_equal(
                    cur["label"].to_numpy(),
                    ref["label"].to_numpy()
                )
            )

            alignment_rows.append({
                "fold": fold,
                "split": split,
                "reference_model": reference_model,
                "model": model,
                "reference_rows": len(ref),
                "model_rows": len(cur),
                "same_identity_rows": bool(same_rows),
                "same_labels_in_same_order": bool(same_labels),
            })

alignment = pd.DataFrame(alignment_rows)
alignment.to_csv(OUT / "model_row_alignment.csv", index=False)

# --------------------- PATIENT-LEVEL POSITIVE-WINDOW METRICS -----------------
patient_rows = []

if "patient_id" not in data.columns:
    raise RuntimeError("patient_id column missing; patient analysis impossible.")

for (fold, split, model, patient), g in data.groupby(
    ["fold", "split", "model", "patient_id"], dropna=False
):
    y = g["label"].to_numpy(dtype=int)
    pred = g["predicted_label"].fillna(0).to_numpy(dtype=int)

    positive = y == 1
    negative = y == 0

    # Correctly asks whether any labelled pre-VF window was predicted positive.
    detected_positive_windows = int(np.sum(pred[positive] == 1))
    total_positive_windows = int(positive.sum())

    positive_window_recall = (
        detected_positive_windows / total_positive_windows
        if total_positive_windows else np.nan
    )

    detected_event = (
        bool(np.any(pred[positive] == 1))
        if total_positive_windows else np.nan
    )

    false_positive_negative_windows = int(
        np.sum(pred[negative] == 1)
    )
    total_negative_windows = int(negative.sum())

    negative_window_fpr = (
        false_positive_negative_windows / total_negative_windows
        if total_negative_windows else np.nan
    )

    threshold_values = (
        g["threshold"].dropna().unique()
        if "threshold" in g.columns else []
    )

    patient_rows.append({
        "fold": fold,
        "split": split,
        "model": model,
        "patient_id": patient,
        "record_ids": (
            "|".join(sorted(g["record_id"].astype(str).unique()))
            if "record_id" in g.columns else ""
        ),
        "total_windows": len(g),
        "positive_forecast_windows": total_positive_windows,
        "negative_windows": total_negative_windows,
        "detected_positive_forecast_windows": detected_positive_windows,
        "positive_window_recall": positive_window_recall,
        "VF_patient_detected_within_positive_windows": detected_event,
        "false_positive_negative_windows": false_positive_negative_windows,
        "negative_window_false_positive_rate": negative_window_fpr,
        "threshold": (
            float(threshold_values[0])
            if len(threshold_values) == 1 else np.nan
        ),
    })

patient_df = pd.DataFrame(patient_rows)
patient_df.to_csv(OUT / "patient_positive_window_analysis.csv", index=False)

# ------------------------ FOLD-LEVEL EVENT SUMMARY ----------------------------
event_summary = (
    patient_df[patient_df["split"] == "test"]
    .groupby(["fold", "model"], dropna=False)
    .apply(
        lambda g: pd.Series({
            "positive_patients": int(
                g["positive_forecast_windows"].gt(0).sum()
            ),
            "positive_patients_detected": int(
                (
                    g["positive_forecast_windows"].gt(0)
                    & g["VF_patient_detected_within_positive_windows"].eq(True)
                ).sum()
            ),
            "positive_patient_event_sensitivity": (
                float(
                    (
                        g["positive_forecast_windows"].gt(0)
                        & g["VF_patient_detected_within_positive_windows"].eq(True)
                    ).sum()
                    / g["positive_forecast_windows"].gt(0).sum()
                )
                if g["positive_forecast_windows"].gt(0).sum() else np.nan
            ),
            "mean_positive_window_recall": g.loc[
                g["positive_forecast_windows"] > 0,
                "positive_window_recall"
            ].mean(),
            "mean_negative_window_fpr": g.loc[
                g["negative_windows"] > 0,
                "negative_window_false_positive_rate"
            ].mean(),
        }),
        include_groups=False
    )
    .reset_index()
)
event_summary.to_csv(OUT / "test_event_summary_corrected.csv", index=False)

# --------------------------- MACRO EVENT SUMMARY ------------------------------
macro_event = (
    event_summary.groupby("model")
    .agg(
        folds=("fold", "nunique"),
        mean_event_sensitivity=("positive_patient_event_sensitivity", "mean"),
        sd_event_sensitivity=("positive_patient_event_sensitivity", "std"),
        mean_positive_window_recall=("mean_positive_window_recall", "mean"),
        mean_negative_window_fpr=("mean_negative_window_fpr", "mean"),
    )
    .reset_index()
)
macro_event.to_csv(OUT / "test_macro_event_summary.csv", index=False)

# --------------------- PATIENT PERFORMANCE COMPARISON -------------------------
comparison_models = [
    "B5_Concat_Ensemble",
    "B6_UATF_Ensemble",
    "B5_Concat_Single",
    "B6_UATF_Single",
]

patient_comparison = patient_df[
    (patient_df["split"] == "test")
    & (patient_df["model"].isin(comparison_models))
].copy()

patient_comparison.to_csv(
    OUT / "test_patient_comparison.csv", index=False
)

# ------------------------------- DISPLAY --------------------------------------
print("\n" + "=" * 88)
print("MODEL ROW ALIGNMENT")
print("=" * 88)
display(alignment)

print("\nAll model/split rows aligned:",
      bool(
          len(alignment) > 0
          and alignment["same_identity_rows"].all()
          and alignment["same_labels_in_same_order"].all()
      ))

print("\n" + "=" * 88)
print("CORRECTED TEST EVENT SUMMARY")
print("=" * 88)
display(event_summary.round(4))

print("\n" + "=" * 88)
print("MACRO TEST EVENT SUMMARY")
print("=" * 88)
display(macro_event.round(4))

print("\n" + "=" * 88)
print("PATIENT-LEVEL COMPARISON — B5/B6")
print("=" * 88)
display(
    patient_comparison.sort_values(
        ["fold", "patient_id", "model"]
    ).round(4)
)

summary = {
    "status": "COMPLETE",
    "output_directory": str(OUT),
    "loaded_rows": int(len(data)),
    "alignment_all_models_pass": bool(
        len(alignment) > 0
        and alignment["same_identity_rows"].all()
        and alignment["same_labels_in_same_order"].all()
    ),
    "alignment_rows_checked": int(len(alignment)),
    "missing_prediction_files": missing_files,
    "event_definition": (
        "A positive patient is detected only if at least one labelled "
        "pre-VF positive forecast window is predicted positive."
    ),
    "not_evaluated": [
        "false alarms per valid monitoring hour",
        "alarm episode merging and refractory period",
        "warning lead time distribution",
        "uncertainty/SQI-based alarm suppression"
    ]
}

with open(OUT / "focused_analysis_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSaved focused analysis to:", OUT)
print("Original Step 3C outputs were not modified.")
