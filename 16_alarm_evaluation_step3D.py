"""
Step 3D: alarm preflight and validation-locked sequential alarm evaluation.

Extracted verbatim from the project Colab notebook (cells 89, 146).
Run in Google Colab with the project folder at
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II (see README).
"""

# %% ===================== notebook cell 89 =====================
# ================================================================
# STEP 3D — ALARM EVALUATION PREFLIGHT
# UATF-VF | Read-only inspection | No retraining / no source changes
#
# Purpose:
#   1. Locate Step 3C prediction CSVs.
#   2. Inspect validation/test prediction schemas.
#   3. Identify event timing, prediction timing, uncertainty,
#      signal-quality and validity fields.
#   4. Inspect Step 3A manifests for monitoring-time metadata.
#   5. Save a separate preflight report.
# ================================================================

from pathlib import Path
import pandas as pd
import json
import re
from datetime import datetime

PROJECT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

STEP3C = PROJECT / "experiments" / "step3C_model_development_v3"
STEP3A = PROJECT / "experiments" / "step3A_model_manifests_v3"

OUT = PROJECT / "experiments" / "step3D_alarm_preflight_v1"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("STEP 3D — ALARM EVALUATION PREFLIGHT")
print("=" * 90)

assert PROJECT.exists(), f"Project folder not found: {PROJECT}"
assert STEP3C.exists(), f"Step 3C folder not found: {STEP3C}"

# ------------------------------------------------
# 1. Locate prediction CSV files
# ------------------------------------------------
all_csvs = list(STEP3C.rglob("*.csv"))

prediction_files = [
    p for p in all_csvs
    if any(term in str(p).lower()
           for term in ["prediction", "predictions", "pred"])
]

print(f"\nTotal CSV files under Step 3C: {len(all_csvs)}")
print(f"Potential prediction CSV files: {len(prediction_files)}")

# Select relevant models and both validation/test splits.
model_terms = [
    "b5_concat_ensemble",
    "b6_uatf_ensemble",
    "b6_uatf_mc",
    "b6_uatf_mcdropout",
    "b5_ensemble",
    "b6_ensemble",
]

selected = []
for p in prediction_files:
    name = p.name.lower()
    full = str(p).lower()

    model_match = any(term in full for term in model_terms)
    split_match = any(term in full for term in ["val", "valid", "test"])

    if model_match and split_match:
        selected.append(p)

# If filename conventions differ, use a limited fallback.
if not selected:
    print(
        "\nWARNING: Model/split filename matching found no files. "
        "Using prediction CSVs for schema discovery."
    )
    selected = prediction_files[:20]

selected = sorted(set(selected))

print(f"Selected files for inspection: {len(selected)}")

# ------------------------------------------------
# 2. Inspect prediction schemas and representative rows
# ------------------------------------------------
prediction_report = []

for p in selected:
    try:
        df = pd.read_csv(p, nrows=5)

        info = {
            "file": str(p.relative_to(PROJECT)),
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "sample_rows": df.head(3).replace(
                {float("nan"): None}
            ).to_dict(orient="records")
        }

        prediction_report.append(info)

        print("\n" + "-" * 90)
        print("FILE:", p.relative_to(PROJECT))
        print("COLUMNS:")
        print(list(df.columns))
        print("DTYPES:")
        print(df.dtypes.astype(str).to_dict())
        print("SAMPLE:")
        print(df.head(3).to_string(index=False))

    except Exception as e:
        print(f"\nCould not inspect {p}: {e}")

# ------------------------------------------------
# 3. Inspect Step 3A manifest schemas
# ------------------------------------------------
manifest_report = []

if STEP3A.exists():
    manifest_files = sorted(STEP3A.rglob("*.csv"))

    print("\n" + "=" * 90)
    print("STEP 3A MANIFEST INVENTORY")
    print("=" * 90)
    print("Manifest CSV files:", len(manifest_files))

    for p in manifest_files:
        try:
            df = pd.read_csv(p, nrows=3)

            info = {
                "file": str(p.relative_to(PROJECT)),
                "columns": list(df.columns),
                "dtypes": {c: str(t) for c, t in df.dtypes.items()},
                "sample_rows": df.head(2).replace(
                    {float("nan"): None}
                ).to_dict(orient="records")
            }

            manifest_report.append(info)

            print("\nFILE:", p.relative_to(PROJECT))
            print("COLUMNS:", list(df.columns))
            print("SAMPLE:")
            print(df.head(2).to_string(index=False))

        except Exception as e:
            print(f"Could not inspect {p}: {e}")
else:
    manifest_files = []
    print("\nWARNING: Step 3A manifest directory not found.")

# ------------------------------------------------
# 4. Identify likely timing / quality / uncertainty fields
# ------------------------------------------------
all_prediction_columns = sorted({
    col
    for item in prediction_report
    for col in item["columns"]
})

all_manifest_columns = sorted({
    col
    for item in manifest_report
    for col in item["columns"]
})

keywords = {
    "time_or_index": [
        "time", "timestamp", "sample", "index", "start", "end",
        "window", "offset", "minute", "second"
    ],
    "event_or_label": [
        "label", "target", "event", "vf", "onset", "annotation"
    ],
    "probability_or_prediction": [
        "prob", "score", "pred", "threshold", "logit"
    ],
    "uncertainty": [
        "uncertainty", "entropy", "variance", "std", "member",
        "dropout", "mc"
    ],
    "signal_quality_or_validity": [
        "invalid", "valid", "quality", "sqi", "hrv_available",
        "availability", "mask", "usable"
    ],
    "patient_or_record": [
        "patient", "record", "subject", "fold", "dataset"
    ],
}

def matching_columns(columns, terms):
    return [
        c for c in columns
        if any(term in c.lower() for term in terms)
    ]

field_map = {}

for group, terms in keywords.items():
    field_map[group] = {
        "prediction_csv_fields": matching_columns(
            all_prediction_columns, terms
        ),
        "manifest_fields": matching_columns(
            all_manifest_columns, terms
        )
    }

print("\n" + "=" * 90)
print("FIELD DISCOVERY SUMMARY")
print("=" * 90)

for group, fields in field_map.items():
    print(f"\n{group.upper()}")
    print("  Prediction CSV:", fields["prediction_csv_fields"])
    print("  Manifest:", fields["manifest_fields"])

# ------------------------------------------------
# 5. Save complete report separately
# ------------------------------------------------
report = {
    "created": datetime.now().isoformat(),
    "project_root": str(PROJECT),
    "step3c_prediction_csv_count": len(prediction_files),
    "selected_prediction_files": len(selected),
    "prediction_files": prediction_report,
    "manifest_files": manifest_report,
    "field_discovery": field_map,
}

report_path = OUT / "step3D_preflight_report.json"

with open(report_path, "w") as f:
    json.dump(report, f, indent=2, default=str)

# Compact text summary
summary_path = OUT / "step3D_preflight_summary.txt"

with open(summary_path, "w") as f:
    f.write("STEP 3D — ALARM EVALUATION PREFLIGHT\n")
    f.write("=" * 70 + "\n")
    f.write(f"Prediction CSVs found: {len(prediction_files)}\n")
    f.write(f"Files inspected: {len(selected)}\n")
    f.write(f"Manifest CSVs found: {len(manifest_files)}\n\n")

    for group, fields in field_map.items():
        f.write(f"{group.upper()}\n")
        f.write(
            f"Prediction fields: "
            f"{fields['prediction_csv_fields']}\n"
        )
        f.write(
            f"Manifest fields: {fields['manifest_fields']}\n\n"
        )

print("\n" + "=" * 90)
print("PREFLIGHT COMPLETE")
print("=" * 90)
print("Report:", report_path)
print("Summary:", summary_path)
print("\nNo model was trained.")
print("No Step 3C prediction or model file was modified.")
print("No frozen preprocessing or split artifact was modified.")

# %% ===================== notebook cell 146 =====================
# ============================================================
# UATF-VF | STEP 3D  (re-run on Google Drive: same code as the earlier verified local run, paths only changed)
# VALIDATION-LOCKED SEQUENTIAL ALARM / EVENT-LEVEL EVALUATION
#
# READ-ONLY with respect to Step 3C.
# No training, no model changes, no test-based threshold tuning.
#
# Evaluates saved predictions for:
#   B5_Concat_Ensemble
#   B6_UATF_Ensemble
#   B6_UATF_MCDropout
#
# Threshold selection:
#   On validation patients only, maximize event sensitivity
#   subject to a range of exploratory false-alarm/hour budgets.
#
# Test:
#   Apply the validation-selected threshold unchanged.
#
# IMPORTANT:
#   FAR/hour is estimated only over observed SDDB negative
#   monitoring intervals in the prediction files. No NSRDB
#   predictions are present in this export.
# ============================================================


from pathlib import Path
import json
import numpy as np
import pandas as pd
from datetime import datetime

# ------------------------- CONFIG ----------------------------

ROOT = Path(
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
)

STEP3C = ROOT / "experiments" / "step3C_model_development_v3"
OUT = ROOT / "experiments" / "step3D_alarm_evaluation_v1"
OUT.mkdir(parents=True, exist_ok=True)

FOLDS = ["F1", "F2", "F3", "F4", "F5"]

MODELS = [
    "B5_Concat_Ensemble",
    "B6_UATF_Ensemble",
    "B6_UATF_MCDropout",
]

# Exploratory operating-point scenarios, NOT clinical standards.
FAR_BUDGETS_PER_HOUR = [0.10, 0.25, 0.50, 1.00]

# Alarm logic
REFRACTORY_MIN = 30
STRIDE_SEC = 60
MAX_CONTIGUOUS_GAP_SEC = 90

# Forecast horizon represented in this dataset
MIN_LEAD_MIN = 10
MAX_LEAD_MIN = 30

# Threshold candidates sampled from validation probabilities.
N_THRESHOLD_QUANTILES = 101

REQUIRED_COLUMNS = {
    "patient_id", "prediction_time_sec", "label",
    "lead_time_min", "probability", "threshold"
}

# ------------------------- HELPERS ---------------------------

def load_predictions(fold, model, split):
    path = (
        STEP3C / fold / "predictions" /
        f"{model}_{split}_predictions.csv"
    )

    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")

    df = pd.read_csv(path, low_memory=False)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name}: missing required columns {sorted(missing)}"
        )

    df = df.copy()
    df["patient_id"] = df["patient_id"].astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df["probability"] = pd.to_numeric(
        df["probability"], errors="coerce"
    )
    df["prediction_time_sec"] = pd.to_numeric(
        df["prediction_time_sec"], errors="coerce"
    )
    df["lead_time_min"] = pd.to_numeric(
        df["lead_time_min"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "patient_id", "label", "probability",
            "prediction_time_sec", "lead_time_min"
        ]
    )

    if not set(df["label"].astype(int).unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected labels in {path}")

    df["label"] = df["label"].astype(int)

    if df.empty:
        raise ValueError(f"No usable rows in {path}")

    return df


def estimate_negative_monitoring_hours(df):
    """
    Estimate observed negative monitoring exposure from sampled
    prediction timestamps. A new contiguous block begins when the
    gap between consecutive negative timestamps exceeds 90 seconds.

    Each observed prediction timestamp represents one 60-second
    stride interval, not a full 300-second window.
    """
    negative = df[df["label"] == 0]
    observed_steps = 0

    for _, group in negative.groupby("patient_id"):
        times = np.sort(
            group["prediction_time_sec"].dropna().unique().astype(float)
        )

        if len(times) == 0:
            continue

        cuts = np.where(np.diff(times) > MAX_CONTIGUOUS_GAP_SEC)[0] + 1
        starts = np.r_[0, cuts]
        ends = np.r_[cuts, len(times)]

        for start, end in zip(starts, ends):
            observed_steps += (end - start)

    return observed_steps * STRIDE_SEC / 3600.0


def evaluate_alarm_policy(df, threshold):
    """
    Sequential post-processing:
      - Sort predictions chronologically within each patient.
      - Trigger when probability >= threshold.
      - Apply 30-minute refractory period after every triggered alarm.
      - True early warning: label=1 and lead time in [10, 30] min.
      - False alarm: label=0 and lead time >30 min.
      - Other alarm cases are reported separately.

    Event sensitivity requires an alarm on an actual positive
    forecast window, not merely any alarm somewhere in that patient.
    """
    alarm_rows = []

    for patient_id, group in df.groupby("patient_id"):
        group = group.sort_values("prediction_time_sec")
        last_alarm_time = -np.inf

        for row in group.itertuples(index=False):
            probability = float(row.probability)
            prediction_time = float(row.prediction_time_sec)

            if probability < threshold:
                continue

            if (
                prediction_time - last_alarm_time
                < REFRACTORY_MIN * 60
            ):
                continue

            lead = float(row.lead_time_min)
            label = int(row.label)

            if (
                label == 1
                and MIN_LEAD_MIN <= lead <= MAX_LEAD_MIN
            ):
                alarm_type = "true_early_warning"
            elif label == 0 and lead > MAX_LEAD_MIN:
                alarm_type = "false_alarm"
            else:
                alarm_type = "outside_evaluable_horizon"

            alarm_rows.append({
                "patient_id": patient_id,
                "prediction_time_sec": prediction_time,
                "lead_time_min": lead,
                "probability": probability,
                "alarm_type": alarm_type
            })

            last_alarm_time = prediction_time

    alarms = pd.DataFrame(alarm_rows)

    positive_rows = df[
        (df["label"] == 1)
        & df["lead_time_min"].between(
            MIN_LEAD_MIN, MAX_LEAD_MIN, inclusive="both"
        )
    ]

    positive_patients = sorted(
        positive_rows["patient_id"].unique().tolist()
    )

    if len(alarms):
        true_alarms = alarms[
            alarms["alarm_type"] == "true_early_warning"
        ]
        false_alarms = alarms[
            alarms["alarm_type"] == "false_alarm"
        ]
        outside_alarms = alarms[
            alarms["alarm_type"] == "outside_evaluable_horizon"
        ]

        detected_patients = set(true_alarms["patient_id"].unique())
        detected_count = len(detected_patients)

        # Earliest successful warning per detected event:
        # earliest timestamp corresponds to the largest lead time.
        first_warning_leads = (
            true_alarms.sort_values("prediction_time_sec")
            .groupby("patient_id")["lead_time_min"]
            .first()
        )

        false_alarm_count = len(false_alarms)
        outside_count = len(outside_alarms)
        total_alarm_count = len(alarms)
    else:
        detected_count = 0
        first_warning_leads = pd.Series(dtype=float)
        false_alarm_count = 0
        outside_count = 0
        total_alarm_count = 0

    negative_hours = estimate_negative_monitoring_hours(df)

    positive_window_predictions = (
        (
            (df["label"] == 1)
            & (df["probability"] >= threshold)
            & df["lead_time_min"].between(
                MIN_LEAD_MIN, MAX_LEAD_MIN, inclusive="both"
            )
        ).sum()
    )

    negative_window_predictions = (
        (
            (df["label"] == 0)
            & (df["probability"] >= threshold)
        ).sum()
    )

    n_positive_windows = len(positive_rows)
    n_negative_windows = int((df["label"] == 0).sum())

    return {
        "threshold": float(threshold),
        "positive_events": len(positive_patients),
        "detected_events": detected_count,
        "missed_events": len(positive_patients) - detected_count,
        "event_sensitivity": (
            detected_count / len(positive_patients)
            if positive_patients else np.nan
        ),
        "false_alarm_episodes": false_alarm_count,
        "outside_horizon_alarm_episodes": outside_count,
        "total_alarm_episodes": total_alarm_count,
        "negative_monitoring_hours": negative_hours,
        "false_alarms_per_hour": (
            false_alarm_count / negative_hours
            if negative_hours > 0 else np.nan
        ),
        "median_first_warning_lead_min": (
            float(first_warning_leads.median())
            if len(first_warning_leads) else np.nan
        ),
        "mean_first_warning_lead_min": (
            float(first_warning_leads.mean())
            if len(first_warning_leads) else np.nan
        ),
        "positive_window_sensitivity": (
            positive_window_predictions / n_positive_windows
            if n_positive_windows else np.nan
        ),
        "negative_window_false_positive_rate": (
            negative_window_predictions / n_negative_windows
            if n_negative_windows else np.nan
        ),
        "positive_windows": n_positive_windows,
        "negative_windows": n_negative_windows
    }


def make_threshold_candidates(validation_df, original_threshold):
    probabilities = validation_df["probability"].to_numpy(dtype=float)

    quantiles = np.linspace(
        0.0, 1.0, N_THRESHOLD_QUANTILES
    )

    candidates = np.quantile(probabilities, quantiles)
    candidates = np.r_[
        candidates,
        float(original_threshold),
        np.nextafter(float(np.max(probabilities)), np.inf)
    ]

    return np.unique(candidates)


def select_validation_threshold(validation_df, budget, candidates):
    rows = []

    for threshold in candidates:
        metrics = evaluate_alarm_policy(validation_df, threshold)
        rows.append(metrics)

    sweep = pd.DataFrame(rows)
    sweep["far_budget_per_hour"] = budget
    sweep["budget_feasible"] = (
        sweep["false_alarms_per_hour"] <= budget
    )

    feasible = sweep[sweep["budget_feasible"]].copy()

    if feasible.empty:
        # Should rarely occur because the no-alarm threshold is included.
        selected = sweep.sort_values(
            [
                "false_alarms_per_hour",
                "event_sensitivity",
                "threshold"
            ],
            ascending=[True, False, False]
        ).iloc[0]
        feasible_flag = False
    else:
        # Primary: maximize event sensitivity.
        # Tie-break 1: lower validation false-alarm rate.
        # Tie-break 2: higher threshold.
        selected = feasible.sort_values(
            [
                "event_sensitivity",
                "false_alarms_per_hour",
                "threshold"
            ],
            ascending=[False, True, False]
        ).iloc[0]
        feasible_flag = True

    return selected.to_dict(), sweep, feasible_flag


# ------------------------- MAIN ------------------------------

print("=" * 80)
print("UATF-VF STEP 3D | VALIDATION-LOCKED ALARM EVALUATION")
print("=" * 80)

all_sweeps = []
selected_rows = []
test_rows = []
original_threshold_rows = []
data_checks = []

for fold in FOLDS:
    for model in MODELS:

        print(f"\nProcessing {fold} | {model}")

        validation = load_predictions(fold, model, "validation")
        test = load_predictions(fold, model, "test")

        # Check that the existing threshold was fixed in validation
        # and transferred unchanged to test.
        val_thresholds = validation["threshold"].dropna().unique()
        test_thresholds = test["threshold"].dropna().unique()

        if len(val_thresholds) != 1 or len(test_thresholds) != 1:
            raise ValueError(
                f"{fold}/{model}: expected one threshold per split; "
                f"validation={val_thresholds}, test={test_thresholds}"
            )

        original_threshold = float(val_thresholds[0])

        if not np.isclose(
            original_threshold, float(test_thresholds[0])
        ):
            raise ValueError(
                f"{fold}/{model}: validation/test threshold mismatch"
            )

        # Data scope checks
        data_checks.append({
            "fold": fold,
            "model": model,
            "validation_rows": len(validation),
            "test_rows": len(test),
            "validation_patients": validation["patient_id"].nunique(),
            "test_patients": test["patient_id"].nunique(),
            "validation_positive_windows": int(
                (validation["label"] == 1).sum()
            ),
            "test_positive_windows": int(
                (test["label"] == 1).sum()
            ),
            "validation_original_threshold": original_threshold,
            "test_original_threshold": float(test_thresholds[0]),
            "threshold_transfer_match": True
        })

        # Existing threshold benchmark on untouched test predictions
        original_metrics = evaluate_alarm_policy(
            test, original_threshold
        )
        original_metrics.update({
            "fold": fold,
            "model": model,
            "evaluation": "existing_validation_F1_threshold"
        })
        original_threshold_rows.append(original_metrics)

        # Threshold candidates are generated from validation only.
        candidates = make_threshold_candidates(
            validation, original_threshold
        )

        for budget in FAR_BUDGETS_PER_HOUR:

            selected, sweep, feasible = select_validation_threshold(
                validation, budget, candidates
            )

            sweep["fold"] = fold
            sweep["model"] = model
            all_sweeps.append(sweep)

            selected_rows.append({
                "fold": fold,
                "model": model,
                "far_budget_per_hour": budget,
                "selected_threshold": selected["threshold"],
                "validation_event_sensitivity": selected[
                    "event_sensitivity"
                ],
                "validation_false_alarms_per_hour": selected[
                    "false_alarms_per_hour"
                ],
                "validation_detected_events": selected[
                    "detected_events"
                ],
                "validation_positive_events": selected[
                    "positive_events"
                ],
                "validation_false_alarm_episodes": selected[
                    "false_alarm_episodes"
                ],
                "budget_feasible": feasible,
                "selection_source": "validation_only"
            })

            # Apply locked threshold to test without any adjustment.
            test_metrics = evaluate_alarm_policy(
                test, float(selected["threshold"])
            )
            test_metrics.update({
                "fold": fold,
                "model": model,
                "far_budget_per_hour": budget,
                "validation_selected_threshold": selected["threshold"],
                "validation_event_sensitivity": selected[
                    "event_sensitivity"
                ],
                "validation_false_alarms_per_hour": selected[
                    "false_alarms_per_hour"
                ],
                "validation_budget_feasible": feasible
            })
            test_rows.append(test_metrics)

# ------------------------- SAVE OUTPUTS ----------------------

sweep_df = pd.concat(all_sweeps, ignore_index=True)
selected_df = pd.DataFrame(selected_rows)
test_df = pd.DataFrame(test_rows)
original_df = pd.DataFrame(original_threshold_rows)
checks_df = pd.DataFrame(data_checks)

sweep_df.to_csv(
    OUT / "validation_threshold_sweep.csv", index=False
)
selected_df.to_csv(
    OUT / "validation_selected_thresholds.csv", index=False
)
test_df.to_csv(
    OUT / "test_alarm_metrics_by_fold.csv", index=False
)
original_df.to_csv(
    OUT / "test_existing_threshold_alarm_metrics.csv", index=False
)
checks_df.to_csv(
    OUT / "prediction_integrity_checks.csv", index=False
)

# Aggregate test metrics across outer folds.
aggregate_rows = []

for (model, budget), group in test_df.groupby(
    ["model", "far_budget_per_hour"]
):
    total_events = int(group["positive_events"].sum())
    total_detected = int(group["detected_events"].sum())
    total_false_alarms = int(group["false_alarm_episodes"].sum())
    total_negative_hours = float(
        group["negative_monitoring_hours"].sum()
    )

    aggregate_rows.append({
        "model": model,
        "far_budget_per_hour": budget,
        "folds": group["fold"].nunique(),
        "total_positive_events": total_events,
        "total_detected_events": total_detected,
        "pooled_event_sensitivity": (
            total_detected / total_events if total_events else np.nan
        ),
        "macro_fold_event_sensitivity": group[
            "event_sensitivity"
        ].mean(),
        "total_false_alarm_episodes": total_false_alarms,
        "total_observed_negative_hours": total_negative_hours,
        "pooled_false_alarms_per_hour": (
            total_false_alarms / total_negative_hours
            if total_negative_hours else np.nan
        ),
        "macro_fold_false_alarms_per_hour": group[
            "false_alarms_per_hour"
        ].mean(),
        "median_fold_median_lead_min": group[
            "median_first_warning_lead_min"
        ].median()
    })

aggregate_df = pd.DataFrame(aggregate_rows)
aggregate_df.to_csv(
    OUT / "test_alarm_metrics_aggregate.csv", index=False
)

# Dataset-level timing and scope summary
all_test_frames = []

for fold in FOLDS:
    all_test_frames.append(
        load_predictions(fold, "B6_UATF_Ensemble", "test")
    )

all_test = pd.concat(all_test_frames, ignore_index=True)

negative_leads = all_test.loc[
    all_test["label"] == 0, "lead_time_min"
]
positive_leads = all_test.loc[
    all_test["label"] == 1, "lead_time_min"
]

summary = {
    "project": "UATF-VF Thesis Part II",
    "step": "3D",
    "created": datetime.now().isoformat(),
    "status": "POSTHOC_ALARM_EVALUATION_COMPLETE",
    "models": MODELS,
    "folds": FOLDS,
    "threshold_selection": (
        "Maximum validation event sensitivity subject to "
        "exploratory false-alarm/hour budget"
    ),
    "test_threshold_tuning": False,
    "refractory_period_min": REFRACTORY_MIN,
    "prediction_stride_sec": STRIDE_SEC,
    "max_gap_for_contiguous_negative_monitoring_sec":
        MAX_CONTIGUOUS_GAP_SEC,
    "forecast_horizon_min": [MIN_LEAD_MIN, MAX_LEAD_MIN],
    "observed_test_negative_lead_min": {
        "minimum": float(negative_leads.min()),
        "maximum": float(negative_leads.max())
    },
    "observed_test_positive_lead_min": {
        "minimum": float(positive_leads.min()),
        "maximum": float(positive_leads.max())
    },
    "far_budgets_per_hour": FAR_BUDGETS_PER_HOUR,
    "important_limitations": [
        "This is post-hoc sequential alarm filtering, not a temporal sequence model.",
        "False-alarm/hour uses observed SDDB negative prediction intervals only.",
        "No NSRDB prediction files were included in the supplied export.",
        "The 30-90 minute pre-onset interval is not represented in the supplied labelled windows.",
        "This evaluation does not establish prospective clinical performance."
    ],
    "outputs": [
        "validation_threshold_sweep.csv",
        "validation_selected_thresholds.csv",
        "test_alarm_metrics_by_fold.csv",
        "test_alarm_metrics_aggregate.csv",
        "test_existing_threshold_alarm_metrics.csv",
        "prediction_integrity_checks.csv"
    ]
}

with open(OUT / "step3D_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 80)
print("STEP 3D COMPLETED")
print("=" * 80)

print("\nEXISTING THRESHOLD TEST RESULTS:")
print(
    original_df.groupby("model").agg(
        events=("positive_events", "sum"),
        detected=("detected_events", "sum"),
        false_alarms=("false_alarm_episodes", "sum"),
        negative_hours=("negative_monitoring_hours", "sum")
    ).to_string()
)

print("\nVALIDATION-LOCKED TEST AGGREGATES:")
print(aggregate_df.to_string(index=False))

print("\nSaved to:", OUT)
print("No Step 3C files were modified.")
