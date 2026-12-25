# UATF-VF: short-term ventricular fibrillation prediction, within-patient reappraisal

Code for the paper *"Evaluation design, not model choice, explains reported accuracy in short-term ventricular fibrillation prediction: a within-patient reappraisal with an uncertainty-aware hybrid HRV–ECG model"* (Study 1 of the MS Data Science thesis "Prediction of Ventricular Arrhythmia Using an Uncertainty-Aware Hybrid Deep Learning Model", SZABIST Islamabad).

The scripts were extracted verbatim from the Google Colab notebook that produced every number in the paper. Only these changes were made:
- Colab shell magics (`!pip`, `%pip`) are commented out.
- One path in Step 3I was redirected to the repository copy of Step 3C (see below).
- Superseded or debugging cells were left out.

## Data (not included)

Both databases are public on PhysioNet:

- **Sudden Cardiac Death Holter Database (SDDB)**: https://doi.org/10.13026/C2W306
- **MIT-BIH Normal Sinus Rhythm Database (NSRDB)**: https://physionet.org/content/nsrdb/1.0.0/

The code expects this layout:

```
/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II/
    datasets/SDDB/     (*.hea, *.dat, *.atr)
    datasets/NSRDB/
    metadata/, metadata_v3/, experiments/   (created by the scripts)
```

To run it somewhere else, change the `ROOT` / `PROJECT` / `PROJECT_ROOT` constant at the top of each script. A few read-only audit cells in Step 2G use the alternative mount points `/content/drive_recovery` or `/content/gdrive`; point them to the same folder.

## Pipeline (run in order)

| # | Script | What it does |
|---|---|---|
| 01 | `phase1_data/01_dataset_inventory_and_header_audit.py` | Record inventory, header audit, annotation-term search |
| 02 | `phase1_data/02_annotation_inspection_vf_onsets_folds.py` | VF-onset manifest, ADC clipping intervals, patient-wise folds |
| 03 | `phase1_data/03_preprocessing_v3.py` | Causal 0.5–40 Hz Butterworth, causal polyphase 250→128 Hz, validity masks, 300-s windows (60-s step), labels (pre-VF 10–30 min, controls ≥90 min) |
| 04 | `phase1_data/04_preprocessing_v3_audit.py` | Read-only integrity audit |
| 05–11 | `phase2_rpeaks_hrv/` | XQRS validation against annotations, NeuroKit2 benchmark, HRV features (mean RR, SDNN, RMSSD, mean HR, SD1, SD2), HRV leakage audit |
| 12 | `phase3_models/12_foldwise_datasets_step3A.py` | Fold manifests: 5 patient-wise outer folds (12 train / 4 validation / 4 test) |
| 12b | `phase3_models/12b_npy_cache_step3B_A.py` | Builds the `.npy` memory-map cache from the Step 1 `.npz` files (see note below) |
| 13 | `phase3_models/13_memmap_dataset_dataloaders_step3B.py` | Memory-mapped paired-lead datasets |
| 14 | `phase3_models/14_model_development_step3C.py` | B1 SVM, B2 RF, B3 CNN, B4 MLP, B5 concatenation, **B6 UATF-Net** (5-member ensemble + MC dropout); seed 2026 |
| 15 | `phase3_models/15_step3C_posttraining_diagnostics.py` | Read-only diagnostics |
| 16 | `phase3_models/16_alarm_evaluation_step3D.py` | Validation-locked alarm evaluation (false-alarm budgets, 30-min refractory) |
| 17 | `phase3_models/17_honest_model_selection_step3E.py` | Model selection on validation patients only |
| 18 | `phase4_analysis/18_calibration_uncertainty.py` | Calibration (raw / temperature / Platt), total–aleatoric–epistemic uncertainty, deferral |
| 19 | `phase4_analysis/19_findings_tables_figures_step3H.py` | Paper tables `S1_T*` and figures `S1_F*` |
| 20 | `phase4_analysis/20_evaluation_design_step3I.py` | Design A (within-patient) vs B (NSRDB controls) vs C (base-paper SDDB vs NSRDB) |
| 21 | `phase4_analysis/21_placebo_timeshift_control_E1.py` | Placebo time-shift control |
| 22 | `phase4_analysis/22_multiplicity_holm_E2.py` | Paired bootstrap + Wilcoxon with Holm correction (Table 2) |
| 23 | `phase4_analysis/23_heng_protocol_head_to_head_E6_E7.py` | Head-to-head with Heng et al. 2025 on their record-level protocol (E6) and a placebo check of that protocol (E7); pre-registered |
| 24 | `phase4_analysis/24_gate_behaviour_and_footprint.py` | Controlled test of the quality gate (ECG corruption, HRV removal) and model size / inference time |
| 25 | `phase4_analysis/25_external_mvtdb_hrv_transfer.py` | External transfer test of the frozen HRV models on the Spontaneous Ventricular Tachyarrhythmia Database (mvtdb); analysis plan saved before predictions |

`notebooks/UATF-VF_Study1_pipeline.ipynb` contains the same cells in the same order, with outputs cleared, for running directly in Colab.

**Step 3I note:** in the notebook, Step 3I rebuilt the frozen Step 3C fold setup by reading cell 85 of the notebook. The script version reads `14_model_development_step3C.py` instead, which holds the same code. Before using any NSRDB score, Step 3I checks that it reproduces the saved Step 3C test predictions (maximum difference ≤1.5e-7 for UATF-Net in the reported run).

## Evaluation protocol in one paragraph

SDDB has 20 patients. Every patient is a test patient exactly once across the 5 outer folds. The primary metric is the mean within-patient AUROC: pre-VF windows are compared with distant control windows of the *same* patient. Nineteen patients are evaluable, because SDDB 37 has no control windows. 95% CIs come from a patient-level bootstrap. Thresholds, temperature/Platt parameters and model choice are fitted on validation patients only. Configuration hash: `33716d7e3ec731f2`.

## Requirements

See `requirements.txt`. The code was run on Google Colab; training (Step 3C) used a GPU runtime.

## Note on Step 3B-A

The Colab cell that converted the V3 `.npz` signals into the `.npy` memory-map cache (`experiments/step3B_npy_cache_v1`) was not saved in the notebook. `12b_npy_cache_step3B_A.py` was written for this repository from what Step 3B-B reads: it copies `signal` and `invalid_mask` from each `.npz` into `.npy` files without changing any value and writes the manifest and the `PASS` summary that Step 3B-B checks. It was tested on synthetic files, not on the original run. Set `UATF_ROOT` to your project folder before running it.

## Citation

See `../CITATION.cff`. Licence: MIT (`../LICENSE`).
