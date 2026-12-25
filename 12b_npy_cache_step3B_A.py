# =============================================================================
# STEP 3B-A - build the .npy memory-map cache that Step 3B-B reads
# UATF-VF | Study 1
#
# NOTE: the original Colab cell for this step was not saved in the notebook.
# This script was written for the repository from what Step 3B-B expects:
#   experiments/step3B_npy_cache_v1/
#       <dataset>/<record>_ch<k>_signal.npy        (float32, 1-D, 128 Hz)
#       <dataset>/<record>_ch<k>_invalid_mask.npy  (bool, 1-D, same length)
#       step3B_npy_cache_manifest.csv  (source_npz_path, signal_npy_path,
#                                       invalid_mask_npy_path)
#       step3B_npy_cache_summary.json  ({"status": "PASS", ...})
# It only copies the arrays saved by Step 1 preprocessing (03_preprocessing_v3.py)
# into uncompressed .npy files; it changes no values.
# =============================================================================

import os
import json
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get(
    "UATF_ROOT",
    "/content/drive/MyDrive/UATF_VF_Prediction_Thesis_Part_II"
))

SOURCE_FOLDERS = {
    "SDDB": ROOT / "preprocessed_v3" / "SDDB_128Hz",
    "NSRDB": ROOT / "preprocessed_v3" / "NSRDB_128Hz",
}

CACHE_DIR = ROOT / "experiments" / "step3B_npy_cache_v1"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

rows = []
problems = []

for dataset, folder in SOURCE_FOLDERS.items():
    npz_files = sorted(glob.glob(str(folder / "*.npz")))
    print(f"{dataset}: {len(npz_files)} preprocessed files in {folder}")

    out_folder = CACHE_DIR / dataset
    out_folder.mkdir(parents=True, exist_ok=True)

    for npz_path in npz_files:
        with np.load(npz_path, allow_pickle=False) as data:
            signal = np.asarray(data["signal"], dtype=np.float32)
            invalid_mask = np.asarray(data["invalid_mask"], dtype=np.bool_)

        if signal.ndim != 1 or invalid_mask.ndim != 1:
            problems.append(f"not 1-D: {npz_path}")
            continue
        if len(signal) != len(invalid_mask):
            problems.append(f"length mismatch: {npz_path}")
            continue

        stem = Path(npz_path).stem            # e.g. SDDB_30_ch0
        signal_path = out_folder / f"{stem}_signal.npy"
        mask_path = out_folder / f"{stem}_invalid_mask.npy"

        np.save(signal_path, signal)
        np.save(mask_path, invalid_mask)

        # read back once to confirm the copy is exact
        if not np.array_equal(np.load(signal_path, mmap_mode="r"), signal):
            problems.append(f"signal copy differs: {npz_path}")
        if not np.array_equal(np.load(mask_path, mmap_mode="r"), invalid_mask):
            problems.append(f"mask copy differs: {npz_path}")

        rows.append({
            "dataset": dataset,
            "source_npz_path": str(Path(npz_path)),
            "signal_npy_path": str(signal_path.relative_to(CACHE_DIR)),
            "invalid_mask_npy_path": str(mask_path.relative_to(CACHE_DIR)),
            "n_samples": int(len(signal)),
            "invalid_fraction": float(invalid_mask.mean()),
        })

manifest = pd.DataFrame(rows)
manifest.to_csv(CACHE_DIR / "step3B_npy_cache_manifest.csv", index=False)

status = "PASS" if rows and not problems else "FAIL"
summary = {
    "status": status,
    "n_files": len(rows),
    "problems": problems,
    "cache_dir": str(CACHE_DIR),
}
with open(CACHE_DIR / "step3B_npy_cache_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("Files cached:", len(rows))
print("Problems:", len(problems))
print("Status:", status)
