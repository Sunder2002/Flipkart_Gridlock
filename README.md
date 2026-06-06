# Flipkart Gridlock Hackathon Submission

## Overview

This repository contains a complete end-to-end production-style traffic demand forecasting pipeline for the Flipkart Gridlock challenge. The solution is designed for reproducibility, robust validation, and clean submission packaging.

## Repository Structure

- `feature_engineering.py` — builds spatiotemporal and hierarchical features from raw `dataset/train.csv` and `dataset/test.csv`.
- `train_pipeline.py` — trains a robust ensemble with LightGBM, XGBoost, and CatBoost using purged time-series folds, target transformation, null importance selection, and Nelder-Mead ensemble blending.
- `cleanup.py` — safely removes stale generated outputs and handles locked files on Windows.
- `run.bat` — orchestrates cleanup, environment setup, dependency install, feature generation, training, and packaging.
- `requirements.txt` — Python package dependencies.
- `FINAL_SUBMISSION.csv` — generated leaderboard submission file.
- `pipeline.log` — detailed training log for diagnostics.
- `dataset/` — raw input files and feature outputs.

## Setup and Execution

### Windows (recommended)

1. Open PowerShell in the repository root.
2. Run:

```bat
run.bat
```

This executes:
- `cleanup.py` to remove stale output files
- creation/activation of `venv`
- dependency install from `requirements.txt`
- `feature_engineering.py` to build `train_features.csv` and `test_features.csv`
- `train_pipeline.py` to train models and create `FINAL_SUBMISSION.csv`
- package the submission source into `submission_code.zip`

### Manual Python execution

If you prefer manual execution:

```bat
python -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python cleanup.py
python feature_engineering.py
python train_pipeline.py
```

## Output Files

- `FINAL_SUBMISSION.csv` — ready for leaderboard submission.
- `submission_code.zip` — source archive containing the core pipeline files.
- `pipeline.log` — execution trace and model diagnostics.

## Pipeline Summary

This solution is built with the following production-grade design principles:

- **Robust feature engineering**: geographic decoding, distance metrics, lag statistics, rolling demand, grid-based neighbourhood aggregates, hierarchical geohash prefixes, and latent spatial embeddings.
- **Advanced categorical handling**: frequency-based encodings, label encoding with missing handling, and interaction features that preserve categorical semantics.
- **Target stabilization**: Yeo-Johnson target transform for skew correction and more stable model training.
- **Leakage-aware validation**: purged rolling time-series splits reduce boundary leakage for time-dependent demand.
- **Feature pruning**: null importance is used to retain only signal-rich predictors while preserving essential temporal features.
- **Ensemble blending**: LightGBM, XGBoost, and CatBoost are combined using Nelder-Mead weight optimisation, with linear calibration on out-of-fold predictions.
- **Pseudo-labeling**: confident test examples are added in a second stage to improve generalization.

## Notes

- `cleanup.py` is intentionally resilient to locked files and will skip any file that cannot be removed due to active handles.
- The pipeline expects raw input datasets in `dataset/train.csv` and `dataset/test.csv`.
- `run.bat` is optimized for Windows and includes a packaging step for source code.

## Submission Guidance

1. Verify `FINAL_SUBMISSION.csv` is produced successfully.
2. Upload `FINAL_SUBMISSION.csv` to the leaderboard.
3. If source code archive is required, submit `submission_code.zip`.

## Contact

This repository is prepared as a clean, human-readable, expert-grade hackathon submission. Please keep the folder and output files together for review.
