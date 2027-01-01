# wheat-dl-dualbranch

Official core implementation for **"Delayed Luminescence Hyperbolic Kinetics and Dual-Branch Deep Learning for Nondestructive Wheat Cultivar Identification"**, implementing a kinetics-informed dual-branch gated temporal attention network (`Dual-Branch Fusion Net`) for nondestructive discrimination of winter wheat (*Triticum aestivum* L.) cultivars using delayed luminescence (DL) trajectories.

## Repository Structure

```text
wheat-dl-dualbranch/
├── configs/
│   └── config.yaml           # Training and cross-validation settings
├── data/
│   └── sample_dl.xlsx        # Stratified sample dataset (60 trajectories, 15 per cultivar)
├── wheat_dl/
│   ├── config.py             # Typed dataclass configuration and YAML loader
│   ├── data/                 # I/O, PyTorch dataset, leakage-free preprocessor
│   ├── kinetics/             # Five-model decay fitting and 22-D descriptors
│   ├── models/               # Modular blocks, dual-branch network, loss
│   ├── engine/               # Fold trainer and nested 5x5 CV runner
│   └── utils/                # Reproducibility and evaluation metrics
├── scripts/
│   ├── fit_kinetics.py       # Five-model decay kinetics comparison CLI
│   ├── train_cv.py           # Leakage-free nested CV training CLI
│   └── predict.py            # Ensemble inference CLI
├── full_outputs/             # Precomputed outputs from the full 635-trajectory dataset
│   ├── cv_run/               # Checkpoints (25 fold models + preprocessors), OOF predictions, metrics
│   └── kinetics/             # Five-model decay fitting results and summary comparison
├── sample_outputs/           # Reference outputs from the 60-trajectory sample dataset
│   ├── cv_run/               # Checkpoints (25 fold models + preprocessors), OOF predictions, metrics
│   └── kinetics/             # Five-model decay fitting results and summary comparison
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 or newer is recommended. All manuscript results were verified under `Python 3.10.9`, `PyTorch 2.14.1+cpu`, `scikit-learn 1.7.2`, `NumPy 1.26.4`, `SciPy 1.15.3`, and `Pandas 2.3.3`.

```bash
git clone https://github.com/codeisall/wheat-dl-dualbranch.git
cd wheat-dl-dualbranch
pip install -r requirements.txt
pip install -e .
```

## Step-by-Step Usage

### Step 1: Five-Model Decay Kinetics Comparison

Fit all five decay models (linear, single exponential, double exponential, stretched exponential, and hyperbolic Becquerel) and export per-curve parameters and summary metrics:

```bash
python scripts/fit_kinetics.py --data data/sample_dl.xlsx --output-dir outputs/kinetics
```

Outputs generated in `outputs/kinetics/`:
- `kinetics_all_curves.csv`: fitted parameters and goodness-of-fit metrics for each trajectory.
- `kinetics_model_comparison.csv`: aggregated R², RMSE, AIC, BIC, and best-model selection rates.

### Step 2: Train with Leakage-Free Nested 5-Fold Cross-Validation

Run outer 5-fold stratified cross-validation with inner 5-fold ensemble training using `configs/config.yaml`:

```bash
python scripts/train_cv.py --config configs/config.yaml --data data/sample_dl.xlsx --output-dir outputs/cv_run
```

For a faster demonstration run on `data/sample_dl.xlsx`, lower `epochs`, `patience`, and `bootstrap_n` in `configs/config.yaml`.

Outputs generated in `outputs/cv_run/`:
- `checkpoints/`: saved model weights (`*_model.pt`) and fitted fold preprocessors (`*_preprocessor.pkl`).
- `oof_predictions.csv`: pooled out-of-fold predictions, class probabilities, and mean kinetic gate values.
- `metrics_summary.json`: overall, balanced, macro, per-class metrics, confusion matrix, and stratified bootstrap 95% CIs.
- `environment.json`: software versions, hardware metadata, and the exact run configuration.

### Step 3: Evaluation and Ensemble Inference from Saved Checkpoints

To reproduce leakage-free out-of-fold (OOF) metrics directly from saved checkpoints (`checkpoints/` and `environment.json`), pass `--oof`:

```bash
python scripts/predict.py --checkpoint-dir outputs/cv_run --data data/sample_dl.xlsx --oof
```

To run ensemble inference on new trajectories (`.xlsx` or `.csv`) and export predictions:

```bash
python scripts/predict.py --checkpoint-dir outputs/cv_run --data data/sample_dl.xlsx --output outputs/predictions.csv
```

When `--output` is provided, the output CSV contains the predicted cultivar, class probabilities, and mean learned kinetic gate value for each trajectory; if the input file contains ground-truth labels, classification metrics and the confusion matrix are also printed.

## Dataset and Staged Release Policy

- **Peer-Review Release (`data/sample_dl.xlsx`)**: This repository includes a stratified representative sample subset of 60 DL trajectories (15 per cultivar across `Jinmai`, `Yunhan`, `Zhengmai 129`, and `Zhengmai 136`, each with 200 photon-count channels acquired at 0.1 s intervals over 20.0 s). Running the pipeline on this 60-sample subset is intended for functional verification during peer review and will not reproduce the exact pooled metrics obtained on the full 635-sample dataset.
- **Full Release (Upon Acceptance)**: The complete processed dataset (`n = 635` trajectories) will be released in this same repository upon manuscript acceptance. Both the full datase are also available from the corresponding author upon reasonable request during review.

Both single-sheet and multi-sheet `.xlsx` files (as well as `.csv` files) containing 200 numeric signal columns and a label column (`class` by default) are supported.