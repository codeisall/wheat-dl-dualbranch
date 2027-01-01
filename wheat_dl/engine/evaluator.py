
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
import torch

from wheat_dl.config import ExperimentConfig
from wheat_dl.engine.trainer import FoldTrainer
from wheat_dl.kinetics.descriptors import extract_descriptors
from wheat_dl.utils.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_per_class_metrics,
    stratified_bootstrap_ci,
)
from wheat_dl.utils.reproducibility import collect_environment_metadata


class NestedCVRunner:
    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg

    def run(
        self,
        sequences: np.ndarray,
        display_labels: np.ndarray,
        output_dir: str | Path,
    ) -> Dict[str, object]:
        """Run full nested CV and write predictions, metrics, and checkpoints."""
        cfg = self.cfg
        torch.set_num_threads(cfg.train.threads)

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        ckpt_dir = out / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        descriptors = extract_descriptors(sequences, dt=cfg.data.dt)
        encoder = LabelEncoder()
        y = encoder.fit_transform(display_labels)
        class_names = list(encoder.classes_)
        n_samples = len(y)
        n_classes = len(class_names)

        outer_cv = StratifiedKFold(
            n_splits=cfg.eval.outer_folds,
            shuffle=True,
            random_state=cfg.eval.split_seed,
        )
        outer_splits = list(outer_cv.split(sequences, y))

        fold_metrics: List[Dict[str, object]] = []
        oof_probs = np.zeros((n_samples, n_classes), dtype=np.float64)
        oof_gate = np.zeros(n_samples, dtype=np.float64)

        trainer = FoldTrainer(cfg)
        n_params = 0

        for fold, (dev_idx, test_idx) in enumerate(outer_splits):
            if set(dev_idx) & set(test_idx):
                raise RuntimeError(f"Index leakage detected in outer fold {fold + 1}.")

            if cfg.eval.inner_folds > 1:
                inner_cv = StratifiedKFold(
                    n_splits=cfg.eval.inner_folds,
                    shuffle=True,
                    random_state=cfg.eval.split_seed + 100 + fold,
                )
                inner_splits = [(dev_idx[itr], dev_idx[iva]) for itr, iva in inner_cv.split(dev_idx, y[dev_idx])]
            else:
                itr, iva = train_test_split(
                    dev_idx,
                    test_size=0.25,
                    stratify=y[dev_idx],
                    random_state=cfg.eval.split_seed + fold,
                )
                inner_splits = [(itr, iva)]

            fold_probs_list: List[np.ndarray] = []
            fold_gate_list: List[np.ndarray] = []
            best_epochs: List[int] = []

            for infold, (tr_idx, va_idx) in enumerate(inner_splits):
                seed_run = cfg.train.seed + 100 * fold + 11 * infold
                model, preprocessor, best_ep = trainer.fit(
                    sequences[tr_idx],
                    descriptors[tr_idx],
                    y[tr_idx],
                    sequences[va_idx],
                    descriptors[va_idx],
                    y[va_idx],
                    seed=seed_run,
                )
                n_params = model.count_trainable_parameters()
                best_epochs.append(best_ep)

                stem = f"fold{fold + 1}_inner{infold + 1}"
                torch.save(model.state_dict(), ckpt_dir / f"{stem}_model.pt")
                preprocessor.save(ckpt_dir / f"{stem}_preprocessor.pkl")

                pred_out = trainer.predict(model, preprocessor, sequences[test_idx], descriptors[test_idx])
                fold_probs_list.append(pred_out["probs"])
                fold_gate_list.append(pred_out["gate_mean"])

            ens_probs = np.mean(fold_probs_list, axis=0)
            ens_gate = np.mean(fold_gate_list, axis=0)
            oof_probs[test_idx] = ens_probs
            oof_gate[test_idx] = ens_gate

            f_met = compute_classification_metrics(y[test_idx], ens_probs.argmax(axis=1))
            f_met["fold"] = fold + 1
            f_met["mean_best_epoch"] = float(np.mean(best_epochs))
            fold_metrics.append(f_met)

        oof_preds = oof_probs.argmax(axis=1)
        pooled = compute_classification_metrics(y, oof_preds)
        boot_ci = (
            stratified_bootstrap_ci(
                y, oof_preds, n_boot=cfg.eval.bootstrap_n, seed=cfg.eval.split_seed
            )
            if cfg.eval.bootstrap_n > 0
            else {}
        )
        per_class = compute_per_class_metrics(y, oof_preds, class_names)
        cm = compute_confusion_matrix(y, oof_preds, n_classes)

        pred_data: Dict[str, object] = {
            "row": np.arange(n_samples),
            "actual": [str(v) for v in display_labels],
            "predicted": [class_names[int(i)] for i in oof_preds],
            "gate_kinetics_mean": oof_gate,
        }
        for c_idx, cname in enumerate(class_names):
            pred_data[f"prob_{cname}"] = oof_probs[:, c_idx]
        pd.DataFrame(pred_data).to_csv(out / "oof_predictions.csv", index=False, encoding="utf-8")

        fold_accs = [float(m["accuracy"]) for m in fold_metrics]
        summary = {
            "n_samples": int(n_samples),
            "classes": class_names,
            "n_params": int(n_params),
            "fold_acc_mean": float(np.mean(fold_accs)),
            "fold_acc_sd": float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0,
            "pooled_metrics": pooled,
            "bootstrap_95ci": boot_ci,
            "per_class_metrics": per_class,
            "confusion_matrix": cm.tolist(),
            "mean_gate_kinetics": float(oof_gate.mean()),
            "sd_gate_kinetics": float(oof_gate.std(ddof=1)) if n_samples > 1 else 0.0,
            "fold_metrics": fold_metrics,
        }
        (out / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        env_info = collect_environment_metadata()
        env_info["config"] = cfg.to_dict()
        env_info["classes"] = class_names
        (out / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

        return summary
