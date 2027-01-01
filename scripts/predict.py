
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import torch

from wheat_dl.config import DataConfig, EvalConfig, ModelConfig
from wheat_dl.data.io import load_trajectories
from wheat_dl.data.preprocessing import LeakageFreePreprocessor
from wheat_dl.engine.trainer import FoldTrainer
from wheat_dl.kinetics.descriptors import extract_descriptors
from wheat_dl.models.dual_branch import DualBranchFusionNet
from wheat_dl.utils.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_per_class_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ensemble prediction or OOF evaluation with saved fold checkpoints."
    )
    parser.add_argument("--checkpoint-dir", type=str, required=True, help="CV output directory containing checkpoints/.")
    parser.add_argument("--data", type=str, required=True, help="Path to input .xlsx or .csv file.")
    parser.add_argument("--output", type=str, default=None, help="Optional output CSV path for predictions.")
    parser.add_argument(
        "--oof",
        action="store_true",
        help="Reconstruct outer CV folds from environment.json and compute leakage-free OOF metrics.",
    )
    return parser.parse_args()


def _predict_with_checkpoints(
    ckpt_dir: Path,
    model_paths: Sequence[Path],
    model_cfg: ModelConfig,
    sequences: np.ndarray,
    descriptors: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    probs_list: List[np.ndarray] = []
    gate_list: List[np.ndarray] = []
    for mp in model_paths:
        stem = mp.name.replace("_model.pt", "")
        prep_path = ckpt_dir / f"{stem}_preprocessor.pkl"
        if not prep_path.exists():
            raise FileNotFoundError(f"Missing matching preprocessor: {prep_path}")
        preprocessor = LeakageFreePreprocessor.load(prep_path)
        model = DualBranchFusionNet(model_cfg)
        state = torch.load(mp, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        out = FoldTrainer.predict(model, preprocessor, sequences, descriptors)
        probs_list.append(out["probs"])
        gate_list.append(out["gate_mean"])
    return np.mean(probs_list, axis=0), np.mean(gate_list, axis=0)


def _encode_labels(display_labels: np.ndarray, class_names: Sequence[str]) -> np.ndarray:
    label_to_idx = {str(name): idx for idx, name in enumerate(class_names)}
    unknown = sorted({str(v) for v in display_labels if str(v) not in label_to_idx})
    if unknown:
        raise ValueError(f"Found labels not present in environment.json classes {list(class_names)}: {unknown}")
    return np.array([label_to_idx[str(v)] for v in display_labels], dtype=np.int64)


def _print_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    gate_mean: np.ndarray,
    class_names: Sequence[str],
    fold_metrics: Optional[List[Dict[str, float]]] = None,
) -> None:
    overall = compute_classification_metrics(y_true, y_pred)
    per_class = compute_per_class_metrics(y_true, y_pred, class_names)
    cm = compute_confusion_matrix(y_true, y_pred, len(class_names))

    print(
        f"Accuracy: {overall['accuracy']:.4f} ({overall['accuracy'] * 100:.2f}%) | "
        f"Balanced Acc: {overall['balanced_accuracy']:.4f} | "
        f"Macro-F1: {overall['macro_f1']:.4f} | "
        f"Weighted-F1: {overall['weighted_f1']:.4f} | "
        f"Mean gate: {float(gate_mean.mean()):.4f}"
    )
    if fold_metrics:
        fold_str = ", ".join(f"Fold {int(m['fold'])}: {m['accuracy']:.4f}" for m in fold_metrics)
        print(f"Per-fold accuracy -> {fold_str}")

    print("Per-class metrics:")
    df_pc = pd.DataFrame.from_dict(per_class, orient="index")
    print(df_pc.to_string(float_format=lambda x: f"{x:.4f}"))

    print("Confusion matrix (rows=actual, cols=predicted):")
    df_cm = pd.DataFrame(cm, index=list(class_names), columns=list(class_names))
    print(df_cm.to_string())


def main() -> None:
    args = parse_args()
    run_dir = Path(args.checkpoint_dir)
    ckpt_dir = run_dir / "checkpoints"
    env_data = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))

    data_cfg = DataConfig(**env_data["config"]["data"])
    model_cfg = ModelConfig(**env_data["config"]["model"])
    eval_cfg = EvalConfig(**env_data["config"]["eval"])
    class_names: List[str] = list(env_data["classes"])

    sequences, _, display_labels = load_trajectories(
        args.data,
        label_col=data_cfg.label_col,
        points=data_cfg.points,
        exclude_cols=data_cfg.exclude_cols,
        require_labels=args.oof,
    )
    descriptors = extract_descriptors(sequences, dt=data_cfg.dt)

    fold_metrics: Optional[List[Dict[str, float]]] = None
    if args.oof:
        if display_labels is None:
            raise ValueError("Labels are required for --oof evaluation.")
        y_true = _encode_labels(display_labels, class_names)
        outer_cv = StratifiedKFold(
            n_splits=eval_cfg.outer_folds,
            shuffle=True,
            random_state=eval_cfg.split_seed,
        )
        ens_probs = np.zeros((len(sequences), len(class_names)), dtype=np.float64)
        ens_gate = np.zeros(len(sequences), dtype=np.float64)
        fold_metrics = []
        total_ckpts = 0
        for fold, (_, test_idx) in enumerate(outer_cv.split(sequences, y_true)):
            fold_paths = sorted(ckpt_dir.glob(f"fold{fold + 1}_inner*_model.pt"))
            if not fold_paths:
                raise FileNotFoundError(f"No checkpoints found for outer fold {fold + 1} in {ckpt_dir}.")
            total_ckpts += len(fold_paths)
            f_probs, f_gate = _predict_with_checkpoints(
                ckpt_dir, fold_paths, model_cfg, sequences[test_idx], descriptors[test_idx]
            )
            ens_probs[test_idx] = f_probs
            ens_gate[test_idx] = f_gate
            f_met = compute_classification_metrics(y_true[test_idx], f_probs.argmax(axis=1))
            f_met["fold"] = float(fold + 1)
            fold_metrics.append(f_met)
        n_ckpts = total_ckpts
    else:
        model_paths = sorted(ckpt_dir.glob("*_model.pt"))
        if not model_paths:
            raise FileNotFoundError(f"No model checkpoints found in {ckpt_dir}.")
        ens_probs, ens_gate = _predict_with_checkpoints(
            ckpt_dir, model_paths, model_cfg, sequences, descriptors
        )
        n_ckpts = len(model_paths)

    pred_idx = ens_probs.argmax(axis=1)

    if args.output:
        result = {
            "row": np.arange(len(sequences)),
            "predicted": [class_names[int(i)] for i in pred_idx],
            "gate_kinetics_mean": ens_gate,
        }
        if display_labels is not None:
            result["actual"] = [str(v) for v in display_labels]
        for c_idx, cname in enumerate(class_names):
            result[f"prob_{cname}"] = ens_probs[:, c_idx]

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(result).to_csv(out_path, index=False, encoding="utf-8")
        print(f"Predicted {len(sequences)} trajectories using {n_ckpts} checkpoints -> {out_path}")
    else:
        mode = "OOF evaluation" if args.oof else "Ensemble prediction"
        print(f"{mode} on {len(sequences)} trajectories using {n_ckpts} checkpoints:")

    if display_labels is not None:
        y_true = _encode_labels(display_labels, class_names)
        _print_metrics(y_true, pred_idx, ens_gate, class_names, fold_metrics=fold_metrics)


if __name__ == "__main__":
    main()
