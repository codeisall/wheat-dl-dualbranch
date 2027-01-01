
import argparse

from wheat_dl.config import load_config
from wheat_dl.data.io import load_trajectories
from wheat_dl.engine.evaluator import NestedCVRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DualBranchFusionNet with nested CV.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--data", type=str, required=True, help="Path to input .xlsx or .csv file.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for outputs and checkpoints.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    sequences, _, display_labels = load_trajectories(
        args.data,
        label_col=cfg.data.label_col,
        points=cfg.data.points,
        exclude_cols=cfg.data.exclude_cols,
        require_labels=True,
    )
    runner = NestedCVRunner(cfg)
    summary = runner.run(sequences, display_labels, args.output_dir)

    pooled = summary["pooled_metrics"]
    print(
        f"Completed nested CV on {summary['n_samples']} trajectories | "
        f"Params: {summary['n_params']:,} | "
        f"OOF Acc: {pooled['accuracy']:.4f} | "
        f"Macro-F1: {pooled['macro_f1']:.4f} | "
        f"Mean gate: {summary['mean_gate_kinetics']:.4f}"
    )
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
