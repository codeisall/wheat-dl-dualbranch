
import argparse
from pathlib import Path

from wheat_dl.data.io import load_trajectories
from wheat_dl.kinetics.decay_models import fit_all_curves, summarize_model_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit five decay models to DL trajectories.")
    parser.add_argument("--data", type=str, required=True, help="Path to input .xlsx or .csv file.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for output CSVs.")
    parser.add_argument("--label-col", type=str, default="class", help="Label column name.")
    parser.add_argument("--points", type=int, default=200, help="Number of signal channels.")
    parser.add_argument("--dt", type=float, default=0.1, help="Integration interval in seconds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sequences, _, display_labels = load_trajectories(
        args.data,
        label_col=args.label_col,
        points=args.points,
        require_labels=False,
    )
    df_fit = fit_all_curves(sequences, dt=args.dt, labels=display_labels)
    df_summary = summarize_model_comparison(df_fit)

    curves_path = out_dir / "kinetics_all_curves.csv"
    summary_path = out_dir / "kinetics_model_comparison.csv"
    df_fit.to_csv(curves_path, index=False, encoding="utf-8")
    df_summary.to_csv(summary_path, index=False, encoding="utf-8")

    print(f"Fitted {len(df_fit)} trajectories across 5 decay models.")
    print(
        df_summary[
            ["model", "n_params", "r2_mean", "r2_median", "rmse_mean", "aic_mean", "bic_mean", "bic_best_pct"]
        ].to_string(index=False)
    )
    print(f"Saved: {curves_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
