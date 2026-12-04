import argparse
from pathlib import Path

from src.config import DATA_PROCESSED_DIR, DEFAULT_TEST_BEARINGS
from src.data_sorter import download_test_subset, sort_downloaded_data
from src.feature_extraction import build_feature_dataset
from src.train_evaluate import run_training_pipeline
from src.visualize import generate_all_plots


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Fault Electric Motor Diagnosis ML Pipeline")
    parser.add_argument("--download-test", action="store_true", help="Download the 4-bearing Paderborn test subset")
    parser.add_argument("--sort", action="store_true", help="Sort raw .rar/.mat files from --download-dir")
    parser.add_argument("--download-dir", type=str, default="~/Downloads", help="Source folder for downloaded Paderborn files")
    parser.add_argument("--extract", action="store_true", help="Run signal processing & feature extraction")
    parser.add_argument("--train", action="store_true", help="Train models, run RFE, and compute permutation importance")
    parser.add_argument("--plot", action="store_true", help="Generate evaluation and EDA figures into results/figures/")
    parser.add_argument("--all", action="store_true", help="Run sort, extract, train, and plot sequentially")
    parser.add_argument("--bearings", nargs="+", default=None, help="Optional bearing codes (e.g., K001 KA01 KI01 KB23)")
    return parser.parse_args()


def main():
    args = parse_args()
    features_csv = DATA_PROCESSED_DIR / "paderborn_features.csv"

    if args.download_test:
        dl_path = Path(args.download_dir).expanduser()
        files = download_test_subset(dl_path, args.bearings or DEFAULT_TEST_BEARINGS)
        print(f"Downloaded {len(files)} archives to {dl_path}")

    if args.sort or args.all:
        counts = sort_downloaded_data(args.download_dir, bearings=args.bearings)
        print("Sorted .mat files by fault class:", counts)

    if args.extract or args.all:
        df = build_feature_dataset(output_csv=features_csv)
        print(f"Extracted {len(df)} windows -> {features_csv}")

    if args.train or args.all:
        out = run_training_pipeline(features_csv=features_csv)
        print("\n=== Model Benchmark Summary ===")
        print(out["metrics_df"].to_string(index=False))
        print("\n=== Permutation Feature Importance ===")
        print(out["importance_df"].to_string(index=False))

    if args.plot or args.all:
        saved = generate_all_plots(features_csv=features_csv)
        print(f"Saved {len(saved)} figures to results/figures/")


if __name__ == "__main__":
    main()
