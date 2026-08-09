#!/usr/bin/env python3
"""
Single CLI entry point for the availability-forecasting pipeline.

Stages:
  data                    build the dataset cache from raw Parquet (prepare_dataset.py)
  train                   pretrain the foundation model on the cached dataset (train.py)
  transfer                run the transfer-learning strategies configured in
                          .env.yaml (transfer.strategies) on the foundation model (transfer.py)
  predict                 predict one city with a given model and export to parquet (predict.py)

All settings are read from .env.yaml (see src/config.py). All actual source
code lives under src/; this file is the only script kept at the repo root.

Examples
--------
    python main.py data
    python main.py train
    python main.py transfer
    python main.py predict --city aachen --model foundation --split test
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Availability-forecasting pipeline: dataset creation, "
                    "pretraining and transfer learning."
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)

    subparsers.add_parser("data", help="Build the dataset cache from raw Parquet files.")

    subparsers.add_parser("train", help="Pretrain the foundation model on the cached dataset.")

    subparsers.add_parser(
        "transfer",
        help="Run the transfer-learning strategies configured in .env.yaml.",
    )

    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict one city with a given model and export features + predictions to parquet.",
    )
    predict_parser.add_argument("--city", required=True, help="City name to predict.")
    predict_parser.add_argument(
        "--model",
        required=True,
        help="Model to use: 'foundation', 'finetuned' (for this city), or a .pt path.",
    )
    predict_parser.add_argument(
        "--split",
        choices=["all", "train", "val", "test"],
        default="all",
        help="Which split to run and export. Default: all.",
    )
    predict_parser.add_argument(
        "--output",
        default=None,
        help="Optional output parquet path. Defaults to models/predictions_<city>_<model>_<split>.parquet",
    )

    args = parser.parse_args()

    if args.stage == "data":
        from src import prepare_dataset
        prepare_dataset.main()
    elif args.stage == "train":
        from src import train
        train.main()
    elif args.stage == "transfer":
        from src import transfer
        transfer.main()
    elif args.stage == "predict":
        from src import predict

        predict.main([
            "--city", args.city,
            "--model", args.model,
            "--split", args.split,
            "--output", args.output,
        ] if args.output is not None else [
            "--city", args.city,
            "--model", args.model,
            "--split", args.split,
        ])


if __name__ == "__main__":
    main()

