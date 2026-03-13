#!/usr/bin/env python3
"""
Train a simple linear regression model (height_cm ~ age) on the
dataset at datasets/age_height.csv and save the fitted model.

Usage:
  python scripts/save_age_height_model.py \
      --input datasets/age_height.csv \
      --output-dir deployed_models \
      --model-filename age_height_linear_regression.joblib
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]

# takes the .csv file and the linear_regersson model and combines it to produce a trained version 
def parse_args() -> argparse.Namespace:
    root = project_root()
    p = argparse.ArgumentParser(description="Train and save linear model: height_cm ~ age")
    p.add_argument(
        "--input",
        type=Path,
        default=root / "datasets" / "age_height.csv",
        help="Input CSV with columns: id, age, height_cm",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=root / "deployed_models",
        help="Directory to save the model artifact(s)",
    ) 
    p.add_argument(
        "--model-filename",
        type=str,
        default="age_height_linear_regression.joblib",
        help="Model filename (joblib)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    X = df[["age"]].values 
    y = df["height_cm"].values

    model = LinearRegression()
    model.fit(X, y)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / args.model_filename

    joblib.dump(
        {
            "model": model,
            "feature_names": ["age"],
            "target_name": "height_cm",
        },
        out_path,
    )

    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()