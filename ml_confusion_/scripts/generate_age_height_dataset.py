#!/usr/bin/env python3
"""
Generate a synthetic dataset of age and height and save as CSV.

Defaults:
- 1,000 observations
- Output to project root as "synthetic_age_height.csv"
- Deterministic with optional --seed

Usage:
  python scripts/generate_age_height_dataset.py \
      --output synthetic_age_height.csv --n 1000 --seed 42
"""

from __future__ import annotations
import argparse
import csv
import math
import random
from pathlib import Path


def _project_root_from_this_file() -> Path:
    # This file lives under <project_root>/scripts/
    return Path(__file__).resolve().parents[1]


def sample_age() -> int:
    """Sample an age in years using a simple mixed distribution.

    - 20%: child/teen (0-17)
    - 60%: adult (18-64)
    - 20%: senior (65-90)
    """
    r = random.random()
    if r < 0.20:
        return random.randint(0, 17)
    elif r < 0.80:
        return random.randint(18, 64)
    else:
        return random.randint(65, 90)


def sample_height_cm(age: int) -> float:
    """Sample height in cm conditional on age.

    - For age < 20, assume growth ~6 cm/year from ~50 cm at birth.
    - For age >= 20, mean ~170 cm with small age-related decline and noise.
    """
    if age < 20:
        base = 50.0 + 6.0 * age
        noise = random.normalvariate(0.0, 3.0)  # modest variance during growth
    else:
        # Mean adult height with slight decline: ~0.03 cm per year after 20
        base = 170.0 - 0.03 * (age - 20)
        noise = random.normalvariate(0.0, 7.0)

    h = base + noise
    # Keep within plausible bounds
    h = max(60.0, min(h, 210.0))
    # Round to 1 decimal like typical stadiometer readings
    return round(h, 1)


def generate(n: int) -> list[dict[str, object]]:
    rows = []
    for i in range(1, n + 1):
        age = sample_age()
        height_cm = sample_height_cm(age)
        rows.append({
            "id": i,
            "age": age,
            "height_cm": height_cm,
        })
    return rows


def write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "age", "height_cm"])
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    default_output = _project_root_from_this_file() / "age_height.csv"
    p = argparse.ArgumentParser(description="Generate synthetic age/height CSV")
    p.add_argument("--output", type=Path, default=default_output,
                   help="Output CSV path (default: project_root/age_height.csv)")
    p.add_argument("--n", type=int, default=1000, help="Number of observations (default: 1000)")
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)
    rows = generate(args.n)
    write_csv(rows, args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()

