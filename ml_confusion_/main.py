import subprocess
import sys
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent
    gen_script = project_root / "scripts" / "generate_age_height_dataset.py"
    data_output_path = project_root / "datasets" / "age_height.csv"

    data_output_path.parent.mkdir(parents=True, exist_ok=True)

    # Generate dataset
    cmd = [
        sys.executable,
        str(gen_script),
        "--output",
        str(data_output_path),
        "--n",
        "1000",
        "--seed",
        "42",
    ]

    subprocess.run(cmd, check=True)

    # Train and save model to deployed_models/
    train_script = project_root / "scripts" / "save_age_height_model.py"
    deployed_dir = project_root / "deployed_models"
    cmd2 = [
        sys.executable,
        str(train_script),
        "--input",
        str(data_output_path),
        "--output-dir",
        str(deployed_dir),
        "--model-filename",
        "age_height_linear_regression.joblib",
    ]
    subprocess.run(cmd2, check=True)


if __name__ == "__main__":
    main()
