import os
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression


def train_and_save(
    data_path: str = "students.csv",
    model_out: str = "models/student_exam_model.joblib",
    test_size: float = 0.2,
    random_state: int = 42,
):
    df = pd.read_csv(data_path)

    feature_cols = ["age", "gender", "height", "weight", "hours of learning"]
    target_col = "exam score"

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    numeric_features = ["age", "height", "weight", "hours of learning"]
    categorical_features = ["gender"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = LinearRegression()

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])

    pipe.fit(X_train, y_train)

    r2_train = pipe.score(X_train, y_train)
    r2_test = pipe.score(X_test, y_test)

    out_path = Path(model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "pipeline": pipe,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "metrics": {"r2_train": r2_train, "r2_test": r2_test},
    }

    joblib.dump(artifact, out_path)
    print(f"Saved model to: {out_path}")
    print(f"R2 train: {r2_train:.3f} | R2 test: {r2_test:.3f}")


if __name__ == "__main__":
    train_and_save()

