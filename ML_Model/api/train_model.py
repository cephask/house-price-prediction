from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__:
    from .model_selection import build_candidate_models
else:
    from model_selection import build_candidate_models


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPOSITORY_ROOT / "ML_Model" / "data_set" / "train.csv"
ARTIFACT_DIR = REPOSITORY_ROOT / "ML_Model" / "api" / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "gradient_boosting_pipeline.joblib"


def build_pipeline(model_name: str) -> Pipeline:
    candidates = build_candidate_models()
    if model_name not in candidates:
        raise ValueError(
            f"Unknown model {model_name!r}. Expected one of: "
            f"{', '.join(candidates)}"
        )

    numeric_preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_preprocessor,
                make_column_selector(dtype_include=np.number),
            ),
            (
                "categorical",
                categorical_preprocessor,
                make_column_selector(dtype_include=object),
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", candidates[model_name]),
        ]
    )


def main(model_name: str = "GradientBoostingRegressor") -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")

    train = pd.read_csv(DATA_PATH)
    features = train.drop(columns=["Id", "SalePrice"])
    target = train["SalePrice"]
    pipeline = build_pipeline(model_name)
    pipeline.fit(features, target)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    database_path = (REPOSITORY_ROOT / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{database_path.as_posix()}")
    mlflow.set_experiment("house-price-model-comparison")
    dataset_sha256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    model_parameters = pipeline.named_steps["model"].get_params(deep=True)

    with mlflow.start_run(run_name=f"{model_name}-final-refit"):
        mlflow.set_tags(
            {
                "model_name": model_name,
                "model_role": "deployment",
                "training_type": "full_data_refit",
            }
        )
        mlflow.log_params(
            {
                "model_class": model_name,
                "training_rows": len(features),
                "feature_count_raw": features.shape[1],
                "dataset_sha256": dataset_sha256,
            }
        )
        mlflow.log_params(
            {
                f"model.{name}": str(value)[:500]
                for name, value in model_parameters.items()
            }
        )
        mlflow.log_metrics(
            {
                "training_rows": float(len(features)),
                "feature_count_raw": float(features.shape[1]),
            }
        )
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="deployment")

    print(f"Saved {model_name} deployment pipeline to {MODEL_PATH}")
    print(f"Logged full-data refit to {database_path}")


if __name__ == "__main__":
    main()
