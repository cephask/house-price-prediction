from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPOSITORY_ROOT / "ML_Model" / "data_set" / "train.csv"


def build_candidate_models() -> dict[str, object]:
    return {
        "LinearRegression": LinearRegression(),
        "SVR": SVR(),
        "SGDRegressor": SGDRegressor(random_state=45),
        "KNeighborsRegressor": KNeighborsRegressor(),
        "GaussianProcessRegressor": GaussianProcessRegressor(random_state=45),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=45),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=45),
        "RandomForestRegressor": RandomForestRegressor(random_state=45),
        "XGBRegressor": XGBRegressor(random_state=45),
        "MLPRegressor": MLPRegressor(random_state=45, max_iter=500),
    }


def select_best_model() -> str:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")

    train = pd.read_csv(DATA_PATH)
    features = train.drop(columns=["Id", "SalePrice"])
    target = train["SalePrice"]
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
    cv = KFold(n_splits=7, shuffle=True, random_state=45)
    scoring = {
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    }

    mlflow_db = (REPOSITORY_ROOT / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db.as_posix()}")
    mlflow.set_experiment("house-price-model-comparison")
    dataset_sha256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

    scores: list[tuple[str, float]] = []
    for model_index, (model_name, estimator) in enumerate(
        build_candidate_models().items()
    ):
        pipeline = Pipeline(
            steps=[("preprocess", preprocessor), ("model", estimator)]
        )
        print(f"Evaluating {model_name}...")
        cv_results = cross_validate(
            pipeline,
            features,
            target,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            error_score="raise",
            n_jobs=1,
        )
        fold_metrics = pd.DataFrame(
            {
                "fold": np.arange(1, cv.get_n_splits() + 1),
                "r2": cv_results["test_r2"],
                "rmse": -cv_results["test_rmse"],
                "mae": -cv_results["test_mae"],
                "fit_time_seconds": cv_results["fit_time"],
                "score_time_seconds": cv_results["score_time"],
            }
        )
        aggregate_metrics = {
            f"cv_{metric}_mean": float(fold_metrics[metric].mean())
            for metric in ("r2", "rmse", "mae")
        }
        aggregate_metrics.update(
            {
                f"cv_{metric}_std": float(fold_metrics[metric].std(ddof=0))
                for metric in ("r2", "rmse", "mae")
            }
        )
        aggregate_metrics["cv_fit_time_mean_seconds"] = float(
            fold_metrics["fit_time_seconds"].mean()
        )

        with mlflow.start_run(run_name=model_name):
            mlflow.set_tags(
                {
                    "model_name": model_name,
                    "model_key": chr(ord("a") + model_index),
                    "evaluation": "7-fold CV with fold-local preprocessing",
                }
            )
            mlflow.log_params(
                {
                    "model_class": type(estimator).__name__,
                    "cv_n_splits": cv.get_n_splits(),
                    "cv_shuffle": True,
                    "cv_random_state": 45,
                    "preprocessing_numeric": "median imputation + StandardScaler",
                    "preprocessing_categorical": (
                        "most-frequent imputation + "
                        "OneHotEncoder(handle_unknown=ignore)"
                    ),
                    "train_rows": len(features),
                    "feature_count_raw": features.shape[1],
                    "dataset_sha256": dataset_sha256,
                    "numpy_version": np.__version__,
                    "pandas_version": pd.__version__,
                    "scikit_learn_version": sklearn.__version__,
                    "xgboost_version": xgboost.__version__,
                    "mlflow_version": mlflow.__version__,
                }
            )
            mlflow.log_params(
                {
                    f"model.{name}": str(value)[:500]
                    for name, value in estimator.get_params(deep=True).items()
                }
            )
            for fold_index, row in fold_metrics.iterrows():
                fold_number = fold_index + 1
                for metric in ("r2", "rmse", "mae"):
                    mlflow.log_metric(
                        f"fold_{fold_number}_{metric}", float(row[metric])
                    )
            mlflow.log_metrics(aggregate_metrics)

            with tempfile.TemporaryDirectory() as artifact_dir:
                score_path = Path(artifact_dir) / "fold_metrics.csv"
                fold_metrics.to_csv(score_path, index=False)
                mlflow.log_artifact(str(score_path), artifact_path="evaluation")

            mlflow.log_dict(
                {
                    "input_features": list(features.columns),
                    "input_dtypes": {
                        column: str(dtype) for column, dtype in features.dtypes.items()
                    },
                    "excluded_columns": ["Id", "SalePrice"],
                    "numeric_steps": ["median imputation", "StandardScaler"],
                    "categorical_steps": [
                        "most-frequent imputation",
                        "OneHotEncoder(handle_unknown=ignore)",
                    ],
                    "preprocessing_fit_scope": "Each CV training fold only",
                    "cv": {"n_splits": 7, "shuffle": True, "random_state": 45},
                },
                "preprocessing_manifest.json",
            )

        scores.append((model_name, aggregate_metrics["cv_r2_mean"]))
        print(
            f"{model_name}: R2={aggregate_metrics['cv_r2_mean']:.4f}, "
            f"RMSE={aggregate_metrics['cv_rmse_mean']:.2f}, "
            f"MAE={aggregate_metrics['cv_mae_mean']:.2f}"
        )

    best_model, best_score = max(scores, key=lambda score: score[1])
    print(f"Best model: {best_model} (CV R2 = {best_score:.4f})")
    return best_model


if __name__ == "__main__":
    select_best_model()
