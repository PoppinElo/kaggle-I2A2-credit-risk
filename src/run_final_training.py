"""
Train one model from an individual YAML config on the full training dataset
and create a competition submission, with MLflow tracking.

Run from the project root:
python -m src.run_final_training \
  --config configs/models_for_train/logistic_regression_02_v02_thr075.yaml
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml

from src.etl import load_data_from_postgres
from src.models.definitions.logistic_regression_01 import LogisticRegressionModel01
from src.models.definitions.logistic_regression_02 import LogisticRegressionModel02
from src.tracking import (
    dataframe_fingerprint,
    get_transformed_feature_names,
    log_transformed_feature_names,
)

POSITIVE_CLASS = 1
MODEL_DEFINITIONS = {
    "LogisticRegressionModel01": LogisticRegressionModel01,
    "LogisticRegressionModel02": LogisticRegressionModel02,
}

# run_final_training.py is in <project_root>/src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_NAME = "credit-risk"


def read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def validate_config(config: dict) -> tuple[dict, dict, list[str], dict, float]:
    """Validate and extract model, dataset, features, params and threshold."""
    model_config = config.get("model", {})
    dataset_info = config.get("dataset", {})
    model_class_name = model_config.get("class")
    params = model_config.get("params", {})
    features = config.get("features")
    threshold = config.get("threshold")

    required_dataset_keys = ("schema", "version", "target")
    missing_dataset_keys = [
        key for key in required_dataset_keys if not dataset_info.get(key)
    ]
    if missing_dataset_keys:
        raise ValueError(
            "The config's 'dataset' section is missing required keys: "
            f"{missing_dataset_keys}"
        )
    if not model_class_name:
        raise ValueError("The config must define 'model.class'.")
    if model_class_name not in MODEL_DEFINITIONS:
        available = ", ".join(sorted(MODEL_DEFINITIONS))
        raise ValueError(
            f"Model class '{model_class_name}' is not implemented. "
            f"Available classes: {available}"
        )
    if not isinstance(features, list) or not features:
        raise ValueError("The config must define a non-empty 'features' list.")
    if len(features) != len(set(features)):
        raise ValueError("Configured features must be unique.")
    if not isinstance(params, dict):
        raise ValueError("'model.params' must be a mapping/dictionary.")
    if threshold is None:
        raise ValueError("The config must define 'threshold'.")
    threshold = float(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("'threshold' must be between 0 and 1.")
    return model_config, dataset_info, features, params, threshold


def build_model(model_class_name: str, features: list[str], params: dict):
    definition_class = MODEL_DEFINITIONS[model_class_name]
    definition = definition_class(params=params, features=features)
    if definition.features != features:
        raise ValueError(
            "The model definition did not preserve the configured features."
        )
    return definition.build()


def get_positive_class_probabilities(model, X: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(X)
    classes = np.asarray(model.classes_)
    indices = np.flatnonzero(classes == POSITIVE_CLASS)
    if len(indices) != 1:
        raise ValueError(
            f"Positive class {POSITIVE_CLASS} not found uniquely "
            f"in model classes: {classes}"
        )
    return probabilities[:, indices[0]]


def _log_json_param(name: str, value) -> None:
    """Log structured values as JSON strings to keep MLflow params scalar."""
    mlflow.log_param(name, json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))


def run_final_training(
    config_path: Path,
    output_root: Path,
    experiment_name: str,
) -> None:
    config = read_yaml(config_path)
    model_config, dataset_info, features, params, threshold = validate_config(config)

    model_class_name = model_config["class"]
    target = dataset_info["target"]
    id_columns = dataset_info.get("id_columns", ["id"])
    if not isinstance(id_columns, list) or not id_columns:
        raise ValueError("'dataset.id_columns' must be a non-empty list.")

    train, test = load_data_from_postgres(
        schema=dataset_info["schema"],
        version=dataset_info["version"],
        load_test=True,
    )

    required_train = set(features + [target] + id_columns)
    missing_train = sorted(required_train - set(train.columns))
    if missing_train:
        raise ValueError(f"Training dataset is missing columns: {missing_train}")
    required_test = set(features + id_columns)
    missing_test = sorted(required_test - set(test.columns))
    if missing_test:
        raise ValueError(f"Test dataset is missing columns: {missing_test}")

    X_train = train.loc[:, features]
    y_train = train[target].astype(int)
    X_test = test.loc[:, features]

    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only 0 and 1. "
            f"Found: {sorted(y_train.unique())}"
        )
    if POSITIVE_CLASS not in y_train.unique():
        raise ValueError(f"Positive class {POSITIVE_CLASS} is absent from train.")

    model = build_model(model_class_name, features, params)
    model.fit(X_train, y_train)

    probabilities = get_positive_class_probabilities(model, X_test)
    predictions = (probabilities >= threshold).astype(int)

    id_column = id_columns[0]
    submission = pd.DataFrame(
        {
            id_column: test[id_column].to_numpy(),
            target: predictions,
        }
    )

    instance_name = config_path.stem
    output_dir = output_root / instance_name
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    submission_path = output_dir / "submit.csv"
    metadata_path = output_dir / "metadata.json"

    joblib.dump(model, model_path)
    submission.to_csv(submission_path, index=False)

    dataset_fingerprint = dataframe_fingerprint(train.loc[:, features + [target]])
    metadata = {
        "instance_name": instance_name,
        "model_class": model_class_name,
        "params": params,
        "features": features,
        "threshold": threshold,
        "positive_class": POSITIVE_CLASS,
        "target": target,
        "id_columns": id_columns,
        "dataset_schema": dataset_info["schema"],
        "dataset_version": dataset_info["version"],
        "dataset_fingerprint_sha256": dataset_fingerprint,
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "model_file": model_path.name,
        "submission_file": submission_path.name,
        "config_file": str(config_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False, default=str)

    # Use the same SQLite tracking store convention as run_cross_validation.py.
    tracking_uri = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=instance_name):
        mlflow.set_tag("task", "final_training")
        mlflow.set_tag("instance_name", instance_name)
        mlflow.set_tag("model_class", model_class_name)
        mlflow.log_param("model_class", model_class_name)
        mlflow.log_param("dataset_schema", dataset_info["schema"])
        mlflow.log_param("dataset_version", dataset_info["version"])
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("positive_class", POSITIVE_CLASS)
        mlflow.log_param("n_train_rows", len(train))
        mlflow.log_param("n_test_rows", len(test))
        mlflow.log_param("n_features", len(features))
        mlflow.log_param("dataset_fingerprint_sha256", dataset_fingerprint)
        _log_json_param("model_params_json", params)
        _log_json_param("features_json", features)
        _log_json_param("id_columns_json", id_columns)

        # These are artifacts, not evaluation metrics. Test labels are unavailable.
        mlflow.log_artifact(str(config_path), artifact_path="config")
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(str(submission_path), artifact_path="submission")
        mlflow.log_artifact(str(metadata_path), artifact_path="metadata")

        transformed_names = get_transformed_feature_names(model)
        log_transformed_feature_names(
            model_name=instance_name,
            feature_names=transformed_names,
            artifact_name="final_training_transformed_features.json",
        )

    print("\nFinal training completed.")
    print(f"MLflow experiment: {experiment_name}")
    print(f"MLflow tracking:   {tracking_uri}")
    print(f"Instance:          {instance_name}")
    print(f"Model class:       {model_class_name}")
    print(f"Dataset:           {dataset_info['schema']}.{dataset_info['version']}")
    print(f"Train rows:        {len(train)}")
    print(f"Test rows:         {len(test)}")
    print(f"Features:          {len(features)}")
    print(f"Threshold:         {threshold:.4f}")
    print(f"Model:             {model_path}")
    print(f"Submission:        {submission_path}")
    print(f"Metadata:          {metadata_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train one model from an individual YAML config on all training "
            "data, generate a submission, and track the run with MLflow."
        )
    )
    parser.add_argument("--config", type=Path, required=True,
                        help="Individual model YAML config.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/submissions"),
        help="Root directory for model, submission, and metadata artifacts.",
    )
    parser.add_argument(
        "--experiment-name",
        default=DEFAULT_EXPERIMENT_NAME,
        help=(
            "MLflow experiment name. Set this to the same name configured "
            "in run_cross_validation.py if you want both tasks grouped together."
        ),
    )
    args = parser.parse_args()
    run_final_training(
        config_path=args.config.resolve(),
        output_root=args.output_root.resolve(),
        experiment_name=args.experiment_name,
    )


if __name__ == "__main__":
    main()
