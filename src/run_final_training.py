"""Train a final model and generate a Kaggle submission."""

import argparse
import json
from datetime import datetime

import joblib
import mlflow

from src.etl import load_data_from_postgres
from src.experiments.common import (
    configure_mlflow,
    create_model,
    load_dataset_manifest,
    read_yaml,
    resolve_output_dir,
    save_json,
)
from src.tracking import (
    build_dataset_metadata,
    build_model_metadata,
    log_dataset_metadata,
    log_model_metadata,
    log_transformed_feature_names,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the final model."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the final training YAML configuration.",
    )
    return parser.parse_args()


def get_positive_probabilities(model, X):
    """Return positive-class probabilities for binary classification."""

    probabilities = model.predict_proba(X)

    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError(
            "Final training expects binary classification."
        )

    return probabilities[:, 1]


def generate_submission(
    test_dataframe,
    probabilities,
    id_columns,
    target,
    threshold,
):
    """Generate a submission dataframe."""

    submission = test_dataframe[id_columns].copy()

    submission[target] = (
        probabilities >= threshold
    ).astype(int)

    return submission


def run_training(config):
    # ---------------------------------------------------------
    # 1. Load datasets
    # ---------------------------------------------------------

    dataset_manifest = load_dataset_manifest(
        config["dataset"]["manifest"]
    )

    dataset_config = dataset_manifest["dataset"]

    train_dataframe, test_dataframe = load_data_from_postgres(
        schema=dataset_config["schema"],
        version=dataset_config.get("version"),
        load_test=True,
    )

    target = dataset_config["target"]

    # ---------------------------------------------------------
    # 2. Validate dataset columns
    # ---------------------------------------------------------

    model_config = config["model"]
    inputs = model_config["inputs"]

    missing_train_columns = (
        set(inputs + [target]) - set(train_dataframe.columns)
    )

    missing_test_columns = (
        set(inputs) - set(test_dataframe.columns)
    )

    if missing_train_columns:
        raise ValueError(
            "Missing training columns: "
            f"{sorted(missing_train_columns)}"
        )

    if missing_test_columns:
        raise ValueError(
            "Missing test columns: "
            f"{sorted(missing_test_columns)}"
        )

    id_columns = config["submission"]["id_columns"]

    missing_id_columns = (
        set(id_columns) - set(test_dataframe.columns)
    )

    if missing_id_columns:
        raise ValueError(
            "Missing submission ID columns: "
            f"{sorted(missing_id_columns)}"
        )

    # ---------------------------------------------------------
    # 3. Prepare data
    # ---------------------------------------------------------

    X_train = train_dataframe[inputs]
    y_train = train_dataframe[target]

    X_test = test_dataframe[inputs]

    # ---------------------------------------------------------
    # 4. Build and train model
    # ---------------------------------------------------------

    model = create_model(model_config)
    model.fit(X_train, y_train)

    # ---------------------------------------------------------
    # 5. Generate predictions and submission
    # ---------------------------------------------------------

    threshold = config.get("threshold", 0.5)

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    probabilities = get_positive_probabilities(
        model,
        X_test,
    )

    submission = generate_submission(
        test_dataframe=test_dataframe,
        probabilities=probabilities,
        id_columns=id_columns,
        target=target,
        threshold=threshold,
    )

    # ---------------------------------------------------------
    # 6. Build dataset and model metadata
    # ---------------------------------------------------------

    dataset_metadata = build_dataset_metadata(
        dataframe=train_dataframe,
        manifest=dataset_manifest,
    )

    model_name = config["experiment"]["name"]

    model_metadata = build_model_metadata(
        model_name=model_name,
        model=model,
        dataset_feature_columns=dataset_metadata["feature_columns"],
    )

    # ---------------------------------------------------------
    # 7. Save local artifacts
    # ---------------------------------------------------------

    output_dir = resolve_output_dir(
        config,
        "outputs/submissions",
    )

    output_dir = output_dir / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "model.joblib"
    submission_path = output_dir / "submission.csv"
    metadata_path = output_dir / "metadata.json"

    joblib.dump(model, model_path)

    submission.to_csv(
        submission_path,
        index=False,
    )

    metadata = {
        "model_name": model_name,
        "dataset": dataset_metadata,
        "model": model_metadata,
        "training": {
            "target": target,
            "threshold": threshold,
            "train_rows": len(train_dataframe),
            "test_rows": len(test_dataframe),
            "created_at": datetime.now().isoformat(),
        },
        "submission": {
            "path": str(submission_path),
            "rows": len(submission),
            "id_columns": id_columns,
        },
    }

    save_json(metadata, metadata_path)

    # ---------------------------------------------------------
    # 8. Track experiment with MLflow
    # ---------------------------------------------------------

    with mlflow.start_run(run_name=model_name):

        # Dataset metadata
        log_dataset_metadata(dataset_metadata)

        # Model metadata
        log_model_metadata(
            model_name=model_name,
            metadata=model_metadata,
        )

        # Transformed features
        log_transformed_feature_names(
            model_name=model_name,
            feature_names=model_metadata["transformed_feature_names"],
        )

        # Training parameters
        mlflow.log_param("target", target)
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("train_rows", len(train_dataframe))
        mlflow.log_param("test_rows", len(test_dataframe))
        mlflow.log_param("submission_rows", len(submission))

        mlflow.log_param(
            "submission_id_columns",
            json.dumps(id_columns),
        )

        # Model parameters
        mlflow.log_params({
            f"model.{key}": value
            for key, value in model_config.get("params", {}).items()
        })

        # Configuration artifact
        mlflow.log_dict(
            config,
            "config.json",
        )

        # Model artifact
        mlflow.log_artifact(
            str(model_path),
            artifact_path="models",
        )

        # Submission artifact
        mlflow.log_artifact(
            str(submission_path),
            artifact_path="submissions",
        )

        # Local metadata artifact
        mlflow.log_artifact(
            str(metadata_path),
            artifact_path="metadata",
        )

    return {
        "model_path": model_path,
        "submission_path": submission_path,
        "metadata_path": metadata_path,
        "submission": submission,
        "dataset_metadata": dataset_metadata,
        "model_metadata": model_metadata,
    }


def main():
    args = parse_args()
    config = read_yaml(args.config)

    configure_mlflow(
        experiment_name=config["experiment"]["name"],
        tracking_uri=config.get("tracking_uri"),
    )

    result = run_training(config)

    print("\nFinal training completed.")
    print(f"Model: {result['model_path']}")
    print(f"Submission: {result['submission_path']}")
    print(f"Metadata: {result['metadata_path']}")


if __name__ == "__main__":
    main()