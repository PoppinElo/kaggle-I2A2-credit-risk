"""Run stratified cross-validation for a configured model."""

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.experiments.common import (
    configure_mlflow,
    create_model,
    load_dataset_manifest,
    load_training_data,
    read_yaml,
    resolve_output_dir,
    save_json,
)
from src.tracking import (
    build_dataset_metadata,
    build_model_metadata,
    get_transformed_feature_names,
    log_dataset_metadata,
    log_model_metadata,
    log_transformed_feature_names,
    log_transformed_features,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run cross-validation."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the cross-validation YAML configuration.",
    )
    return parser.parse_args()


def get_positive_probabilities(model, X):
    """Return probabilities for the positive class."""
    probabilities = model.predict_proba(X)

    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError(
            "This experiment expects a binary classification model "
            "whose predict_proba method returns two columns."
        )

    return probabilities[:, 1]


def calculate_metrics(y_true, probabilities, threshold, beta):
    """Calculate classification metrics for a given threshold."""
    predictions = (probabilities >= threshold).astype(int)

    return {
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "brier_score": brier_score_loss(y_true, probabilities),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        f"f{beta}_score": fbeta_score(
            y_true,
            predictions,
            beta=beta,
            zero_division=0,
        ),
    }


def save_results(results, output_dir):
    """Save fold metrics and summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fold_metrics = pd.DataFrame(results["fold_metrics"])
    fold_metrics.to_csv(
        output_dir / "fold_metrics.csv",
        index=False,
    )

    summary = {}

    metric_columns = [
        column
        for column in fold_metrics.columns
        if column != "fold"
    ]

    for metric in metric_columns:
        summary[metric] = {
            "mean": float(fold_metrics[metric].mean()),
            "std": float(fold_metrics[metric].std()),
        }

    save_json(summary, output_dir / "summary.json")

    results["oof_predictions"].to_csv(
        output_dir / "oof_predictions.csv",
        index=False,
    )

    return summary


def run_experiment(config):
    experiment_config = config["experiment"]

    dataset_manifest = load_dataset_manifest(
        config["dataset"]["manifest"]
    )

    dataframe, target = load_training_data(dataset_manifest)

    # Build dataset metadata once for the complete experiment.
    dataset_metadata = build_dataset_metadata(
        dataframe=dataframe,
        manifest=dataset_manifest,
    )

    dataset_feature_columns = dataset_metadata["feature_columns"]

    model_config = config["model"]
    inputs = model_config.get("inputs")

    if not inputs:
        raise ValueError(
            "The model configuration must define at least one input."
        )

    missing_columns = set(inputs + [target]) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Columns not found in the dataset: {sorted(missing_columns)}"
        )

    X = dataframe[inputs]
    y = dataframe[target]

    cv_config = config["cross_validation"]

    n_splits = cv_config.get("n_splits", 5)

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=cv_config.get("shuffle", True),
        random_state=cv_config.get("random_state", 42),
    )

    threshold = config.get("threshold", 0.5)
    beta = config.get("beta", 2.0)

    # Register dataset and experiment-level information.
    log_dataset_metadata(dataset_metadata)

    mlflow.log_param("model_class", model_config["class"])
    mlflow.log_param("n_splits", n_splits)
    mlflow.log_param("threshold", threshold)
    mlflow.log_param("beta", beta)
    mlflow.log_param("inputs", json.dumps(inputs))
    mlflow.log_params(model_config.get("params", {}))

    fold_metrics = []
    fold_feature_names = {}
    first_model_metadata = None

    oof_probabilities = np.full(len(dataframe), np.nan)

    for fold, (train_indices, validation_indices) in enumerate(
        splitter.split(X, y),
        start=1,
    ):
        X_train = X.iloc[train_indices]
        X_validation = X.iloc[validation_indices]

        y_train = y.iloc[train_indices]
        y_validation = y.iloc[validation_indices]

        model = create_model(model_config)
        model.fit(X_train, y_train)

        probabilities = get_positive_probabilities(
            model,
            X_validation,
        )

        oof_probabilities[validation_indices] = probabilities

        metrics = calculate_metrics(
            y_validation,
            probabilities,
            threshold,
            beta,
        )

        metrics["fold"] = fold
        fold_metrics.append(metrics)

        # Extract metadata from the fitted model.
        model_metadata = build_model_metadata(
            model_name=model_config["class"],
            model=model,
            dataset_feature_columns=dataset_feature_columns,
        )

        if first_model_metadata is None:
            first_model_metadata = model_metadata

        transformed_feature_names = get_transformed_feature_names(
            model
        )

        fold_feature_names[fold] = transformed_feature_names

        # Register fold-level information.
        with mlflow.start_run(
            run_name=f"{experiment_config['name']}_fold_{fold}",
            nested=True,
        ):
            mlflow.log_param("fold", fold)
            mlflow.log_param("threshold", threshold)

            mlflow.log_params(model_config.get("params", {}))

            log_model_metadata(
                model_name=model_config["class"],
                metadata=model_metadata,
            )

            log_transformed_feature_names(
                model_name=model_config["class"],
                feature_names=transformed_feature_names,
                artifact_name="models/transformed_features.json",
            )

            mlflow.log_metrics(
                {
                    key: value
                    for key, value in metrics.items()
                    if key != "fold"
                }
            )

        print(
            f"Fold {fold}: "
            f"average_precision={metrics['average_precision']:.5f}"
        )

    oof_predictions = pd.DataFrame(
        {
            "target": y.to_numpy(),
            "probability": oof_probabilities,
            "prediction": (
                oof_probabilities >= threshold
            ).astype(int),
        }
    )

    output_dir = resolve_output_dir(
        config,
        "outputs/cross_validation",
    )

    results = {
        "fold_metrics": fold_metrics,
        "oof_predictions": oof_predictions,
    }

    summary = save_results(results, output_dir)

    # Register representative model metadata at parent-run level.
    if first_model_metadata is not None:
        log_model_metadata(
            model_name=model_config["class"],
            metadata=first_model_metadata,
        )

    # Register transformed features from all folds.
    log_transformed_features(
        model_name=model_config["class"],
        fold_feature_names=fold_feature_names,
    )

    # Register aggregate metrics.
    for metric, values in summary.items():
        mlflow.log_metric(f"{metric}_mean", values["mean"])
        mlflow.log_metric(f"{metric}_std", values["std"])

    # Register experiment artifacts.
    mlflow.log_artifacts(str(output_dir))

    return summary


def main():
    args = parse_args()
    config = read_yaml(args.config)

    experiment_name = config["experiment"]["name"]

    configure_mlflow(
        experiment_name=experiment_name,
        tracking_uri=config.get("tracking_uri"),
    )

    with mlflow.start_run(
        run_name=f"{experiment_name}_cross_validation"
    ):
        summary = run_experiment(config)

    print("\nCross-validation summary")

    for metric, values in summary.items():
        print(
            f"{metric}: "
            f"{values['mean']:.5f} "
            f"+/- {values['std']:.5f}"
        )


if __name__ == "__main__":
    main()