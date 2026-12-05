"""Run cross-validation for configured models."""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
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

from src.experiments.splitting import build_cross_validation_splits
from src.experiments.common import (
    configure_mlflow,
    create_model,
    get_model_configs,
    get_positive_probabilities,
    load_dataset_manifest,
    load_training_data,
    read_yaml,
    resolve_output_dir,
    save_json,
    validate_binary_target,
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


THRESHOLDS = np.round(np.arange(0.0, 1.01, 0.05), 2)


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


def calculate_threshold_metrics(y_true, probabilities, beta):
    """Calculate precision, recall and F-beta for every threshold."""

    results = []

    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(int)

        results.append(
            {
                "threshold": float(threshold),
                "precision": precision_score(
                    y_true,
                    predictions,
                    zero_division=0,
                ),
                "recall": recall_score(
                    y_true,
                    predictions,
                    zero_division=0,
                ),
                f"f{beta}_score": fbeta_score(
                    y_true,
                    predictions,
                    beta=beta,
                    zero_division=0,
                ),
            }
        )

    return results


def summarize_threshold_metrics(threshold_metrics):
    """Calculate mean and standard deviation across splits."""

    dataframe = pd.DataFrame(threshold_metrics)

    metrics = [
        column
        for column in dataframe.columns
        if column not in ("split", "threshold")
    ]

    summary = (
        dataframe
        .groupby("threshold")[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]

    return summary.fillna(0)


def save_split_artifacts(
    *,
    model,
    model_metadata,
    output_dir,
    split,
    experiment_name,
    split_metrics,
):
    """Save the fitted model and metadata for one split."""

    split_dir = output_dir / "splits" / f"split_{split}"
    split_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "experiment_name": experiment_name,
        "split": split,
        **model_metadata,
        "split_metrics": split_metrics,
    }

    save_json(
        metadata,
        split_dir / "model_metadata.json",
    )

    joblib.dump(
        model,
        split_dir / "model.joblib",
    )

    return split_dir


def save_metric_summary(split_metrics):
    """Calculate mean and standard deviation for split metrics."""

    metric_columns = [
        column
        for column in split_metrics.columns
        if column != "split"
    ]

    summary = {}

    for metric in metric_columns:
        summary[metric] = {
            "mean": float(split_metrics[metric].mean()),
            "std": float(split_metrics[metric].std()),
        }

        if pd.isna(summary[metric]["std"]):
            summary[metric]["std"] = 0.0

    return summary


def save_results(results, output_dir):
    """Save metrics, threshold metrics and predictions for both sets."""

    output_dir.mkdir(parents=True, exist_ok=True)

    split_metrics = pd.DataFrame(results["split_metrics"])

    split_metrics.to_csv(
        output_dir / "split_metrics.csv",
        index=False,
    )

    summary = save_metric_summary(split_metrics)

    save_json(
        summary,
        output_dir / "summary.json",
    )

    threshold_summaries = {}

    for dataset in ("train", "validation"):
        threshold_metrics = pd.DataFrame(
            results[f"{dataset}_threshold_metrics"]
        )

        threshold_metrics.to_csv(
            output_dir / f"{dataset}_threshold_metrics_by_split.csv",
            index=False,
        )

        threshold_summary = summarize_threshold_metrics(
            results[f"{dataset}_threshold_metrics"]
        )

        threshold_summary.to_csv(
            output_dir / f"{dataset}_threshold_metrics_summary.csv",
            index=False,
        )

        threshold_summaries[dataset] = threshold_summary

        results[f"{dataset}_predictions"].to_csv(
            output_dir / f"{dataset}_predictions.csv",
            index=False,
        )

    return summary, threshold_summaries


def save_experiment_summary(summaries, output_dir):
    """Save a comparison table for all models in the experiment."""

    rows = []

    for model_info in summaries:
        row = {
            "model_name": model_info["model_name"],
            "model_class": model_info["model_class"],
            "threshold": model_info["threshold"],
        }

        for metric, values in model_info["summary"].items():
            row[f"{metric}_mean"] = values["mean"]
            row[f"{metric}_std"] = values["std"]

        rows.append(row)

    dataframe = pd.DataFrame(rows)

    dataframe.to_csv(
        output_dir / "cross_validation_summary.csv",
        index=False,
    )


def plot_threshold_metrics(
    threshold_summary,
    beta,
    output_dir,
    dataset_name,
):
    """Plot precision/recall and F-beta against threshold."""

    output_dir.mkdir(parents=True, exist_ok=True)

    thresholds = threshold_summary["threshold"].to_numpy()

    # Precision and recall.
    fig, ax = plt.subplots(figsize=(10, 6))

    for metric in ("precision", "recall"):
        mean = threshold_summary[f"{metric}_mean"].to_numpy()
        std = threshold_summary[f"{metric}_std"].to_numpy()

        ax.plot(
            thresholds,
            mean,
            marker="o",
            label=metric.capitalize(),
        )

        ax.fill_between(
            thresholds,
            np.clip(mean - std, 0, 1),
            np.clip(mean + std, 0, 1),
            alpha=0.15,
        )

    ax.set(
        xlabel="Threshold",
        ylabel="Score",
        title=f"{dataset_name.capitalize()}: Precision and Recall vs Threshold",
        xlim=(0, 1),
        ylim=(0, 1),
    )

    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        output_dir / f"{dataset_name}_precision_recall_vs_threshold.png",
        dpi=150,
    )

    plt.close(fig)

    # F-beta.
    metric = f"f{beta}_score"

    mean = threshold_summary[f"{metric}_mean"].to_numpy()
    std = threshold_summary[f"{metric}_std"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        thresholds,
        mean,
        marker="o",
        label=f"F-beta (beta={beta})",
    )

    ax.fill_between(
        thresholds,
        np.clip(mean - std, 0, 1),
        np.clip(mean + std, 0, 1),
        alpha=0.2,
    )

    ax.set(
        xlabel="Threshold",
        ylabel="F-beta score",
        title=f"{dataset_name.capitalize()}: F-beta vs Threshold (beta={beta})",
        xlim=(0, 1),
        ylim=(0, 1),
    )

    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        output_dir / f"{dataset_name}_fbeta_vs_threshold.png",
        dpi=150,
    )

    plt.close(fig)


def calculate_probability_bins(probabilities, y_true, edges):
    """Calculate negative target rate and observation counts per bin."""

    probabilities = np.asarray(probabilities)
    y_true = np.asarray(y_true)

    bin_indices = np.searchsorted(
        edges[1:-1],
        probabilities,
        side="right",
    )

    n_bins = len(edges) - 1
    results = []

    for bin_index in range(n_bins):
        mask = bin_indices == bin_index
        count = int(mask.sum())

        negative_rate = (
            float((y_true[mask] == 0).mean())
            if count > 0
            else np.nan
        )

        results.append(
            {
                "bin": bin_index,
                "lower_bound": float(edges[bin_index]),
                "upper_bound": float(edges[bin_index + 1]),
                "count": count,
                "negative_rate": negative_rate,
            }
        )

    return pd.DataFrame(results)


def plot_probability_distribution(
    probabilities,
    y_true,
    edges,
    output_path,
    title,
    observation_label,
):
    """Plot negative target rate and marginal observation counts."""

    bins = calculate_probability_bins(
        probabilities,
        y_true,
        edges,
    )

    positions = np.arange(len(bins))

    labels = [
        f"[{row.lower_bound:.2f}, {row.upper_bound:.2f}"
        + ("]" if index == len(bins) - 1 else ")")
        for index, row in enumerate(bins.itertuples())
    ]

    fig, ax1 = plt.subplots(figsize=(13, 6))

    ax1.bar(
        positions,
        bins["negative_rate"],
        width=0.85,
        color="indianred",
        alpha=0.65,
        label="Negative target rate (target=0)",
        zorder=1,
    )

    ax1.set_ylabel("Negative target rate")
    ax1.set_ylim(0, 1)

    ax2 = ax1.twinx()

    ax2.bar(
        positions,
        bins["count"],
        width=0.40,
        color="steelblue",
        alpha=0.85,
        label=observation_label,
        zorder=2,
    )

    ax2.set_ylabel("Number of observations")

    ax1.set_xlabel("Probability interval")
    ax1.set_title(title)

    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels, rotation=45, ha="right")

    ax1.grid(axis="y", alpha=0.3)

    handles_1, labels_1 = ax1.get_legend_handles_labels()
    handles_2, labels_2 = ax2.get_legend_handles_labels()

    ax1.legend(
        handles_1 + handles_2,
        labels_1 + labels_2,
        loc="upper right",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return bins


def plot_prediction_distributions(
    predictions,
    output_dir,
    dataset_name,
):
    """Plot probability distributions for train or validation predictions."""

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    probabilities = predictions["probability"].to_numpy()
    y_true = predictions["target"].to_numpy()

    uniform_edges = np.linspace(0, 1, 21)

    uniform_bins = plot_probability_distribution(
        probabilities=probabilities,
        y_true=y_true,
        edges=uniform_edges,
        output_path=(
            plot_dir
            / f"{dataset_name}_negative_rate_by_probability_bins.png"
        ),
        title=(
            f"{dataset_name.capitalize()}: "
            "Negative Target Rate by Probability Bins"
        ),
        observation_label=f"{dataset_name.capitalize()} observations",
    )

    quantile_edges = np.quantile(
        probabilities,
        np.linspace(0, 1, 21),
    )

    quantile_edges = np.unique(quantile_edges)

    if len(quantile_edges) < 2:
        quantile_edges = np.array([0.0, 1.0])
    else:
        quantile_edges[0] = 0.0
        quantile_edges[-1] = 1.0

    quantile_bins = plot_probability_distribution(
        probabilities=probabilities,
        y_true=y_true,
        edges=quantile_edges,
        output_path=(
            plot_dir
            / f"{dataset_name}_negative_rate_by_probability_quantiles.png"
        ),
        title=(
            f"{dataset_name.capitalize()}: "
            "Negative Target Rate by Probability Quantiles"
        ),
        observation_label=f"{dataset_name.capitalize()} observations",
    )

    uniform_bins.to_csv(
        output_dir / f"{dataset_name}_probability_bins.csv",
        index=False,
    )

    quantile_bins.to_csv(
        output_dir / f"{dataset_name}_probability_quantiles.csv",
        index=False,
    )


def log_cv_configuration(cv_config, n_splits):
    """Log cross-validation method and parameters to MLflow."""

    mlflow.log_param(
        "cv_method",
        cv_config["method"],
    )

    mlflow.log_param(
        "cv_n_splits",
        n_splits,
    )

    for key, value in cv_config.get("params", {}).items():
        mlflow.log_param(
            f"cv_{key}",
            str(value),
        )


def run_model_experiment(
    *,
    model_name,
    model_config,
    dataframe,
    y,
    dataset_feature_columns,
    splits,
    output_dir,
    experiment_name,
    threshold,
    beta,
):
    """Run cross-validation for one configured model."""

    inputs = model_config.get("inputs")

    if not inputs:
        raise ValueError(
            f"Model {model_name} must define at least one input."
        )

    missing_columns = (
        set(inputs) | {y.name}
    ) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Model {model_name} requires missing columns: "
            f"{sorted(missing_columns)}"
        )

    X = dataframe[inputs]

    split_metrics = []
    train_threshold_metrics = []
    validation_threshold_metrics = []
    train_predictions = []
    validation_predictions = []
    split_feature_names = {}

    mlflow.log_param("model_name", model_name)
    mlflow.log_param("model_class", model_config["class"])
    mlflow.log_param("threshold", threshold)
    mlflow.log_param("beta", beta)
    mlflow.log_param("inputs", str(inputs))
    mlflow.log_param("n_splits", len(splits))

    mlflow.log_params(model_config.get("params", {}))

    for split, (train_indices, validation_indices) in enumerate(
        splits,
        start=1,
    ):
        X_train = X.iloc[train_indices]
        X_validation = X.iloc[validation_indices]

        y_train = y.iloc[train_indices]
        y_validation = y.iloc[validation_indices]

        model = create_model(model_config)
        model.fit(X_train, y_train)

        # Predictions on the training fold.
        train_probabilities = get_positive_probabilities(
            model,
            X_train,
        )

        train_predictions_binary = (
            train_probabilities >= threshold
        ).astype(int)

        train_metrics = calculate_metrics(
            y_train,
            train_probabilities,
            threshold,
            beta,
        )

        # Predictions on the validation fold.
        validation_probabilities = get_positive_probabilities(
            model,
            X_validation,
        )

        validation_predictions_binary = (
            validation_probabilities >= threshold
        ).astype(int)

        validation_metrics = calculate_metrics(
            y_validation,
            validation_probabilities,
            threshold,
            beta,
        )

        # Store metrics with explicit train/validation prefixes.
        metrics = {"split": split}

        metrics.update(
            {
                f"train_{key}": value
                for key, value in train_metrics.items()
            }
        )

        metrics.update(
            {
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            }
        )

        split_metrics.append(metrics)

        # Threshold metrics for training.
        fold_train_threshold_metrics = calculate_threshold_metrics(
            y_train,
            train_probabilities,
            beta,
        )

        for row in fold_train_threshold_metrics:
            row["split"] = split
            train_threshold_metrics.append(row)

        # Threshold metrics for validation.
        fold_validation_threshold_metrics = calculate_threshold_metrics(
            y_validation,
            validation_probabilities,
            beta,
        )

        for row in fold_validation_threshold_metrics:
            row["split"] = split
            validation_threshold_metrics.append(row)

        # Save predictions for both datasets.
        train_predictions.append(
            pd.DataFrame(
                {
                    "split": split,
                    "sample_index": train_indices,
                    "target": y_train.to_numpy(),
                    "probability": train_probabilities,
                    "prediction": train_predictions_binary,
                }
            )
        )

        validation_predictions.append(
            pd.DataFrame(
                {
                    "split": split,
                    "sample_index": validation_indices,
                    "target": y_validation.to_numpy(),
                    "probability": validation_probabilities,
                    "prediction": validation_predictions_binary,
                }
            )
        )

        model_metadata = build_model_metadata(
            model_name=model_config["class"],
            model=model,
            dataset_feature_columns=dataset_feature_columns,
        )

        transformed_feature_names = get_transformed_feature_names(
            model
        )

        split_feature_names[split] = transformed_feature_names

        split_dir = save_split_artifacts(
            model=model,
            model_metadata=model_metadata,
            output_dir=output_dir,
            split=split,
            experiment_name=experiment_name,
            split_metrics={
                **metrics,
                "train_samples": len(train_indices),
                "validation_samples": len(validation_indices),
            },
        )

        with mlflow.start_run(
            run_name=f"{model_name}_split_{split}",
            nested=True,
        ):
            mlflow.log_param("model_alias", model_name)
            mlflow.log_param("split", split)
            mlflow.log_param("threshold", threshold)
            mlflow.log_param("beta", beta)
            mlflow.log_param("train_samples", len(train_indices))
            mlflow.log_param(
                "validation_samples",
                len(validation_indices),
            )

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
                    if key != "split"
                }
            )

            mlflow.log_artifacts(
                str(split_dir),
                artifact_path="split",
            )

        print(
            f"{model_name} | Split {split}: "
            f"train_AP={train_metrics['average_precision']:.5f} | "
            f"train_ROC_AUC={train_metrics['roc_auc']:.5f} | "
            f"validation_AP={validation_metrics['average_precision']:.5f} | "
            f"validation_ROC_AUC={validation_metrics['roc_auc']:.5f}"
        )

    train_predictions = pd.concat(
        train_predictions,
        ignore_index=True,
    )

    validation_predictions = pd.concat(
        validation_predictions,
        ignore_index=True,
    )

    results = {
        "split_metrics": split_metrics,
        "train_threshold_metrics": train_threshold_metrics,
        "validation_threshold_metrics": validation_threshold_metrics,
        "train_predictions": train_predictions,
        "validation_predictions": validation_predictions,
    }

    summary, threshold_summaries = save_results(
        results,
        output_dir,
    )

    # Threshold plots for both datasets.
    for dataset_name, threshold_summary in threshold_summaries.items():
        plot_threshold_metrics(
            threshold_summary=threshold_summary,
            beta=beta,
            output_dir=output_dir / "plots",
            dataset_name=dataset_name,
        )

    # Probability distribution plots for both datasets.
    plot_prediction_distributions(
        predictions=train_predictions,
        output_dir=output_dir,
        dataset_name="train",
    )

    plot_prediction_distributions(
        predictions=validation_predictions,
        output_dir=output_dir,
        dataset_name="validation",
    )

    log_transformed_features(
        model_name=model_name,
        split_feature_names=split_feature_names,
    )

    for metric, values in summary.items():
        mlflow.log_metric(
            f"{metric}_mean",
            values["mean"],
        )

        mlflow.log_metric(
            f"{metric}_std",
            values["std"],
        )

    # Log threshold metrics for both datasets.
    for dataset_name, threshold_summary in threshold_summaries.items():
        for row in threshold_summary.to_dict(orient="records"):
            step = int(round(row["threshold"] * 100))

            for metric in ("precision", "recall", f"f{beta}_score"):
                mlflow.log_metric(
                    f"{dataset_name}_{metric}_mean_by_threshold",
                    row[f"{metric}_mean"],
                    step=step,
                )

                mlflow.log_metric(
                    f"{dataset_name}_{metric}_std_by_threshold",
                    row[f"{metric}_std"],
                    step=step,
                )

    mlflow.log_artifacts(str(output_dir))

    return summary


def run_experiment(config):
    """Run cross-validation for one or multiple models."""

    experiment_config = config["experiment"]

    dataset_manifest = load_dataset_manifest(
        config["dataset"]["manifest"]
    )

    dataframe, target = load_training_data(dataset_manifest)

    dataset_metadata = build_dataset_metadata(
        dataframe=dataframe,
        manifest=dataset_manifest,
    )

    dataset_feature_columns = dataset_metadata["feature_columns"]

    y = dataframe[target]
    validate_binary_target(y)

    cv_config = config["cross_validation"]

    splits = build_cross_validation_splits(
        y=y,
        config=cv_config,
    )

    n_splits = len(splits)

    if n_splits == 0:
        raise ValueError(
            "Cross-validation did not generate any splits."
        )

    default_threshold = config.get("threshold", 0.5)
    beta = config.get("beta", 0.5)

    base_output_dir = resolve_output_dir(
        config,
        Path("outputs/cross_validation") / experiment_config["name"],
    )

    base_output_dir.mkdir(parents=True, exist_ok=True)

    log_dataset_metadata(dataset_metadata)
    log_cv_configuration(cv_config, n_splits)

    model_configs = get_model_configs(config)

    experiment_summaries = []

    for model_info in model_configs:
        model_name = model_info["name"]
        output_name = model_info["output_name"]
        model_config = model_info["config"]

        threshold = model_config.get(
            "threshold",
            default_threshold,
        )

        output_dir = base_output_dir / output_name
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"Running model: {model_name}")
        print(f"Threshold: {threshold:.2f}")
        print(f"{'=' * 60}")

        with mlflow.start_run(
            run_name=model_name,
            nested=True,
        ):
            mlflow.log_param(
                "model_output_name",
                output_name,
            )

            summary = run_model_experiment(
                model_name=model_name,
                model_config=model_config,
                dataframe=dataframe,
                y=y,
                dataset_feature_columns=dataset_feature_columns,
                splits=splits,
                output_dir=output_dir,
                experiment_name=experiment_config["name"],
                threshold=threshold,
                beta=beta,
            )

        experiment_summaries.append(
            {
                "model_name": model_name,
                "model_class": model_config["class"],
                "threshold": threshold,
                "summary": summary,
            }
        )

    save_experiment_summary(
        summaries=experiment_summaries,
        output_dir=base_output_dir,
    )

    mlflow.log_artifact(
        str(base_output_dir / "cross_validation_summary.csv")
    )

    return {
        item["model_name"]: item["summary"]
        for item in experiment_summaries
    }


def print_summary(summary):
    """Print cross-validation metrics."""

    print("\nCross-validation summary")

    for metric, values in summary.items():
        print(
            f"{metric}: "
            f"{values['mean']:.5f} "
            f"+/- {values['std']:.5f}"
        )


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
        summaries = run_experiment(config)

    for model_name, summary in summaries.items():
        print(f"\n{'=' * 60}")
        print(f"Model: {model_name}")
        print(f"{'=' * 60}")

        print_summary(summary)


if __name__ == "__main__":
    main()