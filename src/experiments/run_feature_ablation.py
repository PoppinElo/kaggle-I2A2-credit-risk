"""Run backward feature ablation experiments."""

import argparse
import copy
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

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
from src.experiments.splitting import build_cross_validation_splits
from src.tracking import (
    build_dataset_metadata,
    build_model_metadata,
    log_dataset_metadata,
    log_model_metadata,
)


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------


def evaluate_feature_set(
    dataframe,
    target,
    model_config,
    inputs,
    splits,
    return_models=False,
):
    """Evaluate one feature set using predefined splits."""
    X = dataframe[inputs]
    y = dataframe[target]

    split_metrics = []
    split_models = []

    for split_number, (train_indices, validation_indices) in enumerate(
        splits,
        start=1,
    ):
        X_train = X.iloc[train_indices]
        X_validation = X.iloc[validation_indices]

        y_train = y.iloc[train_indices]
        y_validation = y.iloc[validation_indices]

        current_config = copy.deepcopy(model_config)
        current_config["inputs"] = list(inputs)

        model = create_model(current_config)
        model.fit(X_train, y_train)

        probabilities = get_positive_probabilities(
            model,
            X_validation,
        )

        average_precision = average_precision_score(
            y_validation,
            probabilities,
        )

        roc_auc = roc_auc_score(
            y_validation,
            probabilities,
        )

        split_metrics.append(
            {
                "split": split_number,
                "average_precision": float(average_precision),
                "roc_auc": float(roc_auc),
                "probabilities": probabilities,
                "validation_target": y_validation.to_numpy(),
                "train_samples": len(train_indices),
                "validation_samples": len(validation_indices),
            }
        )

        if return_models:
            split_models.append((split_number, model))

    average_precision_scores = [
        row["average_precision"] for row in split_metrics
    ]

    roc_auc_scores = [
        row["roc_auc"] for row in split_metrics
    ]

    result = {
        "split_metrics": split_metrics,
        "average_precision_mean": float(
            np.mean(average_precision_scores)
        ),
        "average_precision_std": float(
            np.std(average_precision_scores, ddof=1)
        ),
        "roc_auc_mean": float(np.mean(roc_auc_scores)),
        "roc_auc_std": float(
            np.std(roc_auc_scores, ddof=1)
        ),
    }

    if return_models:
        result["models"] = split_models

    return result


# ---------------------------------------------------------------------
# Model artifacts
# ---------------------------------------------------------------------


def save_selected_models(
    models,
    model_config,
    dataset_feature_columns,
    output_dir,
):
    """Save the models belonging to the selected ablation path."""
    output_dir = Path(output_dir)

    for split_number, model in models:
        split_dir = output_dir / f"split_{split_number}"
        split_dir.mkdir(parents=True, exist_ok=True)

        model_config_for_split = copy.deepcopy(model_config)

        joblib.dump(
            model,
            split_dir / "model.joblib",
        )

        save_json(
            model_config_for_split,
            split_dir / "model_config.json",
        )

        model_metadata = build_model_metadata(
            model_name=model_config["class"],
            model=model,
            dataset_feature_columns=dataset_feature_columns,
        )

        save_json(
            model_metadata,
            split_dir / "model_metadata.json",
        )


# ---------------------------------------------------------------------
# Ablation algorithm
# ---------------------------------------------------------------------


def build_candidate_rows(
    iteration,
    removed_input,
    inputs,
    evaluation,
    selected=False,
):
    """Build one CSV row per split for a feature-set evaluation."""
    rows = []

    for split_metrics in evaluation["split_metrics"]:
        rows.append(
            {
                "iteration": iteration,
                "removed_input": removed_input,
                "remaining_inputs": json.dumps(inputs),
                "n_inputs": len(inputs),
                "split": split_metrics["split"],
                "average_precision": split_metrics["average_precision"],
                "roc_auc": split_metrics["roc_auc"],
                "average_precision_mean": evaluation[
                    "average_precision_mean"
                ],
                "average_precision_std": evaluation[
                    "average_precision_std"
                ],
                "roc_auc_mean": evaluation["roc_auc_mean"],
                "roc_auc_std": evaluation["roc_auc_std"],
                "selected": selected,
            }
        )

    return rows


def build_threshold_metric_rows(
    model_name,
    iteration,
    removed_input,
    inputs,
    evaluation,
    thresholds,
    beta=1.0,
):
    """Build threshold metric rows for one selected feature set."""
    rows = []

    for split_metrics in evaluation["split_metrics"]:
        probabilities = split_metrics["probabilities"]
        y_validation = split_metrics["validation_target"]

        for threshold in thresholds:
            predictions = (probabilities >= threshold).astype(int)

            rows.append(
                {
                    "model_name": model_name,
                    "iteration": iteration,
                    "removed_input": removed_input,
                    "features": json.dumps(inputs),
                    "n_features": len(inputs),
                    "split": split_metrics["split"],
                    "threshold": float(threshold),
                    "precision": float(
                        precision_score(
                            y_validation,
                            predictions,
                            zero_division=0,
                        )
                    ),
                    "recall": float(
                        recall_score(
                            y_validation,
                            predictions,
                            zero_division=0,
                        )
                    ),
                    "fbeta_score": float(
                        fbeta_score(
                            y_validation,
                            predictions,
                            beta=beta,
                            zero_division=0,
                        )
                    ),
                    "average_precision": split_metrics[
                        "average_precision"
                    ],
                    "roc_auc": split_metrics["roc_auc"],
                }
            )

    return rows


def build_history_row(
    iteration,
    removed_input,
    inputs,
    evaluation,
    improvement=0.0,
):
    """Build one row for the baseline or selected ablation path."""
    return {
        "iteration": iteration,
        "removed_input": removed_input,
        "remaining_inputs": list(inputs),
        "n_inputs": len(inputs),
        "average_precision_mean": evaluation[
            "average_precision_mean"
        ],
        "average_precision_std": evaluation[
            "average_precision_std"
        ],
        "roc_auc_mean": evaluation["roc_auc_mean"],
        "roc_auc_std": evaluation["roc_auc_std"],
        "improvement": float(improvement),
    }


def backward_ablation(
    dataframe,
    target,
    model_config,
    splits,
    baseline_evaluation,
    min_improvement,
    dataset_feature_columns,
    output_dir,
    model_name,
    thresholds,
    beta=1.0,
):
    """Run backward feature ablation.

    The selection criterion is mean average precision.

    For each iteration, only the current best candidate's split models
    are retained in memory. Models from other candidates are discarded.
    """
    selected_inputs = list(model_config["inputs"])

    baseline_evaluation_for_history = {
        key: value
        for key, value in baseline_evaluation.items()
        if key != "models"
    }

    # -------------------------------------------------------------
    # Baseline
    # -------------------------------------------------------------

    print("\n" + "=" * 65)
    print("BASELINE")
    print("=" * 65)

    print(f"Number of inputs: {len(selected_inputs)}")
    print(
        f"Average Precision: "
        f"{baseline_evaluation['average_precision_mean']:.5f} "
        f"± {baseline_evaluation['average_precision_std']:.5f}"
    )
    print(
        f"ROC AUC: "
        f"{baseline_evaluation['roc_auc_mean']:.5f} "
        f"± {baseline_evaluation['roc_auc_std']:.5f}"
    )

    history = [
        build_history_row(
            iteration=0,
            removed_input=None,
            inputs=selected_inputs,
            evaluation=baseline_evaluation_for_history,
        )
    ]

    candidate_rows = build_candidate_rows(
        iteration=0,
        removed_input=None,
        inputs=selected_inputs,
        evaluation=baseline_evaluation_for_history,
        selected=True,
    )

    threshold_metric_rows = build_threshold_metric_rows(
        model_name=model_name,
        iteration=0,
        removed_input=None,
        inputs=selected_inputs,
        evaluation=baseline_evaluation,
        thresholds=thresholds,
        beta=beta,
    )

    previous_average_precision = baseline_evaluation[
        "average_precision_mean"
    ]

    # Save all splits belonging to the baseline.
    save_selected_models(
        models=baseline_evaluation["models"],
        model_config={
            **model_config,
            "inputs": selected_inputs,
        },
        dataset_feature_columns=dataset_feature_columns,
        output_dir=Path(output_dir) / "baseline",
    )

    iteration = 0

    # -------------------------------------------------------------
    # Backward feature selection
    # -------------------------------------------------------------

    while len(selected_inputs) > 1:
        iteration += 1

        print("\n" + "=" * 65)
        print(f"ITERATION {iteration}")
        print("=" * 65)

        best_candidate = None
        best_candidate_rows_start = len(candidate_rows)

        # Evaluate every possible feature removal.
        for input_to_remove in selected_inputs:

            candidate_inputs = [
                feature
                for feature in selected_inputs
                if feature != input_to_remove
            ]

            print("\n" + "-" * 65)
            print(f"Trying to remove: {input_to_remove}")
            print(f"Remaining inputs: {len(candidate_inputs)}")

            evaluation = evaluate_feature_set(
                dataframe=dataframe,
                target=target,
                model_config=model_config,
                inputs=candidate_inputs,
                splits=splits,
                return_models=True,
            )

            # Print candidate metrics.
            print(
                f"Average Precision: "
                f"{evaluation['average_precision_mean']:.5f} "
                f"± {evaluation['average_precision_std']:.5f}"
            )

            print(
                f"ROC AUC: "
                f"{evaluation['roc_auc_mean']:.5f} "
                f"± {evaluation['roc_auc_std']:.5f}"
            )

            improvement = (
                evaluation["average_precision_mean"]
                - previous_average_precision
            )

            print(
                f"Average Precision improvement: "
                f"{improvement:+.5f}"
            )

            candidate_rows.extend(
                build_candidate_rows(
                    iteration=iteration,
                    removed_input=input_to_remove,
                    inputs=candidate_inputs,
                    evaluation=evaluation,
                )
            )

            # Keep the candidate with the highest mean AP.
            if (
                best_candidate is None
                or evaluation["average_precision_mean"]
                > best_candidate["evaluation"]["average_precision_mean"]
            ):
                best_candidate = {
                    "removed_input": input_to_remove,
                    "inputs": candidate_inputs,
                    "evaluation": evaluation,
                }

            # Release models from candidates that are not retained.
            # If this is the best candidate, its evaluation remains
            # referenced by best_candidate.
            del evaluation

        # ---------------------------------------------------------
        # Decide whether to accept the best candidate
        # ---------------------------------------------------------

        best_evaluation = best_candidate["evaluation"]

        improvement = (
            best_evaluation["average_precision_mean"]
            - previous_average_precision
        )

        print("\n" + "-" * 65)
        print("ITERATION SUMMARY")
        print("-" * 65)

        print(
            f"Best feature to remove: "
            f"{best_candidate['removed_input']}"
        )

        print(
            f"Best candidate Average Precision: "
            f"{best_evaluation['average_precision_mean']:.5f} "
            f"± {best_evaluation['average_precision_std']:.5f}"
        )

        print(
            f"Best candidate ROC AUC: "
            f"{best_evaluation['roc_auc_mean']:.5f} "
            f"± {best_evaluation['roc_auc_std']:.5f}"
        )

        print(
            f"Average Precision improvement: "
            f"{improvement:+.5f}"
        )

        # Stop if the best candidate does not improve enough.
        if improvement <= min_improvement:
            print("\nREJECTED")
            print(
                f"Removing '{best_candidate['removed_input']}' "
                f"does not meet the minimum improvement "
                f"({min_improvement:.5f})."
            )
            print("Stopping feature ablation.")

            del best_candidate
            break

        # ---------------------------------------------------------
        # Accept candidate
        # ---------------------------------------------------------

        selected_inputs = best_candidate["inputs"]

        print("\nACCEPTED")
        print(
            f"Removed feature: {best_candidate['removed_input']}"
        )
        print(f"Remaining inputs: {len(selected_inputs)}")

        print(
            f"Selected Average Precision: "
            f"{best_evaluation['average_precision_mean']:.5f} "
            f"± {best_evaluation['average_precision_std']:.5f}"
        )

        print(
            f"Selected ROC AUC: "
            f"{best_evaluation['roc_auc_mean']:.5f} "
            f"± {best_evaluation['roc_auc_std']:.5f}"
        )

        # Mark the winning candidate's split rows as selected.
        for row in candidate_rows[best_candidate_rows_start:]:
            if row["removed_input"] == best_candidate["removed_input"]:
                row["selected"] = True

        history.append(
            build_history_row(
                iteration=iteration,
                removed_input=best_candidate["removed_input"],
                inputs=selected_inputs,
                evaluation=best_evaluation,
                improvement=improvement,
            )
        )

        # Save only the models belonging to the accepted candidate.
        iteration_dir = (
            Path(output_dir)
            / "iterations"
            / f"iteration_{iteration:02d}"
        )

        save_selected_models(
            models=best_evaluation["models"],
            model_config={
                **model_config,
                "inputs": selected_inputs,
            },
            dataset_feature_columns=dataset_feature_columns,
            output_dir=iteration_dir,
        )

        threshold_metric_rows.extend(
            build_threshold_metric_rows(
                model_name=model_name,
                iteration=iteration,
                removed_input=best_candidate["removed_input"],
                inputs=selected_inputs,
                evaluation=best_evaluation,
                thresholds=thresholds,
                beta=beta,
            )
        )

        previous_average_precision = best_evaluation[
            "average_precision_mean"
        ]

        # Release selected models before the next iteration.
        del best_candidate

    return {
        "selected_inputs": selected_inputs,
        "history": history,
        "candidate_rows": candidate_rows,
        "threshold_metric_rows": threshold_metric_rows,
    }


# ---------------------------------------------------------------------
# Results and plots
# ---------------------------------------------------------------------


def save_results(
    result,
    model_config,
    output_dir,
):
    """Save candidate metrics, selected path and experiment metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates_dataframe = pd.DataFrame(
        result["candidate_rows"]
    )

    candidates_dataframe.to_csv(
        output_dir / "ablation_candidates.csv",
        index=False,
    )

    threshold_metrics_dataframe = pd.DataFrame(
        result["threshold_metric_rows"]
    )

    threshold_metrics_dataframe.to_csv(
        output_dir / "ablation_threshold_metrics.csv",
        index=False,
    )

    history_dataframe = pd.DataFrame(result["history"])

    history_dataframe["remaining_inputs"] = history_dataframe[
        "remaining_inputs"
    ].apply(json.dumps)

    history_dataframe.to_csv(
        output_dir / "ablation_history.csv",
        index=False,
    )

    baseline = result["history"][0]
    final = result["history"][-1]

    metadata = {
        "model": {
            "class": model_config["class"],
            "params": model_config.get("params", {}),
        },
        "initial_inputs": result["initial_inputs"],
        "selected_inputs": result["selected_inputs"],
        "removed_inputs": [
            feature
            for feature in result["initial_inputs"]
            if feature not in result["selected_inputs"]
        ],
        "baseline": {
            "average_precision_mean": baseline[
                "average_precision_mean"
            ],
            "average_precision_std": baseline[
                "average_precision_std"
            ],
            "roc_auc_mean": baseline["roc_auc_mean"],
            "roc_auc_std": baseline["roc_auc_std"],
        },
        "final": {
            "average_precision_mean": final[
                "average_precision_mean"
            ],
            "average_precision_std": final[
                "average_precision_std"
            ],
            "roc_auc_mean": final["roc_auc_mean"],
            "roc_auc_std": final["roc_auc_std"],
        },
        "average_precision_improvement": (
            final["average_precision_mean"]
            - baseline["average_precision_mean"]
        ),
        "history": result["history"],
    }

    save_json(
        metadata,
        output_dir / "metadata.json",
    )

    return metadata


def plot_metric_evolution(
    history,
    metric,
    output_path,
    title,
):
    """Plot mean metric and its standard deviation along the selected path."""
    x = [row["n_inputs"] for row in history]
    means = [row[f"{metric}_mean"] for row in history]
    stds = [row[f"{metric}_std"] for row in history]

    lower = np.asarray(means) - np.asarray(stds)
    upper = np.asarray(means) + np.asarray(stds)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        x,
        means,
        marker="o",
        label="Mean",
    )

    ax.fill_between(
        x,
        lower,
        upper,
        alpha=0.2,
        label="Mean ± std",
    )

    ax.set_title(title)
    ax.set_xlabel("Number of remaining inputs")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_plots(history, output_dir):
    """Save the evolution plots for the selected ablation path."""
    plots_dir = Path(output_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_metric_evolution(
        history=history,
        metric="average_precision",
        output_path=plots_dir / "average_precision_evolution.png",
        title="Average Precision evolution",
    )

    plot_metric_evolution(
        history=history,
        metric="roc_auc",
        output_path=plots_dir / "roc_auc_evolution.png",
        title="ROC AUC evolution",
    )


# ---------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------


def log_model_configuration(model_config):
    """Log model configuration parameters to the active MLflow run."""
    mlflow.log_param("model_class", model_config["class"])

    mlflow.log_param(
        "inputs",
        json.dumps(model_config["inputs"]),
    )

    for name, value in model_config.get("params", {}).items():
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, default=str)

        mlflow.log_param(f"model_{name}", value)


def log_ablation_results(result):
    """Log selected-path metrics to MLflow."""
    for row in result["history"]:
        step = row["iteration"]

        mlflow.log_metric(
            "average_precision_mean",
            row["average_precision_mean"],
            step=step,
        )

        mlflow.log_metric(
            "average_precision_std",
            row["average_precision_std"],
            step=step,
        )

        mlflow.log_metric(
            "roc_auc_mean",
            row["roc_auc_mean"],
            step=step,
        )

        mlflow.log_metric(
            "roc_auc_std",
            row["roc_auc_std"],
            step=step,
        )

    baseline = result["history"][0]
    final = result["history"][-1]

    mlflow.log_metric(
        "average_precision_improvement",
        final["average_precision_mean"]
        - baseline["average_precision_mean"],
    )

    mlflow.log_metric(
        "selected_n_inputs",
        len(result["selected_inputs"]),
    )


# ---------------------------------------------------------------------
# Model experiment
# ---------------------------------------------------------------------


def run_model_experiment(
    model_name,
    model_config,
    dataframe,
    target,
    dataset_metadata,
    experiment_config,
    base_output_dir,
):
    """Run feature ablation for one model."""
    initial_inputs = model_config.get("inputs")

    if not isinstance(initial_inputs, list) or not initial_inputs:
        raise ValueError(
            f"Model '{model_name}' must define a non-empty inputs list."
        )

    if len(initial_inputs) != len(set(initial_inputs)):
        raise ValueError(
            f"Model '{model_name}' contains duplicated inputs."
        )

    missing_inputs = [
        feature
        for feature in initial_inputs
        if feature not in dataset_metadata["feature_columns"]
    ]

    if missing_inputs:
        raise ValueError(
            f"Model '{model_name}' contains unknown inputs: {missing_inputs}"
        )

    if target not in dataframe.columns:
        raise ValueError(f"Target column '{target}' is missing.")

    model_config = copy.deepcopy(model_config)

    # Generate the splits once and reuse them for every feature set.
    cross_validation_config = experiment_config["cross_validation"]

    splits = build_cross_validation_splits(
        y=dataframe[target],
        config=cross_validation_config,
    )

    ablation_config = experiment_config.get("ablation", {})
    min_improvement = ablation_config.get("min_improvement", 0.0)

    output_dir = base_output_dir / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Print the actual model output directory.
    print(f"\nModel output directory:\n{output_dir.resolve()}\n")

    # Log model-level parameters.
    log_model_configuration(model_config)

    mlflow.log_param("model_output_name", model_name)

    # Log cross-validation configuration.
    mlflow.log_param(
        "cv_method",
        cross_validation_config["method"],
    )
    mlflow.log_param("cv_n_splits", len(splits))
    mlflow.log_param(
        "cv_params",
        json.dumps(cross_validation_config.get("params", {})),
    )

    mlflow.log_param("min_improvement", min_improvement)

    thresholds = ablation_config.get(
        "thresholds",
        np.round(np.arange(0, 1.001, 0.05), 2).tolist(),
    )

    beta = ablation_config.get("beta", 0.5) # La competencia de Kaggle usa score fbeta con 0.5

    if (
        not isinstance(thresholds, list)
        or not thresholds
        or any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not np.isfinite(value)
            or not 0 <= value <= 1
            for value in thresholds
        )
    ):
        raise ValueError(
            "'thresholds' must be a non-empty list of numbers between 0 and 1."
        )

    if len(thresholds) != len(set(thresholds)):
        raise ValueError("Thresholds must not contain duplicates.")

    if (
        not isinstance(beta, (int, float))
        or isinstance(beta, bool)
        or not np.isfinite(beta)
        or beta <= 0
    ):
        raise ValueError("'beta' must be a positive finite number.")

    # Log validated configuration.
    mlflow.log_param("thresholds", json.dumps(thresholds))
    mlflow.log_param("beta", beta)

    # Evaluate and save the baseline.
    baseline_evaluation = evaluate_feature_set(
        dataframe=dataframe,
        target=target,
        model_config=model_config,
        inputs=initial_inputs,
        splits=splits,
        return_models=True,
    )

    # Register representative model metadata in MLflow.
    first_baseline_model = baseline_evaluation["models"][0][1]

    baseline_model_metadata = build_model_metadata(
        model_name=model_config["class"],
        model=first_baseline_model,
        dataset_feature_columns=dataset_metadata["feature_columns"],
    )

    log_model_metadata(
        model_name=model_config["class"],
        metadata=baseline_model_metadata,
    )

    # Run backward ablation.
    ablation_result = backward_ablation(
        dataframe=dataframe,
        target=target,
        model_config=model_config,
        splits=splits,
        model_name=model_name,
        thresholds=thresholds,
        beta=beta,
        baseline_evaluation=baseline_evaluation,
        min_improvement=min_improvement,
        dataset_feature_columns=dataset_metadata["feature_columns"],
        output_dir=output_dir,
    )

    result = {
        **ablation_result,
        "initial_inputs": list(initial_inputs),
    }

    # Save local results and plots.
    metadata = save_results(
        result=result,
        model_config=model_config,
        output_dir=output_dir,
    )

    save_plots(
        history=result["history"],
        output_dir=output_dir,
    )

    # Log selected-path metrics and all local artifacts.
    log_ablation_results(result)

    mlflow.log_param(
        "selected_inputs",
        json.dumps(result["selected_inputs"]),
    )

    mlflow.log_param(
        "removed_inputs",
        json.dumps(metadata["removed_inputs"]),
    )

    mlflow.log_artifacts(str(output_dir))

    return {
        "selected_inputs": result["selected_inputs"],
        "history": result["history"],
        "metadata": metadata,
        "output_dir": str(output_dir),
    }


# ---------------------------------------------------------------------
# Experiment entry point
# ---------------------------------------------------------------------


def run_experiment(config):
    """Run feature ablation for exactly one model."""
    experiment_config = config["experiment"]

    dataset_manifest = load_dataset_manifest(
        config["dataset"]["manifest"]
    )

    dataframe, target = load_training_data(dataset_manifest)

    validate_binary_target(dataframe[target])

    dataset_metadata = build_dataset_metadata(
        dataframe,
        dataset_manifest,
    )

    # Dataset metadata belongs to the parent experiment run.
    log_dataset_metadata(dataset_metadata)

    model_configs = get_model_configs(config)

    if len(model_configs) != 1:
        raise ValueError(
            "Feature ablation supports exactly one model per experiment. "
            "Use a separate experiment configuration for each model."
        )

    base_output_dir = resolve_output_dir(
        config,
        Path("outputs/feature_ablation")
        / experiment_config["name"],
    )

    print(f"\nExperiment output directory:\n{base_output_dir.resolve()}")

    model_entry = model_configs[0]
    model_name = model_entry["output_name"]
    model_config = model_entry["config"]

    print(f"\nRunning feature ablation: {model_name}")

    with mlflow.start_run(
        run_name=model_entry["name"],
        nested=True,
    ):
        result = run_model_experiment(
            model_name=model_name,
            model_config=model_config,
            dataframe=dataframe,
            target=target,
            dataset_metadata=dataset_metadata,
            experiment_config=experiment_config,
            base_output_dir=base_output_dir,
        )

    print("\n" + "=" * 65)
    print("FEATURE ABLATION COMPLETED")
    print("=" * 65)

    print(f"\nOutput directory:\n{Path(result['output_dir']).resolve()}")

    print(f"\nInitial inputs: {len(result['metadata']['initial_inputs'])}")
    print(f"Selected inputs: {len(result['selected_inputs'])}")

    print(f"\nSelected inputs:\n{result['selected_inputs']}")

    baseline = result["history"][0]
    final = result["history"][-1]

    print("\nFinal metrics")
    print("-" * 65)

    print(
        "Average Precision: "
        f"{baseline['average_precision_mean']:.5f} "
        "-> "
        f"{final['average_precision_mean']:.5f}"
    )

    print(
        "ROC AUC: "
        f"{baseline['roc_auc_mean']:.5f} "
        "-> "
        f"{final['roc_auc_mean']:.5f}"
    )

    print("=" * 65)

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run backward feature ablation."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to the experiment YAML configuration.",
    )

    args = parser.parse_args()

    config = read_yaml(args.config)

    experiment_name = config["experiment"]["name"]

    configure_mlflow(
        experiment_name=experiment_name,
        tracking_uri=config["experiment"].get("tracking_uri"),
    )

    with mlflow.start_run(
        run_name=f"{experiment_name}_feature_ablation"
    ):
        run_experiment(config)


if __name__ == "__main__":
    main()