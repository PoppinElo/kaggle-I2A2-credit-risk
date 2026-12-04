"""Run backward feature ablation on original model inputs."""

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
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
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run feature ablation."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the feature ablation YAML configuration.",
    )
    return parser.parse_args()


def get_positive_probabilities(model, X):
    probabilities = model.predict_proba(X)

    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError(
            "Feature ablation expects binary classification."
        )

    return probabilities[:, 1]


def evaluate_feature_set(
    dataframe,
    target,
    model_config,
    inputs,
    splitter,
    return_first_model=False,
):
    """Evaluate a set of original inputs using cross-validation."""

    X = dataframe[inputs]
    y = dataframe[target]

    fold_scores = []
    first_model = None

    for train_indices, validation_indices in splitter.split(X, y):
        X_train = X.iloc[train_indices]
        X_validation = X.iloc[validation_indices]

        y_train = y.iloc[train_indices]
        y_validation = y.iloc[validation_indices]

        current_config = {
            **model_config,
            "inputs": inputs,
        }

        model = create_model(current_config)
        model.fit(X_train, y_train)

        if first_model is None:
            first_model = model

        probabilities = get_positive_probabilities(
            model,
            X_validation,
        )

        score = average_precision_score(
            y_validation,
            probabilities,
        )

        fold_scores.append(score)

    result = {
        "mean": float(np.mean(fold_scores)),
        "std": float(np.std(fold_scores)),
        "fold_scores": fold_scores,
    }

    if return_first_model:
        return result, first_model

    return result


def backward_ablation(
    dataframe,
    target,
    model_config,
    splitter,
    min_improvement,
    baseline=None,
):
    """Iteratively remove inputs when validation performance improves."""

    selected_inputs = list(model_config["inputs"])

    if not selected_inputs:
        raise ValueError("The model must have at least one input.")

    history = []

    if baseline is None:
        baseline = evaluate_feature_set(
            dataframe,
            target,
            model_config,
            selected_inputs,
            splitter,
        )

    current_score = baseline["mean"]

    history.append(
        {
            "iteration": 0,
            "removed_input": None,
            "remaining_inputs": selected_inputs.copy(),
            "mean_average_precision": current_score,
            "std_average_precision": baseline["std"],
        }
    )

    iteration = 1

    while len(selected_inputs) > 1:
        candidates = []

        for input_name in selected_inputs:
            candidate_inputs = [
                name
                for name in selected_inputs
                if name != input_name
            ]

            evaluation = evaluate_feature_set(
                dataframe,
                target,
                model_config,
                candidate_inputs,
                splitter,
            )

            candidates.append(
                {
                    "removed_input": input_name,
                    "remaining_inputs": candidate_inputs,
                    **evaluation,
                }
            )

        best_candidate = max(
            candidates,
            key=lambda candidate: candidate["mean"],
        )

        improvement = best_candidate["mean"] - current_score

        if improvement <= min_improvement:
            break

        selected_inputs = best_candidate["remaining_inputs"]
        current_score = best_candidate["mean"]

        history.append(
            {
                "iteration": iteration,
                "removed_input": best_candidate["removed_input"],
                "remaining_inputs": selected_inputs.copy(),
                "mean_average_precision": current_score,
                "std_average_precision": best_candidate["std"],
                "improvement": improvement,
            }
        )

        iteration += 1

        print(
            f"Removed {best_candidate['removed_input']}: "
            f"AP={current_score:.5f}, "
            f"improvement={improvement:.5f}"
        )

    return selected_inputs, history


def save_results(
    initial_inputs,
    selected_inputs,
    baseline,
    history,
    output_dir,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    history_dataframe = pd.DataFrame(history)

    history_dataframe["remaining_inputs"] = (
        history_dataframe["remaining_inputs"].apply(
            lambda values: json.dumps(values)
        )
    )

    history_dataframe.to_csv(
        output_dir / "ablation_history.csv",
        index=False,
    )

    final_result = history[-1]

    result = {
        "initial_inputs": initial_inputs,
        "selected_inputs": selected_inputs,
        "removed_inputs": [
            feature
            for feature in initial_inputs
            if feature not in selected_inputs
        ],
        "baseline": baseline,
        "final": {
            "mean": final_result["mean_average_precision"],
            "std": final_result["std_average_precision"],
        },
        "improvement": (
            final_result["mean_average_precision"] - baseline["mean"]
        ),
        "history": history,
    }

    save_json(result, output_dir / "metadata.json")

    return result


def run_experiment(config):
    dataset_manifest = load_dataset_manifest(
        config["dataset"]["manifest"]
    )

    dataframe, target = load_training_data(dataset_manifest)

    dataset_metadata = build_dataset_metadata(
        dataframe,
        dataset_manifest,
    )

    dataset_feature_columns = dataset_metadata["feature_columns"]

    model_config = config["model"]
    initial_inputs = list(model_config["inputs"])

    missing_columns = (
        set(initial_inputs + [target]) - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Columns not found in dataset: {sorted(missing_columns)}"
        )

    if not initial_inputs:
        raise ValueError("The model must have at least one input.")

    cv_config = config["cross_validation"]

    n_splits = cv_config.get("n_splits", 5)
    shuffle = cv_config.get("shuffle", True)
    random_state = cv_config.get("random_state", 42)

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )

    ablation_config = config["ablation"]
    min_improvement = ablation_config.get("min_improvement", 0.0)

    output_dir = resolve_output_dir(
        config,
        "outputs/feature_ablation",
    )

    with mlflow.start_run(
        run_name=config["experiment"]["name"],
    ):
        # Dataset metadata
        log_dataset_metadata(dataset_metadata)

        # Experiment configuration
        mlflow.log_param("model_class", model_config["class"])
        mlflow.log_param(
            "initial_inputs",
            json.dumps(initial_inputs),
        )
        mlflow.log_param("n_splits", n_splits)
        mlflow.log_param("shuffle", shuffle)
        mlflow.log_param("min_improvement", min_improvement)

        if random_state is not None:
            mlflow.log_param("random_state", random_state)

        if model_config.get("params"):
            mlflow.log_params(model_config["params"])

        # Evaluate baseline and retain its first fitted model.
        baseline, baseline_model = evaluate_feature_set(
            dataframe=dataframe,
            target=target,
            model_config=model_config,
            inputs=initial_inputs,
            splitter=splitter,
            return_first_model=True,
        )

        # Model metadata
        model_metadata = build_model_metadata(
            model_name=model_config["class"],
            model=baseline_model,
            dataset_feature_columns=dataset_feature_columns,
        )

        log_model_metadata(
            model_config["class"],
            model_metadata,
        )

        transformed_feature_names = get_transformed_feature_names(
            baseline_model
        )

        log_transformed_feature_names(
            model_name=model_config["class"],
            feature_names=transformed_feature_names,
            artifact_name="models/transformed_features.json",
        )

        # Backward feature ablation
        selected_inputs, history = backward_ablation(
            dataframe=dataframe,
            target=target,
            model_config=model_config,
            splitter=splitter,
            min_improvement=min_improvement,
            baseline=baseline,
        )

        result = save_results(
            initial_inputs=initial_inputs,
            selected_inputs=selected_inputs,
            baseline=baseline,
            history=history,
            output_dir=output_dir,
        )

        # Results
        final_mean = result["final"]["mean"]
        final_std = result["final"]["std"]

        mlflow.log_param(
            "selected_inputs",
            json.dumps(selected_inputs),
        )
        mlflow.log_param(
            "removed_inputs",
            json.dumps(result["removed_inputs"]),
        )

        mlflow.log_metric(
            "baseline_average_precision",
            baseline["mean"],
        )
        mlflow.log_metric(
            "baseline_std_average_precision",
            baseline["std"],
        )
        mlflow.log_metric(
            "final_average_precision",
            final_mean,
        )
        mlflow.log_metric(
            "final_std_average_precision",
            final_std,
        )
        mlflow.log_metric(
            "improvement",
            result["improvement"],
        )
        mlflow.log_metric(
            "selected_n_inputs",
            len(selected_inputs),
        )

        # Local result artifacts
        mlflow.log_artifact(
            str(output_dir / "ablation_history.csv")
        )
        mlflow.log_artifact(
            str(output_dir / "metadata.json")
        )

    return result


def main():
    args = parse_args()
    config = read_yaml(args.config)

    configure_mlflow(
        experiment_name=config["experiment"]["name"],
        tracking_uri=config.get("tracking_uri"),
    )

    result = run_experiment(config)

    print("\nSelected inputs:")

    for input_name in result["selected_inputs"]:
        print(f"- {input_name}")

    print(
        "\nBaseline AP: "
        f"{result['baseline']['mean']:.5f}"
    )
    print(
        "Final AP: "
        f"{result['final']['mean']:.5f}"
    )
    print(
        "Improvement: "
        f"{result['improvement']:.5f}"
    )


if __name__ == "__main__":
    main()