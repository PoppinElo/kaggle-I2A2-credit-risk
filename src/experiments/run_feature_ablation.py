"""
Backward sequential feature ablation for the I2A2 Peru Bank Credit Risk project.

Selection criterion:
Mean fold Average Precision (AP).

Also calculates F-beta across configured thresholds and logs the experiment
and artifacts to MLflow, following the project's cross-validation script.

Example:
python -m src.experiments.run_feature_ablation \
    --config configs/experiments/cross_validation.yaml \
    --dataset-manifest src/configs/datasets/processed_v02.yaml \
    --model logistic_regression_02_balanced
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, fbeta_score
from sklearn.model_selection import StratifiedKFold

from src.etl import load_data_from_postgres
from src.models.definitions.logistic_regression_01 import LogisticRegressionModel01
from src.models.definitions.logistic_regression_02 import LogisticRegressionModel02

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET = "good_credit_risk"
POSITIVE_CLASS = 1

MODEL_DEFINITIONS = {
    "logistic_regression_01": LogisticRegressionModel01,
    "logistic_regression_01_balanced": LogisticRegressionModel01,
    "logistic_regression_02": LogisticRegressionModel02,
    "logistic_regression_02_balanced": LogisticRegressionModel02,
}


# ---------------------------------------------------------------------
# CONFIGURATION / DATASET
# ---------------------------------------------------------------------
def read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def load_manifest(path: Path) -> dict:
    manifest = read_yaml(path)
    info = manifest.get("dataset", {})
    missing = [key for key in ("schema", "version", "target") if not info.get(key)]
    if missing:
        raise ValueError(f"Dataset manifest is missing keys: {missing}")
    return manifest


def validate_thresholds(thresholds: list[float]) -> None:
    if not thresholds:
        raise ValueError("At least one threshold is required.")
    if any(not 0 <= float(t) <= 1 for t in thresholds):
        raise ValueError("Thresholds must be between 0 and 1.")
    if len(thresholds) != len(set(thresholds)):
        raise ValueError("Thresholds must be unique.")
    if thresholds != sorted(thresholds):
        raise ValueError("Thresholds must be sorted.")


# ---------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------
def get_model_features(definition_class, params: dict) -> list[str]:
    """
    Get all features available in the model definition.

    The model class is responsible for declaring its feature groups
    and exposing the resulting list through its instance.
    """
    model = definition_class(params=params)
    if not hasattr(model, "available_features"):
        raise AttributeError(
            f"{definition_class.__name__} must expose 'available_features'."
        )
    return model.available_features.copy()


def build_model(
    definition_class,
    params: dict,
    selected_features: list[str],
):
    """
    Build a model instance using the requested feature subset.

    Feature selection and preprocessing are handled internally
    by the model definition.
    """
    model_definition = definition_class(params=params, features=selected_features)
    if model_definition.features != selected_features:
        raise ValueError(
            "The model instance did not preserve the requested feature selection."
        )
    return model_definition.build()


def get_positive_class_probabilities(
    model,
    X: pd.DataFrame,
    positive_class: int = POSITIVE_CLASS,
) -> np.ndarray:
    """
    Return probabilities corresponding to the requested positive class.

    Avoids assuming that predict_proba()[:, 1] always corresponds
    to the positive class.
    """
    probabilities = model.predict_proba(X)
    classes = model.classes_
    positive_class_indices = np.flatnonzero(classes == positive_class)
    if len(positive_class_indices) != 1:
        raise ValueError(
            f"Positive class {positive_class} not found uniquely "
            f"in model classes: {classes}"
        )
    positive_class_index = positive_class_indices[0]
    return probabilities[:, positive_class_index]


# ---------------------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------------------
def evaluate_features(
    X: pd.DataFrame,
    y: pd.Series,
    selected_features: list[str],
    definition_class,
    params: dict,
    splits: list[tuple[np.ndarray, np.ndarray]],
    iteration: int,
    candidate_removed: str | None,
    thresholds: list[float],
    beta: float,
) -> tuple[dict, list[dict], list[dict]]:
    """
    Evaluate one feature set.

    Returns:
    - aggregate AP summary
    - fold-level AP records
    - fold/threshold-level F-beta records
    """
    fold_records = []
    threshold_records = []

    for fold_number, (train_idx, valid_idx) in enumerate(splits, start=1):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

        # Each evaluation gets an independent model instance.
        model = build_model(
            definition_class=definition_class,
            params=params,
            selected_features=selected_features,
        )
        model.fit(X_train, y_train)
        probabilities = get_positive_class_probabilities(
            model,
            X_valid,
            positive_class=POSITIVE_CLASS,
        )

        ap = average_precision_score(y_valid, probabilities)
        fold_records.append({
            "iteration": iteration,
            "candidate_removed": candidate_removed or "",
            "fold": fold_number,
            "average_precision": float(ap),
            "n_features": len(selected_features),
            "features": json.dumps(selected_features, ensure_ascii=False),
        })

        for threshold in thresholds:
            predictions = (probabilities >= threshold).astype(int)
            score = fbeta_score(
                y_valid,
                predictions,
                beta=beta,
                zero_division=0,
            )
            threshold_records.append({
                "iteration": iteration,
                "candidate_removed": candidate_removed or "",
                "fold": fold_number,
                "threshold": float(threshold),
                "fbeta": float(score),
                "beta": float(beta),
                "n_features": len(selected_features),
                "features": json.dumps(selected_features, ensure_ascii=False),
            })

    ap_values = np.array([row["average_precision"] for row in fold_records])
    summary = {
        "iteration": iteration,
        "candidate_removed": candidate_removed or "",
        "n_features": len(selected_features),
        "ap_mean": float(ap_values.mean()),
        "ap_std": float(ap_values.std(ddof=1)) if len(ap_values) > 1 else 0.0,
        "features": json.dumps(selected_features, ensure_ascii=False),
    }
    return summary, fold_records, threshold_records


# ---------------------------------------------------------------------
# PLOTS
# ---------------------------------------------------------------------
def plot_fbeta_ablation_path(
    path_summary_df: pd.DataFrame,
    beta: float,
    output_path: Path,
) -> None:
    """
    Plot F-beta vs threshold for the baseline and accepted feature sets.

    The shaded band is mean ± 1 fold standard deviation.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for label, group in path_summary_df.groupby("path_label", sort=False):
        group = group.sort_values("threshold")
        mean = group["fbeta_mean"]
        std = group["fbeta_std"].fillna(0)

        ax.plot(
            group["threshold"],
            mean,
            marker="o",
            linewidth=2,
            label=label,
        )
        ax.fill_between(
            group["threshold"],
            (mean - std).clip(0, 1),
            (mean + std).clip(0, 1),
            alpha=0.12,
        )

    ax.axvline(0.50, linestyle="--", linewidth=1, label="Threshold = 0.50")
    ax.set_title(f"F{beta:g} vs Threshold — Accepted Ablation Path")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel(f"F{beta:g}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# MLFLOW
# ---------------------------------------------------------------------
def log_ap_metrics(model_name: str, summary_df: pd.DataFrame) -> None:
    """Log AP mean/std for each evaluated feature set."""
    for _, row in summary_df.iterrows():
        tag = f"{model_name}_iteration_{int(row['iteration'])}"
        candidate = row["candidate_removed"] or "baseline"
        key = f"{tag}_{candidate}".replace(" ", "_")
        mlflow.log_metric(f"{key}_ap_mean", float(row["ap_mean"]))
        mlflow.log_metric(f"{key}_ap_std", float(row["ap_std"]))
        mlflow.log_metric(f"{key}_n_features", int(row["n_features"]))


def log_path_threshold_metrics(
    model_name: str,
    path_summary_df: pd.DataFrame,
) -> None:
    """Log F-beta mean/std by threshold for each accepted path point."""
    for _, row in path_summary_df.iterrows():
        path_point = str(row["path_point"])
        step = int(round(float(row["threshold"]) * 100))
        mlflow.log_metric(
            f"{model_name}_{path_point}_fbeta_mean_by_threshold",
            float(row["fbeta_mean"]),
            step=step,
        )
        if pd.notna(row["fbeta_std"]):
            mlflow.log_metric(
                f"{model_name}_{path_point}_fbeta_std_by_threshold",
                float(row["fbeta_std"]),
                step=step,
            )


# ---------------------------------------------------------------------
# MAIN ABLATION
# ---------------------------------------------------------------------
def run_ablation(
    config_path: Path,
    manifest_path: Path,
    model_name: str,
    min_improvement: float,
    output_root: Path,
) -> None:
    config = read_yaml(config_path)
    manifest = load_manifest(manifest_path)
    dataset_info = manifest["dataset"]

    if model_name not in MODEL_DEFINITIONS:
        valid = ", ".join(sorted(MODEL_DEFINITIONS))
        raise ValueError(f"Unknown model '{model_name}'. Choose one of: {valid}")

    model_config = next(
        (item for item in config.get("models", []) if item.get("name") == model_name),
        None,
    )
    if model_config is None:
        raise ValueError(
            f"Model '{model_name}' is not listed in {config_path}. "
            "Add it to the config or choose a configured model name."
        )

    experiment_config = config["experiment"]
    cv_config = experiment_config["cv"]
    beta = float(experiment_config["scoring"]["beta"])
    thresholds = [float(t) for t in experiment_config["thresholds"]["values"]]
    validate_thresholds(thresholds)

    definition_class = MODEL_DEFINITIONS[model_name]
    params = model_config.get("params", {})

    # Obtain the initial feature list directly from the model instance.
    feature_names = get_model_features(
        definition_class=definition_class,
        params=params,
    )

    train = load_data_from_postgres(
        schema=dataset_info["schema"],
        version=dataset_info["version"],
        load_test=False,
    )

    target = dataset_info.get("target", TARGET)
    id_columns = dataset_info.get("id_columns", [])
    missing_columns = [
        col for col in feature_names + [target] + id_columns
        if col not in train.columns
    ]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required model/target/ID columns: "
            + ", ".join(missing_columns)
        )

    X = train.drop(columns=[target] + id_columns)
    y = train[target].astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(
            f"Target must contain only 0 and 1. Found: {sorted(y.unique())}"
        )
    if POSITIVE_CLASS not in y.unique():
        raise ValueError(
            f"Positive class {POSITIVE_CLASS} is absent from the target."
        )

    cv = StratifiedKFold(
        n_splits=int(cv_config["n_splits"]),
        shuffle=bool(cv_config["shuffle"]),
        random_state=cv_config.get("random_state"),
    )
    splits = list(cv.split(X, y))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_root / model_name / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_info['schema']}.{dataset_info['version']}")
    print(f"Rows: {len(train)} | Initial input features: {len(feature_names)}")
    print(f"CV: {cv_config['n_splits']} folds | seed={cv_config.get('random_state')}")
    print(f"Beta: {beta} | thresholds: {thresholds}")
    print(f"Minimum required AP improvement: {min_improvement:.8f}")
    print(f"Output: {output_dir}")

    all_candidate_summaries = []
    all_fold_records = []
    all_threshold_records = []
    accepted_path_threshold_records = []
    elimination_records = []
    current_features = feature_names.copy()

    # ---------------------------------------------------------
    # MLFLOW SETUP
    # ---------------------------------------------------------
    experiment_name = experiment_config["name"]
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"feature_ablation_{model_name}_{run_id}"):
        mlflow.log_param("task", "feature_ablation")
        mlflow.log_param("model", model_name)
        mlflow.log_param("data_version", dataset_info["version"])
        mlflow.log_param("dataset_schema", dataset_info["schema"])
        mlflow.log_param("target", target)
        mlflow.log_param("positive_class", POSITIVE_CLASS)
        mlflow.log_param("n_rows", int(len(train)))
        mlflow.log_param("n_initial_features", len(feature_names))
        mlflow.log_param(
            "initial_features",
            json.dumps(feature_names, ensure_ascii=False),
        )
        mlflow.log_param("n_splits", int(cv_config["n_splits"]))
        mlflow.log_param("shuffle", bool(cv_config["shuffle"]))
        mlflow.log_param("random_state", cv_config.get("random_state"))
        mlflow.log_param("beta", beta)
        mlflow.log_param("threshold_count", len(thresholds))
        mlflow.log_param("thresholds", json.dumps(thresholds))
        mlflow.log_param("min_improvement", min_improvement)
        mlflow.log_param("selection_metric", "mean_fold_average_precision")
        mlflow.log_param("model_params", json.dumps(params, default=str))
        mlflow.log_artifact(str(config_path), artifact_path="config")
        mlflow.log_artifact(str(manifest_path), artifact_path="dataset")

        # -----------------------------------------------------
        # BASELINE
        # -----------------------------------------------------
        baseline_summary, baseline_folds, baseline_thresholds = evaluate_features(
            X=X,
            y=y,
            selected_features=current_features,
            definition_class=definition_class,
            params=params,
            splits=splits,
            iteration=0,
            candidate_removed=None,
            thresholds=thresholds,
            beta=beta,
        )
        all_candidate_summaries.append({**baseline_summary, "is_current_set": True})
        all_fold_records.extend(baseline_folds)
        all_threshold_records.extend(baseline_thresholds)

        baseline_path_records = [
            {
                **row,
                "path_point": "baseline",
                "path_label": "Baseline",
            }
            for row in baseline_thresholds
        ]
        accepted_path_threshold_records.extend(baseline_path_records)

        current_ap = baseline_summary["ap_mean"]
        print(
            f"\nBaseline AP mean: {current_ap:.6f} "
            f"± {baseline_summary['ap_std']:.6f}"
        )

        # -----------------------------------------------------
        # BACKWARD SEQUENTIAL FEATURE ABLATION
        # -----------------------------------------------------
        iteration = 1
        while len(current_features) > 1:
            print(
                f"\nIteration {iteration}: "
                f"testing removal of {len(current_features)} features"
            )
            candidate_results = []
            candidate_thresholds_by_feature = {}

            for feature in current_features:
                candidate_features = [
                    name for name in current_features if name != feature
                ]
                summary, fold_records, threshold_records = evaluate_features(
                    X=X,
                    y=y,
                    selected_features=candidate_features,
                    definition_class=definition_class,
                    params=params,
                    splits=splits,
                    iteration=iteration,
                    candidate_removed=feature,
                    thresholds=thresholds,
                    beta=beta,
                )
                candidate_results.append(summary)
                candidate_thresholds_by_feature[feature] = threshold_records
                all_candidate_summaries.append({
                    **summary,
                    "is_current_set": False,
                })
                all_fold_records.extend(fold_records)
                all_threshold_records.extend(threshold_records)

            candidate_results.sort(key=lambda row: row["ap_mean"], reverse=True)
            best = candidate_results[0]
            improvement = best["ap_mean"] - current_ap

            print(
                f"Best removal: {best['candidate_removed']} | "
                f"AP={best['ap_mean']:.6f} "
                f"± {best['ap_std']:.6f} | "
                f"delta={improvement:+.6f}"
            )

            if improvement <= min_improvement:
                print(
                    "Stopping: no feature removal exceeded the "
                    "required improvement "
                    f"({min_improvement:.8f})."
                )
                break

            removed_feature = best["candidate_removed"]
            path_point = f"iteration_{iteration}"
            path_label = f"Remove {removed_feature}"

            elimination_records.append({
                "iteration": iteration,
                "removed_feature": removed_feature,
                "ap_before": current_ap,
                "ap_after": best["ap_mean"],
                "ap_improvement": improvement,
                "ap_after_std": best["ap_std"],
                "n_features_after": best["n_features"],
                "remaining_features": best["features"],
            })
            accepted_path_threshold_records.extend([
                {
                    **row,
                    "path_point": path_point,
                    "path_label": path_label,
                }
                for row in candidate_thresholds_by_feature[removed_feature]
            ])

            current_features.remove(removed_feature)
            current_ap = best["ap_mean"]
            iteration += 1

        # -----------------------------------------------------
        # FINAL FEATURE SET EVALUATION
        # -----------------------------------------------------
        final_summary, final_folds, final_thresholds = evaluate_features(
            X=X,
            y=y,
            selected_features=current_features,
            definition_class=definition_class,
            params=params,
            splits=splits,
            iteration=iteration,
            candidate_removed=None,
            thresholds=thresholds,
            beta=beta,
        )

        # -----------------------------------------------------
        # BUILD RESULT TABLES
        # -----------------------------------------------------
        candidate_summary_df = pd.DataFrame(all_candidate_summaries)
        candidate_fold_df = pd.DataFrame(all_fold_records)
        candidate_threshold_df = pd.DataFrame(all_threshold_records)
        elimination_df = pd.DataFrame(elimination_records)
        path_threshold_df = pd.DataFrame(accepted_path_threshold_records)

        path_summary_df = (
            path_threshold_df.groupby(
                ["path_point", "path_label", "threshold"],
                sort=False,
            )["fbeta"]
            .agg(["mean", "std"])
            .reset_index()
            .rename(columns={"mean": "fbeta_mean", "std": "fbeta_std"})
        )

        # -----------------------------------------------------
        # SAVE CSV ARTIFACTS
        # -----------------------------------------------------
        candidate_summary_path = output_dir / "candidate_summary.csv"
        candidate_fold_path = output_dir / "candidate_fold_metrics.csv"
        candidate_threshold_path = output_dir / "candidate_threshold_metrics.csv"
        elimination_path = output_dir / "elimination_path.csv"
        path_threshold_path = output_dir / "accepted_path_threshold_metrics.csv"
        path_summary_path = output_dir / "accepted_path_threshold_summary.csv"
        final_fold_path = output_dir / "final_feature_set_fold_metrics.csv"
        final_threshold_path = output_dir / "final_feature_set_threshold_metrics.csv"

        candidate_summary_df.to_csv(candidate_summary_path, index=False)
        candidate_fold_df.to_csv(candidate_fold_path, index=False)
        candidate_threshold_df.to_csv(candidate_threshold_path, index=False)
        elimination_df.to_csv(elimination_path, index=False)
        path_threshold_df.to_csv(path_threshold_path, index=False)
        path_summary_df.to_csv(path_summary_path, index=False)
        pd.DataFrame(final_folds).to_csv(final_fold_path, index=False)
        pd.DataFrame(final_thresholds).to_csv(final_threshold_path, index=False)

        # -----------------------------------------------------
        # PLOT
        # -----------------------------------------------------
        plot_path = output_dir / "fbeta_vs_threshold_accepted_path.png"
        plot_fbeta_ablation_path(
            path_summary_df=path_summary_df,
            beta=beta,
            output_path=plot_path,
        )

        # -----------------------------------------------------
        # METADATA
        # -----------------------------------------------------
        metadata = {
            "model": model_name,
            "model_params": params,
            "dataset_schema": dataset_info["schema"],
            "dataset_version": dataset_info["version"],
            "target": target,
            "positive_class": POSITIVE_CLASS,
            "n_rows": int(len(train)),
            "cv": {
                "n_splits": int(cv_config["n_splits"]),
                "shuffle": bool(cv_config["shuffle"]),
                "random_state": cv_config.get("random_state"),
            },
            "beta": beta,
            "thresholds": thresholds,
            "selection_metric": (
                "mean fold Average Precision (average_precision_score)"
            ),
            "min_improvement": min_improvement,
            "initial_features": feature_names,
            "selected_features": current_features,
            "n_initial_features": len(feature_names),
            "n_selected_features": len(current_features),
            "final_ap_mean": final_summary["ap_mean"],
            "final_ap_std": final_summary["ap_std"],
            "note": (
                "The selected CV score is used for feature selection "
                "and is therefore not an unbiased final performance "
                "estimate. Use nested CV or a separate validation set "
                "for final evaluation."
            ),
        }
        metadata_path = output_dir / "ablation_metadata.json"
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)

        # -----------------------------------------------------
        # MLFLOW METRICS AND ARTIFACTS
        # -----------------------------------------------------
        log_ap_metrics(model_name, candidate_summary_df)
        log_path_threshold_metrics(model_name, path_summary_df)

        mlflow.log_metric(f"{model_name}_final_ap_mean", final_summary["ap_mean"])
        mlflow.log_metric(f"{model_name}_final_ap_std", final_summary["ap_std"])
        mlflow.log_param("n_selected_features", len(current_features))
        mlflow.log_param(
            "selected_features",
            json.dumps(current_features, ensure_ascii=False),
        )

        for path in [
            candidate_summary_path,
            candidate_fold_path,
            candidate_threshold_path,
            elimination_path,
            path_threshold_path,
            path_summary_path,
            final_fold_path,
            final_threshold_path,
            metadata_path,
        ]:
            mlflow.log_artifact(str(path), artifact_path="tables")

        mlflow.log_artifact(str(plot_path), artifact_path="plots")

        # -----------------------------------------------------
        # FINAL CONSOLE SUMMARY
        # -----------------------------------------------------
        print("\nAblation completed.")
        print(f"Selected features ({len(current_features)}):")
        for feature in current_features:
            print(f"  - {feature}")
        print(
            f"Final AP mean: {final_summary['ap_mean']:.6f} "
            f"± {final_summary['ap_std']:.6f}"
        )
        print(f"Results saved to: {output_dir}")
        print(f"MLflow experiment: {experiment_name}")


# ---------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Backward sequential feature ablation using mean fold AP, "
            "with F-beta threshold curves and MLflow tracking."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Experiment YAML used to get CV settings, thresholds and model parameters.",
    )
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        required=True,
        help="Dataset manifest, e.g. src/configs/datasets/processed_v02.yaml.",
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_DEFINITIONS),
        required=True,
        help="Exactly one configured model to ablate in this run.",
    )
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.0,
        help="Minimum AP gain required to accept a removal. Default: any positive gain.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/feature_ablation"),
        help="Root directory for timestamped ablation outputs.",
    )
    args = parser.parse_args()

    if args.min_improvement < 0:
        parser.error("--min-improvement must be >= 0.")

    run_ablation(
        config_path=args.config.resolve(),
        manifest_path=args.dataset_manifest.resolve(),
        model_name=args.model,
        min_improvement=args.min_improvement,
        output_root=args.output_root.resolve(),
    )


if __name__ == "__main__":
    main()