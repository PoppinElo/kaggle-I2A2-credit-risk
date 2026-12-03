import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.etl import load_data_from_postgres
from src.models.definitions.logistic_regression_01 import LogisticRegressionModel01
from src.models.definitions.logistic_regression_02 import LogisticRegressionModel02
from src.tracking import build_dataset_metadata, log_dataset_metadata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET = "good_credit_risk"
DEFAULT_THRESHOLD = 0.50


# =============================================================
# CONFIGURATION
# =============================================================
def load_config(config_path: Path) -> dict:
    """Load experiment configuration from YAML."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def validate_config(config: dict) -> None:
    """Validate the main experiment configuration."""
    thresholds = config["experiment"]["thresholds"]["values"]
    if not thresholds:
        raise ValueError("At least one threshold is required.")
    if any(not 0 <= threshold <= 1 for threshold in thresholds):
        raise ValueError("Thresholds must be between 0 and 1.")
    if len(thresholds) != len(set(thresholds)):
        raise ValueError("Thresholds must be unique.")
    if thresholds != sorted(thresholds):
        raise ValueError("Thresholds must be sorted.")
    if not config["models"]:
        raise ValueError("At least one model must be configured.")
    if config["experiment"]["cv"]["n_splits"] < 2:
        raise ValueError("n_splits must be at least 2.")


# =============================================================
# MODEL FACTORY
# =============================================================
def get_model_definition_class(model_name: str):
    """Resolve a configured model name to its reusable model definition."""
    model_definitions = {
        "logistic_regression_01": LogisticRegressionModel01,
        "logistic_regression_01_balanced": LogisticRegressionModel01,
        "logistic_regression_02": LogisticRegressionModel02,
        "logistic_regression_02_balanced": LogisticRegressionModel02,
        "logistic_regression_02_balanced_selected": LogisticRegressionModel02,
        "logistic_regression_02_balanced_reduced": LogisticRegressionModel02,
    }
    if model_name not in model_definitions:
        raise ValueError(f"Model not implemented: {model_name}")
    return model_definitions[model_name]


def build_model(model_config: dict):
    """Build a model from its configuration."""
    definition_class = get_model_definition_class(model_config["name"])

    params = model_config.get("params", {}).copy()
    # `features` means transformed names; `selected_inputs` means raw columns.
    features = model_config.get("features")
    selected_inputs = model_config.get("selected_inputs")
    if features is not None and selected_inputs is not None:
        raise ValueError(
            f"Model {model_config['name']}: use either `features` or "
            "`selected_inputs`, not both."
        )
    if definition_class is not LogisticRegressionModel02 and (
        features is not None or selected_inputs is not None
    ):
        raise ValueError(
            "Feature/input selection is currently implemented for "
            "LogisticRegressionModel02 only."
        )
    if definition_class is LogisticRegressionModel02:
        model = definition_class(
            params=params, features=features, selected_inputs=selected_inputs
        )
    else:
        model = definition_class(params=params)

    inputs = getattr(model, "inputs", getattr(model, "available_features", []))
    print(f"Inputs originales: {inputs}")
    print(f"Cantidad de inputs: {len(inputs)}")
    print(f"Features transformadas solicitadas: {features if features is not None else 'no aplica'}")
    print(f"Inputs seleccionados: {selected_inputs if selected_inputs is not None else 'todos'}")
    return model.build()


def load_dataset_manifest(manifest_path: Path) -> dict:
    """Load and minimally validate the manifest for the selected dataset."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}. "
            "Create a manifest for the dataset version before running the experiment."
        )
    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = yaml.safe_load(file) or {}
    dataset_info = manifest.get("dataset", {})
    required = ["schema", "version", "target"]
    missing = [key for key in required if not dataset_info.get(key)]
    if missing:
        raise ValueError(
            f"Dataset manifest {manifest_path} is missing required keys: {missing}"
        )
    return manifest


# =============================================================
# METRICS
# =============================================================
def calculate_classification_metrics(
    y_true,
    y_pred,
    beta: float,
) -> dict:
    """Calculate threshold-dependent classification metrics."""
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    false_positive_rate = fp / (tn + fp) if (tn + fp) else np.nan
    false_negative_rate = fn / (fn + tp) if (fn + tp) else np.nan
    return {
        "fbeta": fbeta_score(
            y_true, y_pred, beta=beta, zero_division=0
        ),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "specificity": specificity,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def calculate_threshold_metrics(
    y_true,
    y_probability,
    thresholds: list,
    beta: float,
    fold: int,
) -> list:
    """Calculate classification metrics for every threshold."""
    results = []
    for threshold in thresholds:
        y_pred = (y_probability >= threshold).astype(int)
        metrics = calculate_classification_metrics(
            y_true,
            y_pred,
            beta,
        )
        results.append(
            {
                "fold": fold,
                "threshold": threshold,
                **metrics,
            }
        )
    return results


# =============================================================
# AGGREGATION
# =============================================================
def summarize_threshold_metrics(
    threshold_metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate mean and standard deviation across folds."""
    metrics = [
        "precision", "recall", "fbeta", "balanced_accuracy",
        "specificity", "false_positive_rate", "false_negative_rate",
    ]
    summary = (
        threshold_metrics_df
        .groupby("threshold")[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "threshold",
        *[f"{metric}_{stat}" for metric in metrics for stat in ("mean", "std")],
    ]
    return summary


# =============================================================
# PLOTS
# =============================================================
def plot_precision_recall_vs_threshold(
    summary_df: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot precision and recall together, with mean ± 1 std."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for metric in ["precision", "recall"]:
        mean = summary_df[f"{metric}_mean"]
        std = summary_df[f"{metric}_std"].fillna(0)
        lower = (mean - std).clip(0, 1)
        upper = (mean + std).clip(0, 1)
        ax.plot(
            summary_df["threshold"],
            mean,
            marker="o",
            linewidth=2,
            label=f"Mean {metric.capitalize()}",
        )
        ax.fill_between(
            summary_df["threshold"],
            lower,
            upper,
            alpha=0.15,
        )
    ax.axvline(
        DEFAULT_THRESHOLD,
        linestyle="--",
        linewidth=1,
        label="Default threshold = 0.50",
    )
    ax.set_title(f"Precision and Recall vs Threshold\n{model_name}")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Score")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_fbeta_vs_threshold(
    summary_df: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot mean F-beta and standard deviation across folds."""
    mean = summary_df["fbeta_mean"]
    std = summary_df["fbeta_std"].fillna(0)
    lower = (mean - std).clip(0, 1)
    upper = (mean + std).clip(0, 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        summary_df["threshold"],
        mean,
        marker="o",
        linewidth=2,
        label="Mean F-beta",
    )
    ax.fill_between(
        summary_df["threshold"],
        lower,
        upper,
        alpha=0.20,
        label="Mean ± 1 std",
    )
    ax.axvline(
        DEFAULT_THRESHOLD,
        linestyle="--",
        linewidth=1,
        label="Default threshold = 0.50",
    )
    ax.set_title(f"F-beta vs Threshold\n{model_name}")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("F-beta")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def summarize_probability_groups(
    oof_df: pd.DataFrame,
    grouping: str,
    n_quantiles: int = 10,
) -> pd.DataFrame:
    """
    Summarize marginal approval groups using OOF probabilities.
    Each group [lower, upper) contains observations that would be
    approved at the lower threshold but not at the upper threshold.
    """
    data = oof_df[["y_true", "y_probability"]].copy()
    data["bad_risk"] = 1 - data["y_true"].astype(int)
    if data.empty:
        raise ValueError("OOF predictions are empty.")
    if grouping == "fixed_bins":
        edges = np.linspace(0.0, 1.0, 11)
        labels = [
            f"{edges[i]:.2f}–{edges[i + 1]:.2f}"
            for i in range(len(edges) - 1)
        ]
        # Include a score of exactly 1.0 in the final interval.
        cut_edges = edges.copy()
        cut_edges[-1] = np.nextafter(cut_edges[-1], np.inf)
        data["probability_group"] = pd.cut(
            data["y_probability"],
            bins=cut_edges,
            labels=labels,
            right=False,
            include_lowest=True,
        )
    elif grouping == "quantiles":
        n_unique = data["y_probability"].nunique()
        if n_unique <= 1:
            data["probability_group"] = "Todos (scores iguales)"
        else:
            data["probability_group"] = pd.qcut(
                data["y_probability"],
                q=min(n_quantiles, len(data)),
                duplicates="drop",
            ).astype(str)
    else:
        raise ValueError(f"Unknown grouping: {grouping}")

    summary = (
        data.dropna(subset=["probability_group"])
        .groupby("probability_group", observed=True)
        .agg(
            approved_count=("y_true", "size"),
            bad_risk_rate=("bad_risk", "mean"),
            good_risk_rate=("y_true", "mean"),
            min_probability=("y_probability", "min"),
            max_probability=("y_probability", "max"),
        )
        .reset_index()
        .rename(columns={"probability_group": "probability_interval"})
    )
    if grouping == "fixed_bins":
        # Keep intervals in ascending probability order.
        summary["_sort"] = summary["min_probability"]
        summary = (
            summary.sort_values("_sort")
            .drop(columns="_sort")
            .reset_index(drop=True)
        )
    else:
        summary = summary.sort_values(
            "min_probability"
        ).reset_index(drop=True)
    return summary


def plot_bad_risk_and_counts(
    summary_df: pd.DataFrame,
    model_name: str,
    title: str,
    output_path: Path,
) -> None:
    """
    Overlay bad-risk rate and group counts using separate y-axes.
    """
    x = np.arange(len(summary_df))
    labels = summary_df["probability_interval"].astype(str)
    fig, ax_rate = plt.subplots(figsize=(11, 5))
    ax_count = ax_rate.twinx()

    # Red bars: observed proportion of bad-risk labels (class 0).
    ax_rate.bar(
        x,
        summary_df["bad_risk_rate"],
        width=0.72,
        color="indianred",
        alpha=0.75,
        label="Proportion of mal riesgo",
        zorder=2,
    )
    # Blue bars: number of observations in each marginal group.
    ax_count.bar(
        x,
        summary_df["approved_count"],
        width=0.42,
        color="steelblue",
        alpha=0.55,
        label="Cantidad de clientes",
        zorder=3,
    )
    ax_rate.set_title(f"{title}\n{model_name}")
    ax_rate.set_xlabel("Intervalo de probabilidad predicha")
    ax_rate.set_ylabel("Proporción de mal riesgo")
    ax_count.set_ylabel("Cantidad de clientes")
    ax_rate.set_ylim(0, 1)
    ax_rate.set_xticks(x)
    ax_rate.set_xticklabels(labels, rotation=45, ha="right")
    ax_rate.grid(axis="y", alpha=0.25, zorder=0)

    handles_rate, labels_rate = ax_rate.get_legend_handles_labels()
    handles_count, labels_count = ax_count.get_legend_handles_labels()
    ax_rate.legend(
        handles_rate + handles_count,
        labels_rate + labels_count,
        loc="upper right",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_model_plots(
    summary_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    model_name: str,
    output_dir: Path,
) -> tuple:
    """Generate the four requested plots and their group summaries."""
    precision_recall_path = (
        output_dir / "precision_recall_vs_threshold.png"
    )
    fbeta_path = output_dir / "fbeta_vs_threshold.png"
    bins_path = output_dir / "bad_risk_and_counts_by_bin.png"
    quantiles_path = output_dir / "bad_risk_and_counts_by_quantile.png"

    plot_precision_recall_vs_threshold(
        summary_df,
        model_name,
        precision_recall_path,
    )
    plot_fbeta_vs_threshold(
        summary_df,
        model_name,
        fbeta_path,
    )
    bins_summary = summarize_probability_groups(
        oof_df,
        grouping="fixed_bins",
    )
    quantiles_summary = summarize_probability_groups(
        oof_df,
        grouping="quantiles",
        n_quantiles=10,
    )
    plot_bad_risk_and_counts(
        bins_summary,
        model_name,
        "Mal riesgo y cantidad por intervalos de 0.10",
        bins_path,
    )
    plot_bad_risk_and_counts(
        quantiles_summary,
        model_name,
        "Mal riesgo y cantidad por cuantiles",
        quantiles_path,
    )
    plot_paths = [
        precision_recall_path,
        fbeta_path,
        bins_path,
        quantiles_path,
    ]
    return plot_paths, bins_summary, quantiles_summary


# =============================================================
# MLFLOW
# =============================================================
def log_fold_metrics(
    model_name: str,
    fold_metrics_df: pd.DataFrame,
) -> None:
    """Log fold-level metrics and their aggregate statistics."""
    metric_columns = [
        "roc_auc", "average_precision", "brier_score",
        "precision", "recall", "fbeta", "balanced_accuracy",
        "specificity", "false_positive_rate", "false_negative_rate",
    ]
    for metric in metric_columns:
        values = fold_metrics_df[metric]
        mlflow.log_metric(
            f"{model_name}_{metric}_mean",
            values.mean(),
        )
        mlflow.log_metric(
            f"{model_name}_{metric}_std",
            values.std(),
        )
    for _, row in fold_metrics_df.iterrows():
        fold = int(row["fold"])
        for metric in metric_columns:
            mlflow.log_metric(
                f"{model_name}_fold_{fold}_{metric}",
                row[metric],
            )


def log_threshold_metrics(
    model_name: str,
    summary_df: pd.DataFrame,
) -> None:
    """Log mean and standard deviation for each threshold."""
    metrics = [
        "precision", "recall", "fbeta", "balanced_accuracy",
        "specificity", "false_positive_rate", "false_negative_rate",
    ]
    for _, row in summary_df.iterrows():
        step = int(round(row["threshold"] * 100))
        for metric in metrics:
            mlflow.log_metric(
                f"{model_name}_{metric}_mean_by_threshold",
                row[f"{metric}_mean"],
                step=step,
            )
            mlflow.log_metric(
                f"{model_name}_{metric}_std_by_threshold",
                row[f"{metric}_std"],
                step=step,
            )


# =============================================================
# CROSS-VALIDATION
# =============================================================
def run_cross_validation(
    config: dict,
    config_path: Path,
    dataset_manifest_path: Path,
) -> None:
    """Run cross-validation for all configured models."""
    # ---------------------------------------------------------
    # 1. Load data
    # ---------------------------------------------------------
    dataset_manifest = load_dataset_manifest(dataset_manifest_path)
    dataset_info = dataset_manifest["dataset"]
    dataset_schema = dataset_info["schema"]
    dataset_version = dataset_info["version"]
    target = dataset_info["target"]
    id_columns = dataset_info.get("id_columns", [])

    train = load_data_from_postgres(
        schema=dataset_schema,
        version=dataset_version,
        load_test=False,
    )
    dataset_metadata = build_dataset_metadata(train, dataset_manifest)
    excluded_columns = id_columns + [target]
    X = train.drop(columns=excluded_columns)
    y = train[target]
    print(f"Data shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")

    # ---------------------------------------------------------
    # 2. Read experiment configuration
    # ---------------------------------------------------------
    experiment_config = config["experiment"]
    cv_config = experiment_config["cv"]
    beta = experiment_config["scoring"]["beta"]
    thresholds = experiment_config["thresholds"]["values"]
    cv = StratifiedKFold(
        n_splits=cv_config["n_splits"],
        shuffle=cv_config["shuffle"],
        random_state=cv_config["random_state"],
    )

    # Precompute folds so every model uses identical splits.
    splits = list(cv.split(X, y))

    # ---------------------------------------------------------
    # 3. Configure MLflow
    # ---------------------------------------------------------
    experiment_name = experiment_config["name"]
    mlflow.set_tracking_uri(
        f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    )
    mlflow.set_experiment(experiment_name)
    output_root = (
        PROJECT_ROOT / "outputs" / "cross_validation"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 4. Start a single MLflow Run
    # ---------------------------------------------------------
    with mlflow.start_run(run_name="cross_validation"):
        mlflow.log_param("task", "cross_validation")
        mlflow.log_param("data_version", dataset_metadata["dataset_version"])
        log_dataset_metadata(dataset_metadata)
        mlflow.log_artifact(str(dataset_manifest_path), artifact_path="dataset")
        mlflow.log_param("n_splits", cv_config["n_splits"])
        mlflow.log_param("beta", beta)
        mlflow.log_param(
            "random_state",
            cv_config["random_state"],
        )
        mlflow.log_param("threshold_count", len(thresholds))
        mlflow.log_param(
            "models",
            ",".join(
                model_config["name"]
                for model_config in config["models"]
            ),
        )
        mlflow.log_artifact(str(config_path))

        # -----------------------------------------------------
        # 5. Evaluate every model
        # -----------------------------------------------------
        comparison_rows = []
        for model_config in config["models"]:
            model_name = model_config["name"]
            model_params = model_config.get("params", {}).copy()
            features = model_config.get("features")
            selected_inputs = model_config.get("selected_inputs")
            if features is not None and selected_inputs is not None:
                raise ValueError(
                    f"Model '{model_name}' cannot define both 'features' and "
                    "'selected_inputs'. Choose exactly one selection mode."
                )
            print("\n" + "=" * 65)
            print(f"MODEL: {model_name}")
            print("=" * 65)

            # Log model parameters with model-specific names.
            for param_name, param_value in model_params.items():
                mlflow.log_param(
                    f"{model_name}_{param_name}",
                    param_value,
                )
            if features is not None:
                mlflow.log_param(f"{model_name}_selection_mode", "transformed_features")
                mlflow.log_param(f"{model_name}_n_configured_features", len(features))
                mlflow.log_param(
                    f"{model_name}_configured_features",
                    json.dumps(features, ensure_ascii=False),
                )
            elif selected_inputs is not None:
                mlflow.log_param(f"{model_name}_selection_mode", "original_inputs")
                mlflow.log_param(f"{model_name}_n_selected_inputs", len(selected_inputs))
                mlflow.log_param(
                    f"{model_name}_selected_inputs",
                    json.dumps(selected_inputs, ensure_ascii=False),
                )
            else:
                mlflow.log_param(f"{model_name}_selection_mode", "all_transformed_features")

            model_output_dir = output_root / model_name
            model_output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            definition_class = get_model_definition_class(model_name)
            model_template = build_model(model_config)
            if definition_class is LogisticRegressionModel02:
                model_definition = definition_class(
                    params=model_params, features=features,
                    selected_inputs=selected_inputs,
                )
            else:
                model_definition = definition_class(params=model_params)
            model_inputs = getattr(
                model_definition, "inputs",
                getattr(model_definition, "available_features", []),
            )
            missing_model_inputs = [name for name in model_inputs if name not in X.columns]
            if missing_model_inputs:
                raise ValueError(
                    f"Dataset is missing inputs for {model_name}: {missing_model_inputs}"
                )
            model_metadata = {
                "model_name": model_name,
                "definition_class": definition_class.__name__,
                "inputs": model_inputs,
                "n_model_input_features": len(model_inputs),
                "unused_dataset_features": sorted(set(X.columns) - set(model_inputs)),
                "configured_model_features": features,
                "configured_selected_inputs": selected_inputs,
                "selection_mode": (
                    "transformed_features" if features is not None
                    else "original_inputs" if selected_inputs is not None
                    else "all_transformed_features"
                ),
            }
            mlflow.log_metric(f"{model_name}_n_inputs", len(model_inputs))
            transformed_features_by_fold = []
            selected_features_by_fold = []

            fold_metrics = []
            threshold_metrics = []
            comparison_row = {
                "model": model_name,
                "model_definition": model_metadata["definition_class"],
                "n_model_input_features": len(model_inputs),
                "n_model_features": None,
                "n_unused_dataset_features": len(model_metadata["unused_dataset_features"]),
            }
            oof_probabilities = np.full(len(y), np.nan)
            oof_folds = np.full(len(y), -1)

            # -------------------------------------------------
            # 6. Cross-validation folds
            # -------------------------------------------------
            for fold, (train_idx, valid_idx) in enumerate(
                splits,
                start=1,
            ):
                X_train = X.iloc[train_idx]
                X_valid = X.iloc[valid_idx]
                y_train = y.iloc[train_idx]
                y_valid = y.iloc[valid_idx]

                model = build_model(model_config)
                model.fit(X_train, y_train)
                transformed_feature_names = (
                    model.named_steps["preprocessor"].get_feature_names_out().tolist()
                    if "preprocessor" in model.named_steps
                    else []
                )
                if "feature_selector" in model.named_steps:
                    selected_feature_names = model.named_steps["feature_selector"].get_feature_names_out()
                else:
                    selected_feature_names = transformed_feature_names
                transformed_features_by_fold.append(
                    {
                        "fold": fold,
                        "n_transformed_features": len(transformed_feature_names),
                        "transformed_features": transformed_feature_names,
                    }
                )
                feature_input_mapping = (
                    LogisticRegressionModel02.get_feature_input_mapping(
                        model.named_steps["preprocessor"]
                    )
                    if isinstance(model_definition, LogisticRegressionModel02)
                    else {}
                )
                selected_features_by_fold.append(
                    {
                        "fold": fold,
                        "n_model_features": len(selected_feature_names),
                        "model_features": selected_feature_names,
                        "model_feature_to_input": {
                            name: feature_input_mapping.get(name)
                            for name in selected_feature_names
                        },
                    }
                )
                y_probability = model.predict_proba(
                    X_valid
                )[:, 1]
                oof_probabilities[valid_idx] = y_probability
                oof_folds[valid_idx] = fold

                # ---------------------------------------------
                # Threshold-independent metrics
                # ---------------------------------------------
                roc_auc = roc_auc_score(
                    y_valid,
                    y_probability,
                )
                average_precision = average_precision_score(
                    y_valid,
                    y_probability,
                )

                # ---------------------------------------------
                # Metrics at default threshold
                # ---------------------------------------------
                y_pred_default = (
                    y_probability >= DEFAULT_THRESHOLD
                ).astype(int)
                default_metrics = calculate_classification_metrics(
                    y_valid,
                    y_pred_default,
                    beta,
                )
                fold_metrics.append(
                    {
                        "fold": fold,
                        "roc_auc": roc_auc,
                        "average_precision": average_precision,
                        "brier_score": brier_score_loss(y_valid, y_probability),
                        **default_metrics,
                    }
                )

                # ---------------------------------------------
                # Metrics across all thresholds
                # ---------------------------------------------
                fold_threshold_metrics = calculate_threshold_metrics(
                    y_true=y_valid,
                    y_probability=y_probability,
                    thresholds=thresholds,
                    beta=beta,
                    fold=fold,
                )
                threshold_metrics.extend(fold_threshold_metrics)
                print(
                    f"\nFold {fold} | "
                    f"ROC-AUC: {roc_auc:.4f} | "
                    f"AP: {average_precision:.4f} | "
                    f"F0.5@0.50: {default_metrics['fbeta']:.4f} | "
                    f"Precision@0.50: {default_metrics['precision']:.4f} | "
                    f"Recall@0.50: {default_metrics['recall']:.4f}"
                )

            # -------------------------------------------------
            # 7. Build result DataFrames
            # -------------------------------------------------
            if transformed_features_by_fold:
                model_feature_counts = [
                    row["n_model_features"] for row in selected_features_by_fold
                ]
                comparison_row["n_model_features"] = float(np.mean(model_feature_counts))
                mlflow.log_metric(
                    f"{model_name}_n_transformed_features_mean",
                    float(np.mean([row["n_transformed_features"] for row in transformed_features_by_fold])),
                )
                mlflow.log_metric(
                    f"{model_name}_n_model_features_mean",
                    float(np.mean([row["n_model_features"] for row in selected_features_by_fold])),
                )
            feature_metadata_path = model_output_dir / "feature_metadata.json"
            with feature_metadata_path.open("w", encoding="utf-8") as file:
                json.dump(
                    {
                        **model_metadata,
                        "n_inputs": len(model_inputs),
                        "folds": [
                            {**transformed, **selected}
                            for transformed, selected in zip(
                                transformed_features_by_fold, selected_features_by_fold
                            )
                        ],
                    },
                    file, indent=2, ensure_ascii=False,
                )
            mlflow.log_artifact(str(feature_metadata_path), artifact_path=f"{model_name}/metadata")

            fold_metrics_df = pd.DataFrame(fold_metrics)
            threshold_metrics_df = pd.DataFrame(threshold_metrics)
            threshold_summary_df = summarize_threshold_metrics(
                threshold_metrics_df
            )

            # -------------------------------------------------
            # 8. Aggregate fold metrics
            # -------------------------------------------------
            print("\nFold metrics:")
            print(fold_metrics_df.to_string(index=False))
            metric_columns = [
                "roc_auc", "average_precision", "brier_score",
                "precision", "recall", "fbeta", "balanced_accuracy",
                "specificity", "false_positive_rate", "false_negative_rate",
            ]
            print("\nMean and standard deviation across folds:")
            print(fold_metrics_df[metric_columns].agg(["mean", "std"]))
            log_fold_metrics(
                model_name,
                fold_metrics_df,
            )

            # -------------------------------------------------
            # 9. Global OOF metrics
            # -------------------------------------------------
            if np.isnan(oof_probabilities).any():
                raise RuntimeError(
                    "Some observations have no OOF prediction."
                )
            if (oof_folds < 1).any():
                raise RuntimeError(
                    "Some observations have no fold assignment."
                )
            oof_predictions = (
                oof_probabilities >= DEFAULT_THRESHOLD
            ).astype(int)
            oof_metrics = calculate_classification_metrics(
                y,
                oof_predictions,
                beta,
            )
            oof_roc_auc = roc_auc_score(
                y,
                oof_probabilities,
            )
            oof_average_precision = average_precision_score(
                y,
                oof_probabilities,
            )
            oof_brier_score = brier_score_loss(y, oof_probabilities)

            mlflow.log_metric(
                f"{model_name}_oof_roc_auc",
                oof_roc_auc,
            )
            mlflow.log_metric(
                f"{model_name}_oof_average_precision",
                oof_average_precision,
            )
            mlflow.log_metric(
                f"{model_name}_oof_brier_score",
                oof_brier_score,
            )
            for metric_name, value in oof_metrics.items():
                if pd.notna(value):
                    mlflow.log_metric(
                        f"{model_name}_oof_{metric_name}",
                        value,
                    )

            comparison_row.update({
                "oof_roc_auc": oof_roc_auc,
                "oof_average_precision": oof_average_precision,
                "oof_brier_score": oof_brier_score,
                **{f"oof_{name}": value for name, value in oof_metrics.items()},
            })
            for metric_name in metric_columns:
                comparison_row[f"cv_{metric_name}_mean"] = fold_metrics_df[metric_name].mean()
                comparison_row[f"cv_{metric_name}_std"] = fold_metrics_df[metric_name].std()

            print("\nGlobal OOF metrics:")
            print(f"ROC-AUC: {oof_roc_auc:.4f}")
            print(f"Average Precision: {oof_average_precision:.4f}")
            print(f"Brier Score: {oof_brier_score:.4f}")
            for metric_name, value in oof_metrics.items():
                print(f"{metric_name}: {value}")

            # -------------------------------------------------
            # 10. Aggregate threshold metrics
            # -------------------------------------------------
            print("\nThreshold summary:")
            print(threshold_summary_df.to_string(index=False))
            log_threshold_metrics(
                model_name,
                threshold_summary_df,
            )

            # -------------------------------------------------
            # 11. Save CSV files
            # -------------------------------------------------
            fold_metrics_path = (
                model_output_dir / "fold_metrics.csv"
            )
            threshold_metrics_path = (
                model_output_dir / "threshold_metrics.csv"
            )
            threshold_summary_path = (
                model_output_dir / "threshold_summary.csv"
            )
            oof_path = (
                model_output_dir / "oof_predictions.csv"
            )
            fold_metrics_df.to_csv(
                fold_metrics_path,
                index=False,
            )
            threshold_metrics_df.to_csv(
                threshold_metrics_path,
                index=False,
            )
            threshold_summary_df.to_csv(
                threshold_summary_path,
                index=False,
            )
            oof_df = pd.DataFrame(
                {
                    "y_true": y.to_numpy(),
                    "y_pred": oof_predictions,
                    "y_probability": oof_probabilities,
                    "fold": oof_folds,
                }
            )
            oof_df.to_csv(oof_path, index=False)

            # -------------------------------------------------
            # 12. Generate four plots and group summary tables
            # -------------------------------------------------
            (
                plot_paths,
                bins_summary_df,
                quantiles_summary_df,
            ) = generate_model_plots(
                summary_df=threshold_summary_df,
                oof_df=oof_df,
                model_name=model_name,
                output_dir=model_output_dir,
            )
            bins_summary_path = (
                model_output_dir / "approved_distribution_by_bin.csv"
            )
            quantiles_summary_path = (
                model_output_dir / "approved_distribution_by_quantile.csv"
            )
            bins_summary_df.to_csv(
                bins_summary_path,
                index=False,
            )
            quantiles_summary_df.to_csv(
                quantiles_summary_path,
                index=False,
            )

            # -------------------------------------------------
            # 13. Log artifacts in MLflow
            # -------------------------------------------------
            for path in [
                fold_metrics_path,
                threshold_metrics_path,
                threshold_summary_path,
                bins_summary_path,
                quantiles_summary_path,
            ]:
                mlflow.log_artifact(
                    str(path),
                    artifact_path=f"{model_name}/tables",
                )
            mlflow.log_artifact(
                str(oof_path),
                artifact_path=f"{model_name}/predictions",
            )
            for path in plot_paths:
                mlflow.log_artifact(
                    str(path),
                    artifact_path=f"{model_name}/plots",
                )
            print(f"\nArtifacts saved in: {model_output_dir}")
            comparison_rows.append(comparison_row)

        comparison_df = pd.DataFrame(comparison_rows)
        comparison_path = output_root / "model_comparison.csv"
        comparison_df.to_csv(comparison_path, index=False)
        mlflow.log_artifact(str(comparison_path), artifact_path="comparison")
        print("\nModel comparison:")
        print(comparison_df.to_string(index=False))

    print("\n" + "=" * 65)
    print("CROSS-VALIDATION COMPLETED")
    print(f"MLflow experiment: {experiment_name}")
    print("=" * 65)


# =============================================================
# ENTRY POINT
# =============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Run model cross-validation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML configuration.",
    )
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        default=Path("configs/datasets/processed_v00.yaml"),
        help=(
            "Dataset-version manifest. Select a different manifest when using "
            "a new processed dataset version, e.g. processed_v01.yaml."
        ),
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    manifest_path = args.dataset_manifest.resolve()
    config = load_config(config_path)
    validate_config(config)
    run_cross_validation(
        config=config,
        config_path=config_path,
        dataset_manifest_path=manifest_path,
    )


if __name__ == "__main__":
    main()