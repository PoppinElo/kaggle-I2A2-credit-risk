"""Backward sequential ablation over transformed model features.

Modes:
- individual: remove one transformed feature per candidate;
- group: remove together all transformed features generated from one input.

The selector is fitted inside each CV fold, after that fold's preprocessor.
"""

import argparse
import json
import re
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
from src.models.definitions.logistic_regression_02 import LogisticRegressionModel02

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POSITIVE_CLASS = 1
MODEL_DEFINITIONS = {
    "logistic_regression_02": LogisticRegressionModel02,
    "logistic_regression_02_balanced": LogisticRegressionModel02,
    "logistic_regression_02_balanced_selected": LogisticRegressionModel02,
}


def sanitize_metric_name(name: str) -> str:
    """Convert a string into a valid MLflow metric name."""
    name = str(name).strip()

    # Replace invalid characters with underscores.
    name = re.sub(r"[^a-zA-Z0-9_\-./ :]", "_", name)

    # Collapse consecutive underscores.
    name = re.sub(r"_+", "_", name)

    return name.strip("_")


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
    if any(not 0 <= float(value) <= 1 for value in thresholds):
        raise ValueError("Thresholds must be between 0 and 1.")
    if len(thresholds) != len(set(thresholds)):
        raise ValueError("Thresholds must be unique.")
    if thresholds != sorted(thresholds):
        raise ValueError("Thresholds must be sorted.")


def build_model(
    params: dict,
    features: list[str] | None = None,
    selected_inputs: list[str] | None = None,
):
    return LogisticRegressionModel02(
        params=params, features=features, selected_inputs=selected_inputs
    ).build()


def discover_common_feature_schema(
    X: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    params: dict,
) -> tuple[list[str], dict[str, str], list[dict]]:
    """Fit preprocessing per fold and obtain a stable common feature universe."""
    fold_schemas = []
    for fold_number, (train_idx, _) in enumerate(splits, start=1):
        preprocessor = LogisticRegressionModel02(params=params).build_preprocessor()
        preprocessor.fit(X.iloc[train_idx])
        names = preprocessor.get_feature_names_out().tolist()
        mapping = LogisticRegressionModel02.get_feature_input_mapping(preprocessor)
        fold_schemas.append({"fold": fold_number, "names": names, "mapping": mapping})

    common = set(fold_schemas[0]["names"])
    for schema in fold_schemas[1:]:
        common.intersection_update(schema["names"])
    ordered_common = [name for name in fold_schemas[0]["names"] if name in common]
    mapping = {
        feature: fold_schemas[0]["mapping"][feature]
        for feature in ordered_common
    }
    if not ordered_common:
        raise ValueError("No transformed features are shared by all CV folds.")
    return ordered_common, mapping, [
        {"fold": row["fold"], "n_transformed_features": len(row["names"]),
         "transformed_features": row["names"]}
        for row in fold_schemas
    ]


def get_positive_class_probabilities(model, X: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(X)
    indices = np.flatnonzero(model.classes_ == POSITIVE_CLASS)
    if len(indices) != 1:
        raise ValueError(f"Positive class {POSITIVE_CLASS} not found in {model.classes_}.")
    return probabilities[:, indices[0]]


def evaluate_feature_set(
    X: pd.DataFrame,
    y: pd.Series,
    selected_features: list[str],
    params: dict,
    splits: list[tuple[np.ndarray, np.ndarray]],
    iteration: int,
    candidate_removed: str | None,
    thresholds: list[float],
    beta: float,
    mode: str,
) -> tuple[dict, list[dict], list[dict]]:
    fold_records, threshold_records = [], []
    for fold_number, (train_idx, valid_idx) in enumerate(splits, start=1):
        model = build_model(params=params, features=selected_features)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probabilities = get_positive_class_probabilities(model, X.iloc[valid_idx])
        y_valid = y.iloc[valid_idx]
        ap = average_precision_score(y_valid, probabilities)
        fold_records.append({
            "iteration": iteration, "candidate_removed": candidate_removed or "",
            "fold": fold_number, "average_precision": float(ap),
            "n_features": len(selected_features), "features": json.dumps(selected_features, ensure_ascii=False),
            "ablation_mode": mode,
        })
        for threshold in thresholds:
            score = fbeta_score(
                y_valid, (probabilities >= threshold).astype(int),
                beta=beta, zero_division=0,
            )
            threshold_records.append({
                "iteration": iteration, "candidate_removed": candidate_removed or "",
                "fold": fold_number, "threshold": float(threshold),
                "fbeta": float(score), "beta": beta,
                "n_features": len(selected_features),
                "features": json.dumps(selected_features, ensure_ascii=False),
                "ablation_mode": mode,
            })

    values = np.array([row["average_precision"] for row in fold_records])
    summary = {
        "iteration": iteration, "candidate_removed": candidate_removed or "",
        "n_features": len(selected_features), "ap_mean": float(values.mean()),
        "ap_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "features": json.dumps(selected_features, ensure_ascii=False),
        "ablation_mode": mode,
    }
    return summary, fold_records, threshold_records


def plot_ablation_path(path_summary: pd.DataFrame, beta: float, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, group in path_summary.groupby("path_label", sort=False):
        group = group.sort_values("threshold")
        mean, std = group["fbeta_mean"], group["fbeta_std"].fillna(0)
        ax.plot(group["threshold"], mean, marker="o", linewidth=2, label=label)
        ax.fill_between(group["threshold"], (mean - std).clip(0, 1), (mean + std).clip(0, 1), alpha=0.12)
    ax.axvline(0.5, linestyle="--", linewidth=1, label="Threshold = 0.50")
    ax.set(title=f"F{beta:g} vs Threshold — Accepted Ablation Path", xlabel="Classification threshold", ylabel=f"F{beta:g}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_ablation(
    config_path: Path,
    manifest_path: Path,
    model_name: str,
    min_improvement: float,
    output_root: Path,
    mode: str,
) -> None:
    config, manifest = read_yaml(config_path), load_manifest(manifest_path)
    dataset_info = manifest["dataset"]
    if model_name not in MODEL_DEFINITIONS:
        raise ValueError(f"Unsupported model '{model_name}'. This refactor currently supports LogisticRegressionModel02.")
    model_config = next((item for item in config.get("models", []) if item.get("name") == model_name), None)
    if model_config is None:
        raise ValueError(f"Model '{model_name}' is not configured in {config_path}.")

    experiment = config["experiment"]
    cv_config = experiment["cv"]
    beta = float(experiment["scoring"]["beta"])
    thresholds = [float(value) for value in experiment["thresholds"]["values"]]
    validate_thresholds(thresholds)
    params = model_config.get("params", {}).copy()
    target = dataset_info["target"]
    id_columns = dataset_info.get("id_columns", [])

    train = load_data_from_postgres(schema=dataset_info["schema"], version=dataset_info["version"], load_test=False)
    definition = LogisticRegressionModel02(params=params)
    missing = [column for column in definition.inputs + [target] + id_columns if column not in train.columns]
    if missing:
        raise ValueError(f"Dataset is missing required input/target/ID columns: {missing}")
    X = train.drop(columns=[target] + id_columns)
    y = train[target].astype(int)
    if not set(y.unique()).issubset({0, 1}) or POSITIVE_CLASS not in y.unique():
        raise ValueError(f"Target must contain classes 0 and 1; found {sorted(y.unique())}.")

    cv = StratifiedKFold(
        n_splits=int(cv_config["n_splits"]), shuffle=bool(cv_config["shuffle"]),
        random_state=cv_config.get("random_state"),
    )
    splits = list(cv.split(X, y))
    all_transformed, input_mapping, fold_schema_metadata = discover_common_feature_schema(X, splits, params)
    configured_features = model_config.get("features")
    configured_selected_inputs = model_config.get("selected_inputs")
    if configured_features is not None and configured_selected_inputs is not None:
        raise ValueError(
            "Use either `features` or `selected_inputs` in the model YAML, not both."
        )

    if configured_features is not None:
        unknown = [name for name in configured_features if name not in all_transformed]
        if unknown:
            raise ValueError(
                "YAML `features` must contain transformed feature names present "
                f"in every CV fold. Unknown/non-common names: {unknown}"
            )
        initial_features = list(configured_features)
    elif configured_selected_inputs is not None:
        unknown_inputs = [
            name for name in configured_selected_inputs
            if name not in definition.inputs
        ]
        if unknown_inputs:
            raise ValueError(
                f"Unknown original inputs in `selected_inputs`: {unknown_inputs}"
            )
        selected_input_set = set(configured_selected_inputs)
        initial_features = [
            feature for feature in all_transformed
            if input_mapping[feature] in selected_input_set
        ]
        missing_inputs = [
            name for name in configured_selected_inputs
            if not any(input_mapping[feature] == name for feature in initial_features)
        ]
        if missing_inputs:
            raise ValueError(
                "These selected inputs generated no transformed features common "
                f"to all folds: {missing_inputs}"
            )
    else:
        initial_features = all_transformed.copy()
    if not initial_features:
        raise ValueError("No transformed features available for ablation.")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_root / model_name / f"{run_id}_{mode}"
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Model: {model_name} | Ablation mode: {mode}")
    print(f"Inputs: {len(definition.inputs)} | Common transformed features: {len(all_transformed)}")
    print(f"Initial features used for ablation: {len(initial_features)}")
    print(
        "Starting selection: "
        + (
            f"selected_inputs={configured_selected_inputs}"
            if configured_selected_inputs is not None
            else f"features={configured_features}"
            if configured_features is not None
            else "all transformed features"
        )
    )
    print(f"CV: {cv_config['n_splits']} folds | beta={beta} | thresholds={thresholds}")

    all_summaries, all_folds, all_thresholds = [], [], []
    accepted_path_thresholds, elimination_records = [], []
    current_features = initial_features.copy()
    experiment_name = experiment["name"]
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"feature_ablation_{model_name}_{mode}_{run_id}"):
        for key, value in {
            "task": "feature_ablation", "model": model_name, "ablation_mode": mode,
            "data_version": dataset_info["version"], "dataset_schema": dataset_info["schema"],
            "target": target, "positive_class": POSITIVE_CLASS, "n_rows": len(train),
            "n_inputs": len(definition.inputs), "n_transformed_features_common": len(all_transformed),
            "n_initial_model_features": len(initial_features),
            "selection_mode": (
                "original_inputs" if configured_selected_inputs is not None
                else "transformed_features" if configured_features is not None
                else "all_transformed_features"
            ),
            "n_selected_inputs": (
                len(configured_selected_inputs)
                if configured_selected_inputs is not None else 0
            ),
            "selected_inputs": json.dumps(
                configured_selected_inputs or [], ensure_ascii=False
            ),
            "n_configured_transformed_features": (
                len(configured_features) if configured_features is not None else 0
            ),
            "n_splits": int(cv_config["n_splits"]),
            "shuffle": bool(cv_config["shuffle"]), "random_state": cv_config.get("random_state"),
            "beta": beta, "thresholds": json.dumps(thresholds),
            "min_improvement": min_improvement, "selection_metric": "mean_fold_average_precision",
            "model_params": json.dumps(params, default=str),
        }.items():
            mlflow.log_param(key, value)
        mlflow.log_artifact(str(config_path), artifact_path="config")
        mlflow.log_artifact(str(manifest_path), artifact_path="dataset")

        baseline, folds, threshold_rows = evaluate_feature_set(
            X, y, current_features, params, splits, 0, None, thresholds, beta, mode
        )
        all_summaries.append({**baseline, "is_current_set": True})
        all_folds.extend(folds)
        all_thresholds.extend(threshold_rows)
        accepted_path_thresholds.extend([{**row, "path_point": "baseline", "path_label": "Baseline"} for row in threshold_rows])
        current_ap = baseline["ap_mean"]
        print(f"Baseline AP: {current_ap:.6f} ± {baseline['ap_std']:.6f}")

        iteration = 1
        while True:
            if mode == "individual":
                candidates = {feature: [feature] for feature in current_features}
            else:
                candidates = {}
                for feature in current_features:
                    input_name = input_mapping[feature]
                    candidates.setdefault(input_name, [])
                    candidates[input_name].append(feature)
            if len(candidates) <= 1:
                break

            candidate_results = []
            candidate_thresholds = {}
            print(f"\nIteration {iteration}: testing removal of {len(candidates)} {mode} candidates")
            for candidate_name, features_to_remove in candidates.items():
                candidate_features = [name for name in current_features if name not in set(features_to_remove)]
                summary, fold_rows, threshold_rows = evaluate_feature_set(
                    X, y, candidate_features, params, splits, iteration,
                    candidate_name, thresholds, beta, mode,
                )
                candidate_results.append(summary)
                candidate_thresholds[candidate_name] = threshold_rows
                all_summaries.append({**summary, "is_current_set": False})
                all_folds.extend(fold_rows)
                all_thresholds.extend(threshold_rows)

            candidate_results.sort(key=lambda row: row["ap_mean"], reverse=True)
            best = candidate_results[0]
            improvement = best["ap_mean"] - current_ap
            print(f"Best removal: {best['candidate_removed']} | AP={best['ap_mean']:.6f} | delta={improvement:+.6f}")
            if improvement <= min_improvement:
                print(f"Stopping: no removal exceeded minimum AP improvement ({min_improvement:.8f}).")
                break

            removed = best["candidate_removed"]
            removed_features = candidates[removed]
            current_features = [name for name in current_features if name not in set(removed_features)]
            elimination_records.append({
                "iteration": iteration, "ablation_mode": mode,
                "removed_candidate": removed,
                "removed_features": json.dumps(removed_features, ensure_ascii=False),
                "ap_before": current_ap, "ap_after": best["ap_mean"],
                "ap_improvement": improvement, "ap_after_std": best["ap_std"],
                "n_features_after": len(current_features),
                "remaining_features": json.dumps(current_features, ensure_ascii=False),
            })
            accepted_path_thresholds.extend([
                {**row, "path_point": f"iteration_{iteration}", "path_label": f"Remove {removed}"}
                for row in candidate_thresholds[removed]
            ])
            current_ap = best["ap_mean"]
            iteration += 1

        final_summary, final_folds, final_thresholds = evaluate_feature_set(
            X, y, current_features, params, splits, iteration, None, thresholds, beta, mode
        )
        summaries_df = pd.DataFrame(all_summaries)
        folds_df = pd.DataFrame(all_folds)
        thresholds_df = pd.DataFrame(all_thresholds)
        elimination_df = pd.DataFrame(elimination_records)
        path_threshold_df = pd.DataFrame(accepted_path_thresholds)
        path_summary_df = (
            path_threshold_df.groupby(["path_point", "path_label", "threshold"], sort=False)["fbeta"]
            .agg(["mean", "std"]).reset_index()
            .rename(columns={"mean": "fbeta_mean", "std": "fbeta_std"})
        )

        outputs = {
            "candidate_summary.csv": summaries_df,
            "candidate_fold_metrics.csv": folds_df,
            "candidate_threshold_metrics.csv": thresholds_df,
            "elimination_path.csv": elimination_df,
            "accepted_path_threshold_metrics.csv": path_threshold_df,
            "accepted_path_threshold_summary.csv": path_summary_df,
            "final_feature_set_fold_metrics.csv": pd.DataFrame(final_folds),
            "final_feature_set_threshold_metrics.csv": pd.DataFrame(final_thresholds),
        }
        output_paths = []
        for filename, dataframe in outputs.items():
            path = output_dir / filename
            dataframe.to_csv(path, index=False)
            output_paths.append(path)

        metadata = {
            "model": model_name, "ablation_mode": mode, "model_params": params,
            "dataset_schema": dataset_info["schema"], "dataset_version": dataset_info["version"],
            "target": target, "n_rows": len(train), "inputs": definition.inputs,
            "n_inputs": len(definition.inputs), "n_transformed_features_common": len(all_transformed),
            "transformed_features_common": all_transformed,
            "feature_to_input": input_mapping,
            "fold_transformed_feature_schema": fold_schema_metadata,
            "selection_mode": (
                "original_inputs" if configured_selected_inputs is not None
                else "transformed_features" if configured_features is not None
                else "all_transformed_features"
            ),
            "configured_selected_inputs": configured_selected_inputs,
            "configured_transformed_features": configured_features,
            "initial_model_features": initial_features, "selected_model_features": current_features,
            "n_initial_model_features": len(initial_features), "n_selected_model_features": len(current_features),
            "cv": {"n_splits": int(cv_config["n_splits"]), "shuffle": bool(cv_config["shuffle"]), "random_state": cv_config.get("random_state")},
            "beta": beta, "thresholds": thresholds, "selection_metric": "mean fold Average Precision",
            "min_improvement": min_improvement,
            "final_ap_mean": final_summary["ap_mean"], "final_ap_std": final_summary["ap_std"],
            "note": "The CV score is used for feature selection and is not an unbiased final performance estimate. Use nested CV or a separate validation set for final evaluation.",
        }
        metadata_path = output_dir / "ablation_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        output_paths.append(metadata_path)

        plot_path = output_dir / "fbeta_vs_threshold_accepted_path.png"
        plot_ablation_path(path_summary_df, beta, plot_path)
        for _, row in summaries_df.iterrows():
            tag = sanitize_metric_name(
                f"iteration_{int(row['iteration'])}_{row['candidate_removed'] or 'baseline'}"
            )
            mlflow.log_metric(f"{tag}_ap_mean", float(row["ap_mean"]))
            mlflow.log_metric(f"{tag}_ap_std", float(row["ap_std"]))
            mlflow.log_metric(f"{tag}_n_features", int(row["n_features"]))
        for _, row in path_summary_df.iterrows():
            step = int(round(float(row["threshold"]) * 100))
            mlflow.log_metric(f"{row['path_point']}_fbeta_mean", float(row["fbeta_mean"]), step=step)
            if pd.notna(row["fbeta_std"]):
                mlflow.log_metric(f"{row['path_point']}_fbeta_std", float(row["fbeta_std"]), step=step)
        mlflow.log_metric("final_ap_mean", final_summary["ap_mean"])
        mlflow.log_metric("final_ap_std", final_summary["ap_std"])
        mlflow.log_param("n_selected_model_features", len(current_features))
        mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
        for path in output_paths[:-1]:
            mlflow.log_artifact(str(path), artifact_path="tables")
        mlflow.log_artifact(str(plot_path), artifact_path="plots")

    print("\nAblation completed.")
    print(f"Mode: {mode}")
    print(f"Selected transformed features ({len(current_features)}):")
    for feature in current_features:
        print(f"  - {feature}")
    print(f"Final AP: {final_summary['ap_mean']:.6f} ± {final_summary['ap_std']:.6f}")
    print(f"Results: {output_dir}")
    print(f"MLflow experiment: {experiment_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backward ablation on transformed features.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(MODEL_DEFINITIONS), required=True)
    parser.add_argument("--mode", choices=["individual", "group"], default="individual",
                        help="Remove one transformed column or all columns from one original input.")
    parser.add_argument("--min-improvement", type=float, default=0.0)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/feature_ablation"))
    args = parser.parse_args()
    if args.min_improvement < 0:
        parser.error("--min-improvement must be >= 0.")
    run_ablation(
        config_path=args.config.resolve(), manifest_path=args.dataset_manifest.resolve(),
        model_name=args.model, min_improvement=args.min_improvement,
        output_root=args.output_root.resolve(), mode=args.mode,
    )


if __name__ == "__main__":
    main()
