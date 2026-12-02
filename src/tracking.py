"""Reusable MLflow tracking helpers for datasets and model definitions.

Dataset-level feature engineering and model-level preprocessing are tracked
separately. Dataset metadata is supplied through a version-specific manifest;
model metadata is extracted from the model definition and its sklearn Pipeline.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import mlflow
import numpy as np
import pandas as pd


def _json_safe(value: Any) -> Any:
    """Convert common Python/numpy values into JSON-serializable objects."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (ValueError, TypeError):
            pass
    return repr(value)


def dataframe_fingerprint(dataframe: pd.DataFrame) -> str:
    """Return a SHA-256 fingerprint of dataframe schema and row contents.

    Row order is ignored, while column order, column names, dtypes, values,
    and duplicate-row multiplicity are retained.
    """
    schema = {
        "columns": [str(column) for column in dataframe.columns],
        "dtypes": [str(dtype) for dtype in dataframe.dtypes],
        "shape": [int(dataframe.shape[0]), int(dataframe.shape[1])],
    }
    digest = hashlib.sha256()
    digest.update(
        json.dumps(schema, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )
    row_hashes = pd.util.hash_pandas_object(
        dataframe, index=False, categorize=True
    ).to_numpy(dtype=np.uint64)
    row_hashes.sort()
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def build_dataset_metadata(
    dataframe: pd.DataFrame,
    manifest: dict,
) -> dict:
    """Build metadata for one concrete dataset version and its contents."""
    dataset_info = manifest.get("dataset", {})
    target = dataset_info.get("target")
    id_columns = dataset_info.get("id_columns", [])

    if not target or target not in dataframe.columns:
        raise ValueError(
            f"Dataset manifest target {target!r} is missing from the dataframe."
        )
    missing_ids = [column for column in id_columns if column not in dataframe.columns]
    if missing_ids:
        raise ValueError(f"ID columns missing from dataset: {missing_ids}")

    excluded_columns = set(id_columns + [target])
    feature_columns = [
        column for column in dataframe.columns if column not in excluded_columns
    ]
    target_distribution = (
        dataframe[target]
        .value_counts(dropna=False)
        .sort_index(key=lambda index: index.astype(str))
        .to_dict()
    )

    feature_engineering = dataset_info.get("feature_engineering", {})
    dataset_version = dataset_info.get("version")
    schema = dataset_info.get("schema")
    qualified_version = (
        f"{schema}.{dataset_version}" if schema and dataset_version else dataset_version
    )

    return {
        "dataset_name": dataset_info.get("name", qualified_version),
        "dataset_version": qualified_version,
        "source": dataset_info.get("source", "unspecified"),
        "schema": schema,
        "table": dataset_info.get("table"),
        "target": target,
        "id_columns": id_columns,
        "n_rows": int(dataframe.shape[0]),
        "n_columns_including_target_and_ids": int(dataframe.shape[1]),
        "n_features": len(feature_columns),
        "columns": [str(column) for column in dataframe.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in dataframe.dtypes.items()},
        "feature_columns": feature_columns,
        "target_distribution": {
            str(key): int(value) for key, value in target_distribution.items()
        },
        "fingerprint_sha256": dataframe_fingerprint(dataframe),
        "feature_engineering": _json_safe(feature_engineering),
        "manifest": _json_safe(manifest),
    }


def log_dataset_metadata(
    metadata: dict,
    param_prefix: str = "dataset",
) -> None:
    """Log dataset metadata and its FE manifest at the run level.

    ``param_prefix`` allows a future final-training run to distinguish, for
    example, ``training_dataset`` from ``inference_dataset``.
    """
    mlflow.log_param(f"{param_prefix}_name", metadata.get("dataset_name") or "unknown")
    mlflow.log_param(f"{param_prefix}_version", metadata.get("dataset_version") or "unknown")
    mlflow.log_param(f"{param_prefix}_source", metadata.get("source") or "unknown")
    mlflow.log_param(f"{param_prefix}_fingerprint", metadata["fingerprint_sha256"])
    mlflow.log_param(f"{param_prefix}_n_rows", metadata["n_rows"])
    mlflow.log_param(f"{param_prefix}_n_features", metadata["n_features"])

    fe_metadata = metadata.get("feature_engineering", {})
    mlflow.log_param(
        f"{param_prefix}_feature_engineering_version",
        str(fe_metadata.get("version") or "none"),
    )
    mlflow.log_dict(metadata, f"datasets/{param_prefix}/dataset_metadata.json")
    mlflow.log_dict(
        metadata.get("manifest", {}),
        f"datasets/{param_prefix}/feature_engineering_manifest.json",
    )


def _transformer_metadata(transformer: Any) -> dict:
    """Describe a fitted or unfitted sklearn transformer without serializing it."""
    if transformer in ("drop", "passthrough"):
        return {"class": transformer, "params": {}}
    params = {}
    if hasattr(transformer, "get_params"):
        try:
            params = transformer.get_params(deep=False)
        except (TypeError, ValueError):
            params = {}
    return {
        "class": f"{transformer.__class__.__module__}.{transformer.__class__.__name__}",
        "params": _json_safe(params),
    }


def build_model_metadata(
    *,
    model_name: str,
    definition_class: type,
    pipeline: Any,
    model_params: dict,
    dataset_feature_columns: list[str],
) -> dict:
    """Extract declared model inputs and preprocessing from its definition."""
    feature_groups = {
        "numeric": list(getattr(definition_class, "NUMERIC_FEATURES", [])),
        "ordinal": list(getattr(definition_class, "ORDINAL_FEATURES", [])),
        "rank": list(getattr(definition_class, "RANK_FEATURES", [])),
        "binary": list(getattr(definition_class, "BINARY_FEATURES", [])),
        "categorical": list(getattr(definition_class, "CATEGORICAL_FEATURES", [])),
    }
    model_input_features = [
        feature
        for group in feature_groups.values()
        for feature in group
    ]
    if len(model_input_features) != len(set(model_input_features)):
        raise ValueError(
            f"Model definition {definition_class.__name__} declares a feature "
            "in more than one feature group."
        )

    missing_features = sorted(set(model_input_features) - set(dataset_feature_columns))
    if missing_features:
        raise ValueError(
            f"Model {model_name} requires features absent from the dataset: "
            f"{missing_features}"
        )

    unused_features = [
        feature for feature in dataset_feature_columns
        if feature not in set(model_input_features)
    ]

    preprocessing = {}
    estimator_metadata = None
    pipeline_input_features = []
    if hasattr(pipeline, "named_steps"):
        preprocessor = pipeline.named_steps.get("preprocessor")
        if preprocessor is not None and hasattr(preprocessor, "transformers"):
            for transformer_name, transformer, columns in preprocessor.transformers:
                if isinstance(columns, (list, tuple, np.ndarray, pd.Index)):
                    selected_columns = [str(column) for column in columns]
                    if transformer not in ("drop",):
                        pipeline_input_features.extend(selected_columns)
                else:
                    selected_columns = str(columns)
                preprocessing[transformer_name] = {
                    "columns": selected_columns,
                    **_transformer_metadata(transformer),
                }
            remainder = getattr(preprocessor, "remainder", None)
            preprocessing["remainder"] = remainder
            if remainder == "passthrough":
                pipeline_input_features.extend(
                    feature for feature in dataset_feature_columns
                    if feature not in pipeline_input_features
                )
            pipeline_input_features = list(dict.fromkeys(pipeline_input_features))
            if set(pipeline_input_features) != set(model_input_features):
                raise ValueError(
                    f"Model definition {definition_class.__name__} declares "
                    f"{sorted(model_input_features)}, but its preprocessing pipeline "
                    f"selects {sorted(pipeline_input_features)}."
                )
        else:
            pipeline_input_features = list(model_input_features)

        estimator_name = "classifier"
        estimator = pipeline.named_steps.get(estimator_name)
        if estimator is None and pipeline.steps:
            estimator_name, estimator = pipeline.steps[-1]
        if estimator is not None:
            estimator_metadata = {
                "step_name": estimator_name,
                **_transformer_metadata(estimator),
            }

    return {
        "model_name": model_name,
        "definition_class": (
            f"{definition_class.__module__}.{definition_class.__name__}"
        ),
        "model_params": _json_safe(model_params),
        "dataset_feature_columns": dataset_feature_columns,
        "model_input_features": model_input_features,
        "pipeline_input_features": pipeline_input_features,
        "feature_groups": feature_groups,
        "n_model_input_features": len(model_input_features),
        "unused_dataset_features": unused_features,
        "preprocessing": _json_safe(preprocessing),
        "estimator": _json_safe(estimator_metadata),
    }


def get_transformed_feature_names(pipeline: Any) -> list[str] | None:
    """Return output feature names from a fitted sklearn Pipeline, if available."""
    if not hasattr(pipeline, "named_steps"):
        return None
    preprocessor = pipeline.named_steps.get("preprocessor")
    if preprocessor is None or not hasattr(preprocessor, "get_feature_names_out"):
        return None
    try:
        return [str(name) for name in preprocessor.get_feature_names_out()]
    except (AttributeError, TypeError, ValueError, NotImplementedError):
        return None


def log_model_metadata(model_name: str, metadata: dict) -> None:
    """Log model definition metadata under a model-specific artifact path."""
    mlflow.log_param(f"{model_name}_definition", metadata["definition_class"])
    mlflow.log_param(
        f"{model_name}_n_input_features",
        metadata["n_model_input_features"],
    )
    mlflow.log_dict(metadata, f"{model_name}/metadata/model_definition.json")


def log_transformed_features(
    model_name: str,
    fold_feature_names: list[dict],
) -> None:
    """Log transformed feature names generated by each fitted CV fold."""
    mlflow.log_dict(
        {"model_name": model_name, "folds": fold_feature_names},
        f"{model_name}/features/transformed_features_by_fold.json",
    )


def log_transformed_feature_names(
    model_name: str,
    feature_names: list[str] | None,
    artifact_name: str = "transformed_features.json",
) -> None:
    """Log feature names produced by one fitted final-training pipeline."""
    names = feature_names or []
    mlflow.log_dict(
        {
            "model_name": model_name,
            "n_transformed_features": len(names),
            "feature_names": names,
        },
        f"{model_name}/features/{artifact_name}",
    )
