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

from sklearn.pipeline import Pipeline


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
        dataframe,
        index=False,
        categorize=True,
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

    missing_ids = [
        column for column in id_columns
        if column not in dataframe.columns
    ]

    if missing_ids:
        raise ValueError(f"ID columns missing from dataset: {missing_ids}")

    excluded_columns = set(id_columns + [target])

    feature_columns = [
        column
        for column in dataframe.columns
        if column not in excluded_columns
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
        f"{schema}.{dataset_version}"
        if schema and dataset_version
        else dataset_version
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
        "dtypes": {
            str(column): str(dtype)
            for column, dtype in dataframe.dtypes.items()
        },
        "feature_columns": feature_columns,
        "target_distribution": {
            str(key): int(value)
            for key, value in target_distribution.items()
        },
        "fingerprint_sha256": dataframe_fingerprint(dataframe),
        "feature_engineering": _json_safe(feature_engineering),
        "manifest": _json_safe(manifest),
    }


def log_dataset_metadata(
    metadata: dict,
    param_prefix: str = "dataset",
) -> None:
    """Log dataset metadata and its FE manifest at the run level."""
    mlflow.log_param(
        f"{param_prefix}_name",
        metadata.get("dataset_name") or "unknown",
    )
    mlflow.log_param(
        f"{param_prefix}_version",
        metadata.get("dataset_version") or "unknown",
    )
    mlflow.log_param(
        f"{param_prefix}_source",
        metadata.get("source") or "unknown",
    )
    mlflow.log_param(
        f"{param_prefix}_fingerprint",
        metadata["fingerprint_sha256"],
    )
    mlflow.log_param(
        f"{param_prefix}_n_rows",
        metadata["n_rows"],
    )
    mlflow.log_param(
        f"{param_prefix}_n_features",
        metadata["n_features"],
    )

    fe_metadata = metadata.get("feature_engineering", {})

    mlflow.log_param(
        f"{param_prefix}_feature_engineering_version",
        str(fe_metadata.get("version") or "none"),
    )

    mlflow.log_dict(
        metadata,
        f"datasets/{param_prefix}/dataset_metadata.json",
    )

    mlflow.log_dict(
        metadata.get("manifest", {}),
        f"datasets/{param_prefix}/feature_engineering_manifest.json",
    )


def _transformer_metadata(transformer: Any) -> dict:
    """Describe a sklearn transformer without serializing it."""
    if isinstance(transformer, str) and transformer in ("drop", "passthrough"):
        return {"class": transformer, "params": {}}

    params = {}

    if hasattr(transformer, "get_params"):
        try:
            params = transformer.get_params(deep=False)
        except (TypeError, ValueError):
            pass

    return {
        "class": (
            f"{transformer.__class__.__module__}."
            f"{transformer.__class__.__name__}"
        ),
        "params": _json_safe(params),
    }


def get_transformed_feature_names(model: Any) -> list[str] | None:
    """Return feature names generated by the fitted preprocessor."""
    if not hasattr(model, "pipeline_"):
        raise ValueError("The model must be fitted first.")

    preprocessor = model.pipeline_.named_steps["preprocessor"]

    if not hasattr(preprocessor, "get_feature_names_out"):
        return None

    try:
        return [
            str(name)
            for name in preprocessor.get_feature_names_out()
        ]
    except (AttributeError, ValueError):
        return None


def build_model_metadata(
    *,
    model_name: str,
    model: Any,
    dataset_feature_columns: list[str],
) -> dict:
    """Extract metadata from a fitted model and its sklearn Pipeline."""
    if not hasattr(model, "pipeline_"):
        raise ValueError("The model must be fitted before building its metadata.")

    if not hasattr(model, "inputs") or not model.inputs:
        raise ValueError("The model must define its input features.")

    pipeline = model.pipeline_

    if not isinstance(pipeline, Pipeline):
        raise TypeError("model.pipeline_ must be an sklearn Pipeline.")

    required_steps = {"preprocessor", "classifier"}

    if not required_steps.issubset(pipeline.named_steps):
        raise ValueError(
            "The model pipeline must contain 'preprocessor' "
            "and 'classifier' steps."
        )

    model_input_features = list(model.inputs)

    missing_features = sorted(
        set(model_input_features) - set(dataset_feature_columns)
    )

    if missing_features:
        raise ValueError(
            f"Model {model_name} requires features absent "
            f"from the dataset: {missing_features}"
        )

    unused_features = [
        feature
        for feature in dataset_feature_columns
        if feature not in model_input_features
    ]

    preprocessor = pipeline.named_steps["preprocessor"]
    preprocessing = _transformer_metadata(preprocessor)

    if hasattr(preprocessor, "transformers"):
        preprocessing["transformers"] = [
            {
                "name": name,
                "columns": _json_safe(columns),
                **_transformer_metadata(transformer),
            }
            for name, transformer, columns in preprocessor.transformers
        ]

        preprocessing["remainder"] = _json_safe(
            preprocessor.remainder
        )

    classifier = pipeline.named_steps["classifier"]

    transformed_feature_names = get_transformed_feature_names(model)

    return {
        "model_name": model_name,
        "definition_class": (
            f"{model.__class__.__module__}."
            f"{model.__class__.__name__}"
        ),
        "model_params": _json_safe(model.params or {}),
        "dataset_feature_columns": dataset_feature_columns,
        "model_input_features": model_input_features,
        "n_model_input_features": len(model_input_features),
        "unused_dataset_features": unused_features,
        "preprocessing": _json_safe(preprocessing),
        "estimator": _transformer_metadata(classifier),
        "transformed_feature_names": transformed_feature_names,
        "n_transformed_features": (
            len(transformed_feature_names)
            if transformed_feature_names is not None
            else None
        ),
    }


def log_model_metadata(
    model_name: str,
    metadata: dict,
) -> None:
    """Log model definition metadata to the active MLflow run."""
    mlflow.log_param("model_name", model_name)
    mlflow.log_param(
        "model_definition",
        metadata["definition_class"],
    )
    mlflow.log_param(
        "n_model_input_features",
        metadata["n_model_input_features"],
    )

    mlflow.log_dict(
        _json_safe(metadata),
        "models/model_metadata.json",
    )


def log_transformed_feature_names(
    model_name: str,
    feature_names: list[str] | None,
    artifact_name: str = "transformed_features.json",
) -> None:
    """Log transformed feature names for one fitted model."""
    if feature_names is None:
        return

    mlflow.log_dict(
        {
            "model_name": model_name,
            "n_transformed_features": len(feature_names),
            "transformed_feature_names": feature_names,
        },
        artifact_name,
    )


def log_transformed_features(
    model_name: str,
    split_feature_names: dict[int, list[str] | None],
) -> None:
    """Log transformed feature names generated by each CV split."""

    mlflow.log_dict(
        {
            "model_name": model_name,
            "splits": {
                str(split): {
                    "n_transformed_features": (
                        len(names) if names is not None else None
                    ),
                    "transformed_feature_names": names,
                }
                for split, names in split_feature_names.items()
            },
        },
        "models/transformed_features_by_split.json",
    )