"""Shared utilities for experiment scripts."""

import json
import re
from pathlib import Path

import mlflow
import yaml

from src.etl import load_data_from_postgres
from src.models.factory import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_yaml(config_path):
    """Read a YAML configuration file."""

    config_path = Path(config_path)

    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_dataset_manifest(manifest_path):
    """Load a dataset manifest."""

    return read_yaml(manifest_path)


def load_training_data(manifest):
    """Load training data using a dataset manifest."""

    dataset_config = manifest["dataset"]

    dataframe = load_data_from_postgres(
        schema=dataset_config["schema"],
        version=dataset_config.get("version"),
        load_test=False,
    )

    target = dataset_config["target"]

    return dataframe, target


def configure_mlflow(experiment_name, tracking_uri=None):
    """Configure the MLflow experiment."""

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(experiment_name)


def create_model(model_config):
    """Build a model from its configuration."""

    return build_model(model_config)


def resolve_output_dir(config, default_dir):
    """Resolve an experiment output directory."""

    output_dir = Path(config.get("output_dir", default_dir))

    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    return output_dir


def save_json(data, path):
    """Save a dictionary as a JSON file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


def slugify(value):
    """Convert a name into a normalized identifier."""

    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(value))
    value = value.lower()
    value = re.sub(r"[^a-z0-9_-]+", "_", value)

    return value.strip("_-")


def get_model_configs(config):
    """Extract and validate one or multiple model configurations."""

    if "model" in config and "models" in config:
        raise ValueError(
            "Experiment configuration cannot contain both 'model' and 'models'."
        )

    if "model" in config:
        model_configs = [config["model"]]
    elif "models" in config:
        model_configs = config["models"]
    else:
        raise ValueError(
            "Experiment configuration must contain 'model' or 'models'."
        )

    if not isinstance(model_configs, list) or not model_configs:
        raise ValueError("'models' must be a non-empty list.")

    results = []
    used_output_names = set()

    for model_config in model_configs:

        if not isinstance(model_config, dict):
            raise ValueError("Each model configuration must be a dictionary.")

        model_config = model_config.copy()

        model_class = model_config.get("class")

        if not model_class:
            raise ValueError(
                "Each model configuration must define a 'class'."
            )

        model_name = model_config.pop("name", model_class)
        output_name = slugify(model_name)

        if not output_name:
            raise ValueError(
                f"Model name '{model_name}' produces an empty output name."
            )

        if output_name in used_output_names:
            raise ValueError(
                f"Duplicate model output name: '{output_name}'."
            )

        used_output_names.add(output_name)

        results.append(
            {
                "name": model_name,
                "output_name": output_name,
                "config": model_config,
            }
        )

    return results


def get_positive_probabilities(model, X):
    """Return probabilities corresponding to the positive class (1)."""

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The model must implement predict_proba()."
        )

    probabilities = model.predict_proba(X)

    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError(
            "predict_proba() must return a two-dimensional array "
            "with exactly two probability columns."
        )

    classes = getattr(model, "classes_", None)

    if classes is None or len(classes) != 2:
        raise ValueError(
            "The model must expose exactly two classes through classes_."
        )

    positive_class_indices = [
        index
        for index, class_label in enumerate(classes)
        if class_label == 1
    ]

    if len(positive_class_indices) != 1:
        raise ValueError(
            "The model must contain exactly one positive class labeled 1."
        )

    return probabilities[:, positive_class_indices[0]]


def validate_binary_target(y):
    """Validate that the target contains only non-null binary labels 0 and 1."""

    if y.isna().any():
        raise ValueError(
            "Target contains missing values. "
            "Remove or handle them before running the experiment."
        )

    unique_values = set(y.unique())

    if unique_values != {0, 1}:
        raise ValueError(
            "Target must contain exactly the binary classes {0, 1}. "
            f"Found: {unique_values}."
        )