"""Shared utilities for experiment scripts."""

import json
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