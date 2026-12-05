"""Factory functions for model construction from configuration."""

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.models.definitions.logistic_regression import LogisticRegressionModel
from src.models.definitions.random_forest import RandomForestModel
from src.models.definitions.xgboost import XGBoostModel
from src.models.definitions.catboost import CatBoostModel

from src.models.preprocessing import build_one_hot_encoder

from src.models.definitions.weird_logistic_regression import (
    WeirdLogisticRegressionModel,
)

MODEL_REGISTRY = {
    "LogisticRegressionModel": LogisticRegressionModel,
    "RandomForestModel": RandomForestModel,
    "XGBoostModel": XGBoostModel,
    "CatBoostModel": CatBoostModel,

    "WeirdLogisticRegressionModel": WeirdLogisticRegressionModel,
}


def _build_scaler(scaling):
    """Build a scaler from its configuration name."""

    scalers = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
    }

    if scaling is None:
        return None

    if scaling not in scalers:
        raise ValueError(
            f"Unknown scaling method '{scaling}'. "
            f"Available methods: {', '.join(scalers)}"
        )

    return scalers[scaling]()


def _build_feature_transformer(feature_type, config):
    """Build a transformer for one feature type."""

    if not isinstance(config, dict):
        raise TypeError(
            f"La configuración de preprocessing para '{feature_type}' "
            "debe ser un diccionario."
        )

    allowed_options = {"imputation", "scaling", "encoding"}
    unknown_options = set(config) - allowed_options

    if unknown_options:
        raise ValueError(
            f"Opciones desconocidas para '{feature_type}': "
            f"{sorted(unknown_options)}"
        )

    steps = []

    imputation = config.get("imputation")

    if imputation is not None:
        steps.append((
            "imputer",
            SimpleImputer(strategy=imputation),
        ))

    scaling = config.get("scaling")

    if scaling is not None:
        scaler = _build_scaler(scaling)
        steps.append(("scaler", scaler))

    encoding = config.get("encoding")

    if encoding is not None:
        if encoding != "one_hot":
            raise ValueError(
                f"Unknown encoding method '{encoding}'. "
                "Available method: one_hot"
            )

        steps.append((
            "encoder",
            build_one_hot_encoder(),
        ))

    if not steps:
        raise ValueError(
            f"No se definieron transformaciones para '{feature_type}'."
        )

    if len(steps) == 1:
        return steps[0][1]

    return Pipeline(steps)


def build_preprocessing_from_config(config):
    """Convert declarative YAML preprocessing into sklearn transformers."""

    if config is None or config == {}:
        return None

    if not isinstance(config, dict):
        raise TypeError("La configuración preprocessing debe ser un diccionario.")

    return {
        feature_type: _build_feature_transformer(feature_type, feature_config)
        for feature_type, feature_config in config.items()
    }


def build_model(model_config):
    """Build a model from its YAML configuration."""

    model_class_name = model_config.get("class")

    if model_class_name not in MODEL_REGISTRY:
        available_models = ", ".join(MODEL_REGISTRY)

        raise ValueError(
            f"Unknown model class '{model_class_name}'. "
            f"Available models: {available_models}"
        )

    model_class = MODEL_REGISTRY[model_class_name]

    preprocessing_config = model_config.get("preprocessing")

    if (
        model_class.FIXED_PREPROCESSING
        and preprocessing_config is not None
    ):
        raise ValueError(
            f"{model_class_name} defines its own preprocessing. "
            "Overriding it through YAML is not allowed."
        )

    preprocessing = build_preprocessing_from_config(
        preprocessing_config
    )

    return model_class(
        inputs=model_config.get("inputs"),
        params=model_config.get("params"),
        preprocessing=preprocessing,
    )