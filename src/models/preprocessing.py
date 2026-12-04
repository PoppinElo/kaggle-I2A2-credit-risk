from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    OneHotEncoder,
)
from sklearn.base import clone


def build_one_hot_encoder():
    """Create a OneHotEncoder compatible with different sklearn versions."""

    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=True,
        )


def build_logistic_preprocessing(
    numeric_strategy="median",
    ordinal_strategy="most_frequent",
    categorical_strategy="most_frequent",
    binary_strategy="most_frequent",
):
    return {
        "numeric": Pipeline([
            ("imputer", SimpleImputer(strategy=numeric_strategy)),
            ("scaler", StandardScaler()),
        ]),

        "ordinal": Pipeline([
            ("imputer", SimpleImputer(strategy=ordinal_strategy)),
            ("scaler", MinMaxScaler()),
        ]),

        "categorical": Pipeline([
            ("imputer", SimpleImputer(strategy=categorical_strategy)),
            ("encoder", build_one_hot_encoder()),
        ]),

        "binary": Pipeline([
            ("imputer", SimpleImputer(strategy=binary_strategy)),
        ]),
    }


def build_tree_preprocessing(
    numeric_strategy="median",
    ordinal_strategy="most_frequent",
    categorical_strategy="most_frequent",
    binary_strategy="most_frequent",
):

    return {
        "numeric": Pipeline([
            ("imputer", SimpleImputer(strategy=numeric_strategy)),
        ]),

        "ordinal": Pipeline([
            ("imputer", SimpleImputer(strategy=ordinal_strategy)),
        ]),

        "categorical": Pipeline([
            ("imputer", SimpleImputer(strategy=categorical_strategy)),
            ("encoder", build_one_hot_encoder()),
        ]),

        "binary": Pipeline([
            ("imputer", SimpleImputer(strategy=binary_strategy)),
        ]),
    }


def build_preprocessor(inputs, feature_registry, preprocessing):

    if not inputs:
        raise ValueError(
            "Debe proporcionarse al menos una variable en inputs."
        )

    if len(set(inputs)) != len(inputs):
        raise ValueError(
            "La lista inputs contiene variables duplicadas."
        )

    columns_by_type = {}

    for feature in inputs:

        if feature not in feature_registry:
            raise ValueError(
                f"Feature '{feature}' no está registrado en FEATURE_REGISTRY."
            )

        feature_type = feature_registry[feature]

        if feature_type in preprocessing:
            columns_by_type.setdefault(feature_type, []).append(feature)

    transformers = []

    for feature_type, columns in columns_by_type.items():

        transformers.append((
            feature_type,
            clone(preprocessing[feature_type]),
            columns,
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
        verbose_feature_names_out=False,
    )