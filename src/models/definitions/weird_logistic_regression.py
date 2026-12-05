from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.models.base import BaseModel
from src.models.cores import build_logistic_regression

from src.models.preprocessing import build_one_hot_encoder


def build_weird_preprocessing(inputs):

    transformers = []

    numeric_features = [
        feature
        for feature in ["age_in_years", "credit_amount"]
        if feature in inputs
    ]

    categorical_features = [
        feature
        for feature in ["present_employment_since"]
        if feature in inputs
    ]

    if numeric_features:
        transformers.append(
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_features,
            )
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", build_one_hot_encoder()),
                ]),
                categorical_features,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
    )


class WeirdLogisticRegressionModel(BaseModel):
    CORE_BUILDER = staticmethod(build_logistic_regression)
    FIXED_PREPROCESSING = True

    def _get_default_preprocessing(self):
        return build_weird_preprocessing(self.inputs)