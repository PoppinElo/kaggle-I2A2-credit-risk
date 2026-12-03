from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)

from src.models.cores import build_logistic_regression


class LogisticRegressionModel02:
    """Regresión logística con features de processed_v02.

    Utiliza ranks conceptuales, indicadores binarios y variables
    categóricas nominales. Excluye rankings construidos directamente
    a partir del GCR global para evitar leakage en validación cruzada.
    """

    NUMERIC_FEATURES = [
        "duration_in_month",
        "credit_amount",
        "log_credit_amount",
        "age_in_years",
    ]

    ORDINAL_FEATURES = [
        "installment_rate_in_percentage_of_disposable_income",
        "present_residence_since",
        "number_of_existing_credits_at_this_bank",
        "number_of_people_being_liable_to_provide_maintenance_for",
    ]

    RANK_FEATURES = [
        "savings_account_rank",
        "present_employment_since_rank",
        "personal_status_and_sex_group_rank",
        "property_rank",
        "job_rank",
        "other_debtors_or_guarantors_rank",
        "other_installment_plans_rank",
    ]

    BINARY_FEATURES = [
        "is_unknown_or_no_savings",
        "is_unemployed",
        "housing_own",
        "age_gt_50",
    ]

    CATEGORICAL_FEATURES = [
        "status_of_existing_checking_account",
        "credit_history",
        "purpose",
        "telephone",
        "foreign_worker",
    ]

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        features: list[str] | None = None,
    ):
        self.params = params or {}

        # All features declared by the model.
        self.available_features = self._get_all_features()

        # Features actually selected for this instance.
        self.features = (
            self.available_features.copy()
            if features is None
            else list(features)
        )

        self._validate_features()

    def _get_all_features(self) -> list[str]:
        groups = [
            self.NUMERIC_FEATURES,
            self.ORDINAL_FEATURES,
            self.RANK_FEATURES,
            self.BINARY_FEATURES,
            self.CATEGORICAL_FEATURES,
        ]

        return [
            feature
            for group in groups
            for feature in group
        ]

    def _validate_features(self) -> None:
        if not self.features:
            raise ValueError("At least one feature must be selected.")

        if len(self.features) != len(set(self.features)):
            raise ValueError("Selected features must be unique.")

        invalid_features = [
            feature
            for feature in self.features
            if feature not in self.available_features
        ]

        if invalid_features:
            raise ValueError(
                f"Unknown features for this model: {invalid_features}"
            )

    def build(self) -> Pipeline:

        numeric_features = [
            f for f in self.NUMERIC_FEATURES if f in self.features
        ]
        ordinal_features = [
            f for f in self.ORDINAL_FEATURES if f in self.features
        ]
        rank_features = [
            f for f in self.RANK_FEATURES if f in self.features
        ]
        binary_features = [
            f for f in self.BINARY_FEATURES if f in self.features
        ]
        categorical_features = [
            f for f in self.CATEGORICAL_FEATURES if f in self.features
        ]

        transformers = []

        if numeric_features:
            transformers.append((
                "numeric",
                StandardScaler(),
                numeric_features,
            ))

        if ordinal_features:
            transformers.append((
                "ordinal",
                MinMaxScaler(),
                ordinal_features,
            ))

        if rank_features:
            transformers.append((
                "rank",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", MinMaxScaler()),
                ]),
                rank_features,
            ))

        if binary_features:
            transformers.append((
                "binary",
                "passthrough",
                binary_features,
            ))

        if categorical_features:
            transformers.append((
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ))

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

        return Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", build_logistic_regression(self.params)),
        ])