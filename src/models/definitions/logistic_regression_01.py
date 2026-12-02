from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from src.models.cores import build_logistic_regression


class LogisticRegressionModel01:
    """Define la regresión logística y su preprocesamiento."""

    NUMERIC_FEATURES = [
        "duration_in_month",
        "credit_amount",
        "age_in_years",
    ]

    ORDINAL_FEATURES = [
        "installment_rate_in_percentage_of_disposable_income",
        "present_residence_since",
        "number_of_existing_credits_at_this_bank",
        "number_of_people_being_liable_to_provide_maintenance_for",
    ]

    CATEGORICAL_FEATURES = [
        "status_of_existing_checking_account",
        "credit_history",
        "purpose",
        "savings_account_or_bounds",
        "present_employment_since",
        "personal_status_and_sex",
        "other_debtors_or_guarantors",
        "property",
        "other_installment_plans",
        "housing",
        "job",
        "telephone",
        "foreign_worker",
    ]

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = params or {}

    def build(self) -> Pipeline:
        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", StandardScaler(), self.NUMERIC_FEATURES),
                ("ordinal", MinMaxScaler(), self.ORDINAL_FEATURES),
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    self.CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",
        )

        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", build_logistic_regression(self.params)),
            ]
        )