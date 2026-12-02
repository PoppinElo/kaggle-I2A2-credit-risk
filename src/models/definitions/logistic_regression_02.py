from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from src.models.cores import build_logistic_regression


class LogisticRegressionModel02:
    """Regresión logística con features de processed_v02.

    Utiliza ranks conceptuales, indicadores binarios y variables
    categóricas nominales. Excluye rankings construidos directamente
    a partir del GCR global para evitar leakage en validación cruzada.
    """

    # Variables numéricas continuas
    NUMERIC_FEATURES = [
        "duration_in_month",
        "credit_amount",
        "log_credit_amount",
        "age_in_years",
    ]

    # Variables ordinales originales.
    # Se conservan sus códigos sin aplicar un ranking adicional.
    ORDINAL_FEATURES = [
        "installment_rate_in_percentage_of_disposable_income",
        "present_residence_since",
        "number_of_existing_credits_at_this_bank",
        "number_of_people_being_liable_to_provide_maintenance_for",
    ]

    # Ranks conceptuales creados en processed_v02.
    RANK_FEATURES = [
        "savings_account_rank",
        "present_employment_since_rank",
        "personal_status_and_sex_group_rank",
        "property_rank",
        "job_rank",
        "other_debtors_or_guarantors_rank",
        "other_installment_plans_rank",
    ]

    # Indicadores binarios.
    BINARY_FEATURES = [
        "is_unknown_or_no_savings",
        "is_unemployed",
        "housing_own",
        "age_gt_50",
    ]

    # Variables nominales que conservan sus categorías originales.
    CATEGORICAL_FEATURES = [
        "status_of_existing_checking_account",
        "credit_history",
        "purpose",
        "telephone",
        "foreign_worker",
    ]

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = params or {}

    def build(self) -> Pipeline:

        numeric_pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
            ]
        )

        rank_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", MinMaxScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    numeric_pipeline,
                    self.NUMERIC_FEATURES,
                ),
                (
                    "ordinal",
                    "passthrough",
                    self.ORDINAL_FEATURES,
                ),
                (
                    "rank",
                    rank_pipeline,
                    self.RANK_FEATURES,
                ),
                (
                    "binary",
                    "passthrough",
                    self.BINARY_FEATURES,
                ),
                (
                    "categorical",
                    categorical_pipeline,
                    self.CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",
        )

        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    build_logistic_regression(self.params),
                ),
            ]
        )