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

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        features: list[str] | None = None,
    ):
        self.params = params or {}
        self.available_features = (
            self.NUMERIC_FEATURES
            + self.ORDINAL_FEATURES
            + self.CATEGORICAL_FEATURES
        )
        self.features = (
            self.available_features.copy()
            if features is None
            else list(features)
        )
        self._validate_features()

    def _validate_features(self) -> None:
        """Valida que la selección de features sea válida."""
        if not self.features:
            raise ValueError("La lista de features no puede estar vacía.")
        if len(self.features) != len(set(self.features)):
            raise ValueError("La lista de features contiene duplicados.")

        unknown_features = set(self.features) - set(self.available_features)
        if unknown_features:
            raise ValueError(
                f"Features no reconocidas por {self.__class__.__name__}: "
                f"{sorted(unknown_features)}"
            )

    def _get_selected_features(self, feature_group: list[str]) -> list[str]:
        """Devuelve las features seleccionadas pertenecientes a un grupo."""
        return [
            feature
            for feature in feature_group
            if feature in self.features
        ]

    def build(self) -> Pipeline:
        """Construye el pipeline usando únicamente las features seleccionadas."""
        transformers = []

        numeric_features = self._get_selected_features(self.NUMERIC_FEATURES)
        ordinal_features = self._get_selected_features(self.ORDINAL_FEATURES)
        categorical_features = self._get_selected_features(
            self.CATEGORICAL_FEATURES
        )

        if numeric_features:
            transformers.append(
                ("numeric", StandardScaler(), numeric_features)
            )
        if ordinal_features:
            transformers.append(
                ("ordinal", MinMaxScaler(), ordinal_features)
            )
        if categorical_features:
            transformers.append(
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical_features,
                )
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", build_logistic_regression(self.params)),
            ]
        )