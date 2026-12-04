from collections.abc import Mapping

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from src.features.registry import FEATURE_REGISTRY
from src.models.preprocessing import build_preprocessor


class BaseModel(ClassifierMixin, BaseEstimator):

    CORE_BUILDER = None

    def __init__(self, inputs=None, params=None, preprocessing=None):
        self.inputs = inputs
        self.params = params
        self.preprocessing = preprocessing

    def _validate_configuration(self):

        if self.CORE_BUILDER is None:
            raise NotImplementedError(
                "La clase debe definir CORE_BUILDER."
            )

        if (
            self.preprocessing is not None
            and not isinstance(self.preprocessing, Mapping)
        ):
            raise TypeError(
                "preprocessing debe ser un diccionario o None."
            )

        if not isinstance(self.inputs, (list, tuple)) or not self.inputs:
            raise ValueError(
                "inputs debe ser una lista o tupla no vacía."
            )

        if not all(isinstance(feature, str) for feature in self.inputs):
            raise TypeError(
                "Todos los elementos de inputs deben ser strings."
            )

        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError(
                "La lista inputs contiene variables duplicadas."
            )

        if self.params is not None and not isinstance(self.params, Mapping):
            raise TypeError(
                "params debe ser un diccionario o None."
            )

    def _select_inputs(self, X):

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "El modelo requiere un pandas DataFrame."
            )

        missing = [
            feature
            for feature in self.inputs
            if feature not in X.columns
        ]

        if missing:
            raise ValueError(
                f"Faltan variables de entrada: {missing}"
            )

        return X.loc[:, self.inputs]

    def _build_pipeline(self):

        if self.preprocessing:
            preprocessor = build_preprocessor(
                inputs=self.inputs,
                feature_registry=FEATURE_REGISTRY,
                preprocessing=self.preprocessing,
            )
        else:
            preprocessor = "passthrough"

        classifier = self.CORE_BUILDER(self.params)

        return Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ])

    def fit(self, X, y):

        self._validate_configuration()

        X_selected = self._select_inputs(X)

        self.pipeline_ = self._build_pipeline()

        self.pipeline_.fit(X_selected, y)

        self.classes_ = self.pipeline_.named_steps[
            "classifier"
        ].classes_

        self.n_features_in_ = len(self.inputs)

        self.feature_names_in_ = np.asarray(
            self.inputs,
            dtype=object,
        )

        return self

    def predict(self, X):

        self._check_is_fitted()

        X_selected = self._select_inputs(X)

        return self.pipeline_.predict(X_selected)

    def predict_proba(self, X):

        self._check_is_fitted()

        classifier = self.pipeline_.named_steps["classifier"]

        if not hasattr(classifier, "predict_proba"):
            raise AttributeError(
                "El clasificador no implementa predict_proba."
            )

        X_selected = self._select_inputs(X)

        return self.pipeline_.predict_proba(X_selected)

    def _check_is_fitted(self):

        if not hasattr(self, "pipeline_"):
            raise RuntimeError(
                "El modelo no ha sido entrenado. Ejecuta fit() primero."
            )