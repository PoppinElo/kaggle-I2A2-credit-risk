from typing import Any

from sklearn.linear_model import LogisticRegression


def build_logistic_regression(
    params: dict[str, Any] | None = None,
) -> LogisticRegression:
    model_params = {"max_iter": 1000}

    if params:
        model_params.update(params)

    return LogisticRegression(**model_params)