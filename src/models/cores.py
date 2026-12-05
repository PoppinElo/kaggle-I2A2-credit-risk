from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def build_logistic_regression(params=None):

    params = params or {}

    return LogisticRegression(**params)


def build_random_forest(params=None):

    params = params or {}

    return RandomForestClassifier(**params)


def build_xgboost(params=None):

    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "XGBoost no está instalado. Instala la dependencia xgboost."
        ) from exc

    params = params or {}

    return XGBClassifier(**params)


def build_catboost(params=None):

    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise ImportError(
            "CatBoost no está instalado. Instala la dependencia catboost."
        ) from exc

    params = params or {}

    return CatBoostClassifier(**params)