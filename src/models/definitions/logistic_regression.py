from src.models.base import BaseModel
from src.models.cores import build_logistic_regression
# from src.models.preprocessing import build_logistic_preprocessing


class LogisticRegressionModel(BaseModel):

    CORE_BUILDER = staticmethod(build_logistic_regression)