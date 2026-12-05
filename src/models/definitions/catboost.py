from src.models.base import BaseModel
from src.models.cores import build_catboost


class CatBoostModel(BaseModel):

    CORE_BUILDER = staticmethod(build_catboost)