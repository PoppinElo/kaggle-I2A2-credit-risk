from src.models.base import BaseModel
from src.models.cores import build_xgboost
# from src.models.preprocessing import build_tree_preprocessing


class XGBoostModel(BaseModel):

    CORE_BUILDER = staticmethod(build_xgboost)