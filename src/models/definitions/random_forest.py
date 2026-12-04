from src.models.base import BaseModel
from src.models.cores import build_random_forest
# from src.models.preprocessing import build_tree_preprocessing


class RandomForestModel(BaseModel):

    CORE_BUILDER = staticmethod(build_random_forest)