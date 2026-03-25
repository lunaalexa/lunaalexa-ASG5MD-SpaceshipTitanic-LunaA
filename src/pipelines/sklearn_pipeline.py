from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from config.config import RANDOM_STATE
from src.features.pipeline_preprocessor import build_preprocessor

def build_titanic_pipeline(num_features: list, cat_features: list) -> Pipeline:
    preprocessor = build_preprocessor(num_features, cat_features)
    lr_model = LogisticRegression(random_state=RANDOM_STATE, max_iter=100)
    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", lr_model),
    ])