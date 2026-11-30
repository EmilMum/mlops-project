import numpy as np
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin

from ml.features import CAT_FEATURES


class LogCatBoostEnsemble(BaseEstimator, RegressorMixin):
    def __init__(self, n_trees=2400, seeds=(42, 43, 44), learning_rate=0.03,
                 depth=6, l2_leaf_reg=10, cat_features=None):
        self.n_trees = n_trees
        self.seeds = seeds
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.cat_features = cat_features

    def fit(self, X, y):
        cat_features = list(self.cat_features) if self.cat_features is not None else CAT_FEATURES
        y_log = np.log1p(np.asarray(y, dtype=float))

        self.models_ = []
        for seed in self.seeds:
            model = CatBoostRegressor(
                iterations=self.n_trees,
                learning_rate=self.learning_rate,
                depth=self.depth,
                l2_leaf_reg=self.l2_leaf_reg,
                loss_function="RMSE",
                random_seed=seed,
                verbose=0,
                allow_writing_files=False,
            )
            model.fit(X, y_log, cat_features=cat_features)
            self.models_.append(model)
        return self

    def predict(self, X):
        log_pred = np.mean([model.predict(X) for model in self.models_], axis=0)
        return np.expm1(log_pred)
