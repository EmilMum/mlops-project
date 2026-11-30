from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from ml.features import CAT_FEATURES, NUM_FEATURES, FeatureBuilder
from ml.model import LogCatBoostEnsemble

N_TREES = 2400


def build_pipeline(n_trees=N_TREES, seeds=(42, 43, 44)):
    preprocess = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_FEATURES),
            ("cat", SimpleImputer(strategy="constant", fill_value="Unknown"), CAT_FEATURES),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    model = LogCatBoostEnsemble(n_trees=n_trees, seeds=seeds, cat_features=CAT_FEATURES)

    return Pipeline(
        steps=[
            ("features", FeatureBuilder()),
            ("preprocess", preprocess),
            ("model", model),
        ]
    )
