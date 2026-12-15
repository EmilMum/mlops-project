import pandas as pd
import pytest

from ml.pipeline import build_pipeline


@pytest.fixture(scope="session")
def sample_data():
    df = pd.DataFrame({
        "snapshot_date": ["2026-09-17"] * 40,
        "latitude": [51.50, 51.51, 51.52, 51.53] * 10,
        "longitude": [-0.12, -0.13, -0.14, -0.15] * 10,
        "accommodates": [2, 3, 4, 5] * 10,
        "bathrooms": [1.0, 1.5, 2.0, 2.0] * 10,
        "bedrooms": [1, 2, 2, 3] * 10,
        "beds": [1, 2, 3, 4] * 10,
        "minimum_nights": [1, 2, 3, 4] * 10,
        "neighbourhood_cleansed": ["Westminster"] * 40,
        "property_type": ["Entire home"] * 40,
        "room_type": ["Entire home/apt"] * 40
    })

    return df


@pytest.fixture(scope="session")
def trained_pipeline(sample_data):
    y = [100, 150, 200, 250] * 10

    pipeline = build_pipeline(n_trees=3, seeds=(42,))
    pipeline.fit(sample_data, y)

    return pipeline
