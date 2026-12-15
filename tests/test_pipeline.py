import pickle
import numpy as np


def test_pipeline(trained_pipeline, sample_data):
    X = sample_data.head(5).copy()

    transformed = trained_pipeline[:-1].transform(X)

    assert transformed.shape == (5, 21)
    assert "dist_center_km" in transformed.columns
    assert "geo_cell" in transformed.columns
    assert "people_per_bedroom" in transformed.columns

    predictions = trained_pipeline.predict(X)

    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_save_load_pipeline(trained_pipeline, sample_data, tmp_path):
    X = sample_data.head(5).copy()

    predictions_before = trained_pipeline.predict(X)

    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(trained_pipeline, f)

    with open(model_path, "rb") as f:
        loaded_pipeline = pickle.load(f)

    predictions_after = loaded_pipeline.predict(X)

    np.testing.assert_allclose(predictions_before, predictions_after)
