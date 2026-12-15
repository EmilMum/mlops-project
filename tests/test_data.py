from io import BytesIO
from unittest.mock import patch

import pandas as pd

from ml.data import load_data, prepare_data


def test_load_data(monkeypatch):
    monkeypatch.setenv("S3_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("S3_SECRET_ACCESS_KEY", "test")

    csv_data = b"listing_id,price\n1,100\n2,200\n3,300"

    with patch("ml.data.boto3.client") as mock_client:
        s3 = mock_client.return_value
        s3.get_object.return_value = {"Body": BytesIO(csv_data)}

        df = load_data()

    assert df.shape == (3, 2)
    assert list(df.columns) == ["listing_id", "price"]
    assert df["price"].tolist() == [100, 200, 300]


def test_prepare_data():
    df = pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5, 1],
        "price": [100, 200, -50, 0, None, 100]
    })

    result = prepare_data(df)

    assert len(result) == 2
    assert result["price"].tolist() == [100, 200]
    assert result["price"].isna().sum() == 0
    assert result.duplicated().sum() == 0
