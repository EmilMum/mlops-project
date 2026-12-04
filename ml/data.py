
import io
import os

import boto3
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from ml.features import RAW_FEATURES

DEFAULT_ENDPOINT = "https://storage.yandexcloud.net"
DEFAULT_BUCKET = "mlops26-course-bucket"
DEFAULT_KEY = "prepared/listings.csv"


def _get_env(name, default=None):
    value = os.environ.get(name, default)
    if value is None:
        raise RuntimeError(f"Не задана переменная окружения {name}")
    return value


def load_data():
    s3 = boto3.client(
        "s3",
        endpoint_url=_get_env("S3_ENDPOINT_URL", DEFAULT_ENDPOINT),
        region_name="ru-central1",
        aws_access_key_id=_get_env("S3_ACCESS_KEY_ID"),
        aws_secret_access_key=_get_env("S3_SECRET_ACCESS_KEY"),
    )
    obj = s3.get_object(
        Bucket=_get_env("S3_BUCKET", DEFAULT_BUCKET),
        Key=_get_env("S3_KEY", DEFAULT_KEY),
    )
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def prepare_data(df):
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0].reset_index(drop=True)
    return df


def split_by_listing(df, test_size=0.2, random_state=42):
    X = df[RAW_FEATURES]
    y = df["price"]
    groups = df["listing_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    return (
        X.iloc[train_idx].copy(), X.iloc[test_idx].copy(),
        y.iloc[train_idx].copy(), y.iloc[test_idx].copy(),
        groups.iloc[train_idx], groups.iloc[test_idx],
    )


def clip_outliers(X_train, y_train, quantiles=(0.005, 0.995)):
    low, high = y_train.quantile(list(quantiles))
    mask = y_train.between(low, high)
    return X_train[mask].copy(), y_train[mask].copy(), low, high
