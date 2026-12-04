import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

RAW_NUMERIC = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
RAW_CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]
RAW_FEATURES = ["snapshot_date"] + RAW_NUMERIC + RAW_CATEGORICAL

NUM_FEATURES = [
    "latitude", "longitude", "dist_center_km",
    "accommodates", "bathrooms", "bedrooms", "beds",
    "minimum_nights_clip", "long_stay",
    "people_per_bedroom", "baths_per_person", "beds_per_person", "has_half_bath",
    "bathrooms_missing", "bedrooms_missing", "beds_missing",
    "month",
]
CAT_FEATURES = ["neighbourhood_cleansed", "room_type", "building", "geo_cell"]

CENTER_LAT, CENTER_LON = 51.5074, -0.1278  # центр Лондона (Charing Cross)


class FeatureBuilder(BaseEstimator, TransformerMixin):

    def __init__(self, min_building_count=30):
        self.min_building_count = min_building_count

    @staticmethod
    def _building(property_type):
        # "Private room in rental unit" -> "rental unit"
        return (
            property_type.fillna("Unknown").astype(str)
            .str.replace(r"^(Private room|Shared room|Room|Entire) ?(in )?", "", regex=True)
            .str.strip()
            .replace("", "generic")
        )

    def fit(self, X, y=None):
        counts = self._building(X["property_type"]).value_counts()
        self.frequent_buildings_ = set(counts[counts >= self.min_building_count].index)
        return self

    def transform(self, X):
        check_is_fitted(self, "frequent_buildings_")
        d = X.copy()

        for col in RAW_NUMERIC:
            d[col] = pd.to_numeric(d[col], errors="coerce")

        for col in RAW_CATEGORICAL:
            d[col] = d[col].astype("object").where(d[col].notna(), np.nan)

        d["month"] = pd.to_datetime(d["snapshot_date"], errors="coerce").dt.month

        dy = (d["latitude"] - CENTER_LAT) * 111
        dx = (d["longitude"] - CENTER_LON) * 111 * np.cos(np.radians(CENTER_LAT))
        d["dist_center_km"] = np.sqrt(dx ** 2 + dy ** 2)
        d["geo_cell"] = (
            d["latitude"].round(2).astype(str) + "_" + d["longitude"].round(2).astype(str)
        )

        d["people_per_bedroom"] = d["accommodates"] / d["bedrooms"].replace(0, np.nan)
        d["baths_per_person"] = d["bathrooms"] / d["accommodates"]
        d["beds_per_person"] = d["beds"] / d["accommodates"]

        d["has_half_bath"] = (d["bathrooms"] % 1 > 0).astype(int)

        for col in ["bathrooms", "bedrooms", "beds"]:
            d[col + "_missing"] = d[col].isna().astype(int)

        d["minimum_nights_clip"] = d["minimum_nights"].clip(upper=30)
        d["long_stay"] = (d["minimum_nights"] >= 28).astype(int)

        building = self._building(d["property_type"])
        d["building"] = building.where(building.isin(self.frequent_buildings_), "Other")

        return d[NUM_FEATURES + CAT_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(NUM_FEATURES + CAT_FEATURES, dtype=object)
