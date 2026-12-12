
import pandas as pd
import numpy as np

CAT_COLS = [
    "restaurant_id",
    "cuisine",
    "city_zone",
    "courier_vehicle",
    "weather"
]

FEATURE_COLS = [
    "restaurant_id",
    "cuisine",
    "restaurant_avg_prep_minutes",
    "city_zone",
    "distance_km",
    "items_count",
    "order_subtotal",
    "courier_vehicle",
    "weather",
    "order_hour",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
    "courier_experience_log",
    "price_per_item"
]


def prepare_features(data):

    df = data.copy()

    df["order_placed_at"] = pd.to_datetime(
        df["order_placed_at"]
    )

    df["order_hour"] = df["order_placed_at"].dt.hour

    df["day_of_week"] = df["order_placed_at"].dt.dayofweek

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    df["is_peak_hour"] = (
        df["order_hour"].between(12, 14) |
        df["order_hour"].between(18, 21)
    ).astype(int)

    df["courier_experience_log"] = np.log1p(
        df["courier_trips_completed"]
    )

    df["price_per_item"] = (
        df["order_subtotal"] / df["items_count"]
    )

    for col in CAT_COLS:
        df[col] = (
            df[col]
            .astype("string")
            .fillna("unknown")
            .astype(str)
        )

    return df[FEATURE_COLS]
