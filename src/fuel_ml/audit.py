

import pandas as pd
import numpy as np

# Run data-quality checks on training data (df) against the holdout set for leakage and unit issues.
def audit_data(df, holdout):
    print("\n========== DATASET INFORMATION ==========")
    print("Shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())
# 1. LEAKING COLUMN: columns in training data that are absent from holdout may leak future/target info.
    # 1. LEAKING COLUMN
    print("\n========== 1. LEAKAGE ==========")
    missing_from_holdout = [
        col for col in df.columns if col not in holdout.columns
    ]
    print("Columns missing from holdout:", missing_from_holdout)

    if "litres_from_tank_dip_next_day" in missing_from_holdout:
        print("Leakage candidate: litres_from_tank_dip_next_day")
        print("Correlation with target:",
              df["litres_from_tank_dip_next_day"].corr(
                  df["litres_per_day"]
              ))

    # 2. UNIT MIXUP
    print("\n========== 2. UNIT MIXUP ==========")
    numeric_cols = df.select_dtypes(include=np.number).columns

    for col in numeric_cols:
        print(f"\nColumn: {col}")
        print(df.groupby("zone")[col].agg(
            ["min", "mean", "median", "max"]
        ))

    # 3. SENTINEL VALUE
    print("\n========== 3. SENTINEL VALUE ==========")
    for col in numeric_cols:
        print(f"\n{col}")
        print(df[col].value_counts().head(5))

    # 4. DUPLICATES
    print("\n========== 4. DUPLICATE ROWS ==========")
    print("Extra duplicate rows:", df.duplicated().sum())

    # 5. STUCK SENSOR
    print("\n========== 5. STUCK SENSOR ==========")
    sorted_df = df.copy()
    sorted_df["date"] = pd.to_datetime(sorted_df["date"])
    sorted_df = sorted_df.sort_values("date")

    sensor_cols = [
        "highway_distance_km",
        "nearby_pumps",
        "price_rs",
        "trucks_passing",
        "temp_c",
        "staff"
    ]

    for col in sensor_cols:
        groups = sorted_df[col].ne(
            sorted_df[col].shift()
        ).cumsum()

        runs = sorted_df.groupby(groups).agg(
            value=(col, "first"),
            count=(col, "size"),
            start_date=("date", "min"),
            end_date=("date", "max")
        )

        print(f"\n{col}:")
        print(runs.sort_values("count", ascending=False).head(5))

    # 6. TARGET TYPOS
    print("\n========== 6. TARGET TYPOS ==========")
    print(
        df["litres_per_day"]
        .sort_values(ascending=False)
        .head(30)
    )

    # 7. SPELLING VARIANTS
    print("\n========== 7. SPELLING VARIANTS ==========")
    for col in df.select_dtypes(include="object").columns:
        print(f"\n{col}:")
        print(df[col].value_counts())


if __name__ == "__main__":
    train = pd.read_csv("data/raw/train.csv")
    holdout = pd.read_csv("data/raw/holdout_features.csv")

    audit_data(train, holdout)
