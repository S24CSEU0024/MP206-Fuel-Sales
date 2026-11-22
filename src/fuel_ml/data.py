


import pandas as pd
import numpy as np


def clean_data(df):
    df = df.copy()

    # 1. Remove exact duplicate rows
    df = df.drop_duplicates()

    # 2. Replace sentinel value with NaN
    df["highway_distance_km"] = (
        df["highway_distance_km"].replace(-999, np.nan)
    )

    # 3. Correct confirmed target scale errors
    # Use the tank-dip column only for identifying suspicious records.
    if (
        "litres_per_day" in df.columns
        and "litres_from_tank_dip_next_day" in df.columns
    ):
        ratio = (
            df["litres_per_day"]
            / df["litres_from_tank_dip_next_day"].replace(0, np.nan)
        )

        suspicious = (
            (df["litres_per_day"] > 50000)
            & ratio.between(8, 12)
        )

        df.loc[suspicious, "litres_per_day"] = (
            df.loc[suspicious, "litres_per_day"] / 10
        )

    # 4. Standardise categorical columns
    for col in ["ownership", "zone"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype("string")
                .str.strip()
                .str.lower()
            )

    # 5. Convert date column
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    # 6. Remove data leakage column
    df = df.drop(
        columns=["litres_from_tank_dip_next_day"],
        errors="ignore"
    )

    return df


if __name__ == "__main__":

    # Read original training data
    train = pd.read_csv("data/raw/train.csv")

    # Clean the data
    cleaned_train = clean_data(train)

    # Save cleaned dataset
    cleaned_train.to_csv(
        "data/processed/train_clean.csv",
        index=False
    )

    print("Data cleaning completed!")
    print("Original shape:", train.shape)
    print("Cleaned shape:", cleaned_train.shape)
    print("Remaining duplicates:", cleaned_train.duplicated().sum())
    print(
        "Remaining sentinel values:",
        (cleaned_train["highway_distance_km"] == -999).sum()
    )
    print(
        "Remaining suspicious targets:",
        (cleaned_train["litres_per_day"] > 50000).sum()
    )
    print("Saved: data/processed/train_clean.csv")
