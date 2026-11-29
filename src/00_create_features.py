
from pathlib import Path

import numpy as np
import pandas as pd
import holidays


ROOT = Path(__file__).resolve().parents[1]

RAW_LOAD = ROOT / "data/raw/PJME_hourly.csv"

PROCESSED = ROOT / "data/processed"

OUTPUT = PROCESSED / "pjme_features.csv"

METADATA = PROCESSED / "imputation_metadata.csv"

TEST_START = pd.Timestamp("2015-04-10 20:00:00")

# Preserve the duplicate choices verified in V1.
DUPLICATE_CHOICES = {
    pd.Timestamp("2014-11-02 02:00:00"): 23755.0,
    pd.Timestamp("2015-11-01 02:00:00"): 21567.0,
    pd.Timestamp("2016-11-06 02:00:00"): 20795.0,
    pd.Timestamp("2017-11-05 02:00:00"): 21236.0,
}


def main():

    print("=" * 65)
    print("CREATE OFFICIAL PJME FEATURES")
    print("=" * 65)

    PROCESSED.mkdir(
        parents=True,
        exist_ok=True
    )

    # =============================================
    # 1. READ ORIGINAL DATA
    # =============================================

    raw = pd.read_csv(RAW_LOAD)

    raw["Datetime"] = pd.to_datetime(
        raw["Datetime"],
        errors="raise"
    )

    raw = raw.rename(
        columns={"PJME_MW": "MW"}
    )

    raw = raw.set_index("Datetime")[["MW"]]

    raw["MW"] = pd.to_numeric(
        raw["MW"],
        errors="raise"
    )

    assert np.isfinite(raw["MW"]).all()

    raw = raw.sort_index()

    duplicate_times = raw.index[
        raw.index.duplicated(keep=False)
    ].unique()

    duplicate_extra_rows = int(
        raw.index.duplicated(keep="first").sum()
    )

    assert duplicate_extra_rows == 4

    assert set(duplicate_times) == set(
        DUPLICATE_CHOICES
    )

    # Keep the same observed values as V1.
    df = raw.loc[
        ~raw.index.duplicated(keep="first")
    ].copy()

    for timestamp, value in DUPLICATE_CHOICES.items():

        candidates = raw.loc[
            timestamp,
            "MW"
        ].to_numpy()

        assert value in candidates

        df.loc[timestamp, "MW"] = value

    # =============================================
    # 2. CAUSAL MISSING VALUE HANDLING
    # =============================================

    full_range = pd.date_range(
        df.index.min(),
        df.index.max(),
        freq="h",
        name="Datetime"
    )

    df = df.reindex(full_range)

    missing = df["MW"].isna()

    timestamps = pd.Series(
        df.index,
        index=df.index
    )

    source_timestamp = (
        timestamps.where(~missing).ffill()
    )

    # Only previous observations are used.
    df["MW"] = df["MW"].ffill()

    assert not df["MW"].isna().any()

    assert (
        source_timestamp <= timestamps
    ).all()

    assert int(missing.sum()) == 30

    # =============================================
    # 3. TARGET METADATA
    # =============================================

    metadata = pd.DataFrame(
        index=df.index
    )

    metadata["target_imputed"] = missing

    metadata["duplicate_timestamp"] = (
        df.index.isin(duplicate_times)
    )

    metadata["source_timestamp"] = (
        source_timestamp
    )

    metadata["eligible_target"] = (
        ~metadata["target_imputed"]
        & ~metadata["duplicate_timestamp"]
    )

    metadata["eligible_evaluation"] = (
        metadata["eligible_target"]
    )

    metadata["split"] = np.where(
        metadata.index < TEST_START,
        "Train",
        "Test"
    )

    # =============================================
    # 4. CALENDAR FEATURES
    # =============================================

    df["hour"] = df.index.hour

    df["dayofweek"] = df.index.dayofweek

    df["month"] = df.index.month

    df["is_weekend"] = (
        df.index.dayofweek >= 5
    ).astype(int)

    # =============================================
    # 5. LAG AND ROLLING FEATURES
    # =============================================

    df["lag_1"] = df["MW"].shift(1)

    df["lag_24"] = df["MW"].shift(24)

    df["lag_168"] = df["MW"].shift(168)

    past = df["MW"].shift(1)

    df["rolling_mean_24"] = (
        past.rolling(24).mean()
    )

    df["rolling_mean_168"] = (
        past.rolling(168).mean()
    )

    # =============================================
    # 6. CYCLICAL FEATURES
    # =============================================

    df["hour_sin"] = np.sin(
        2 * np.pi * df.index.hour / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df.index.hour / 24
    )

    df["month_sin"] = np.sin(
        2 * np.pi * df.index.month / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df.index.month / 12
    )

    df["dow_sin"] = np.sin(
        2 * np.pi * df.index.dayofweek / 7
    )

    df["dow_cos"] = np.cos(
        2 * np.pi * df.index.dayofweek / 7
    )

    df["rolling_std_24"] = (
        past.rolling(24).std()
    )

    df["rolling_std_168"] = (
        past.rolling(168).std()
    )

    # =============================================
    # 7. HOLIDAY FEATURES
    # =============================================

    years = range(
        df.index.year.min(),
        df.index.year.max() + 1
    )

    us_holidays = holidays.US(years=years)

    df["is_holiday"] = np.isin(
        df.index.date,
        list(us_holidays.keys())
    ).astype(int)

    # Remove initial rows without enough history.
    df = df.dropna()

    df.index.name = "Datetime"

    metadata = metadata.reindex(df.index)

    # =============================================
    # 8. VALIDATION
    # =============================================

    assert df.shape == (145224, 19)

    assert df.index.is_monotonic_increasing

    assert not df.index.has_duplicates

    assert not df.isna().any().any()

    assert np.isfinite(
        df.to_numpy(dtype=float)
    ).all()

    train = df.index < TEST_START

    test = df.index >= TEST_START

    assert int(train.sum()) == 116179

    assert int(test.sum()) == 29045

    train_eligible = int(
        metadata.loc[
            train, "eligible_target"
        ].sum()
    )

    test_eligible = int(
        metadata.loc[
            test, "eligible_target"
        ].sum()
    )

    assert train_eligible == 116151

    assert test_eligible == 29039

    # =============================================
    # 9. SAVE OFFICIAL DATA
    # =============================================

    df.to_csv(OUTPUT)

    metadata.to_csv(METADATA)

    print("\n===== DATASET SUMMARY =====")

    print("Total rows:", len(df))
    print("Columns:", len(df.columns))
    print("Features:", len(df.columns) - 1)
    print("Missing hours filled:", int(missing.sum()))
    print("Duplicate timestamps:", duplicate_extra_rows)

    print("\n===== TRAIN / TEST =====")

    print("Train rows:", int(train.sum()))
    print("Eligible Train targets:", train_eligible)

    print("Test rows:", int(test.sum()))
    print("Eligible Test targets:", test_eligible)

    print("\n===== EXCLUDED TEST TARGETS =====")

    print(
        metadata.loc[
            test & ~metadata["eligible_target"]
        ].to_string()
    )

    print("\n===== FILES SAVED =====")

    print(OUTPUT)
    print(METADATA)

    print("\nSTATUS: PASS")
    print("Raw data preserved.")


if __name__ == "__main__":
    main()
