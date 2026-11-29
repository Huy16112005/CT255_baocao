
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"

TEST_START = pd.Timestamp("2015-04-10 20:00:00")

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation"
]

DUPLICATE_CHOICES = {
    pd.Timestamp("2014-11-02 02:00:00"): 23755.0,
    pd.Timestamp("2015-11-01 02:00:00"): 21567.0,
    pd.Timestamp("2016-11-06 02:00:00"): 20795.0,
    pd.Timestamp("2017-11-05 02:00:00"): 21236.0
}


def read_data(path):

    df = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True
    )

    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "Datetime"

    return df


def same_values(a, b):

    return (
        a.shape == b.shape
        and np.allclose(
            a.to_numpy(dtype=float),
            b.to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-7
        )
    )


def main():

    started = time.perf_counter()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        default="TN02_R02"
    )

    args = parser.parse_args()

    out = ROOT / "reports/TN02" / args.run_id

    if out.exists():
        raise FileExistsError(out)

    checks = []

    def check(code, name, passed, detail=""):

        status = "PASS" if passed else "FAIL"

        checks.append({
            "check_id": code,
            "check_name": name,
            "status": status,
            "detail": detail
        })

        print(f"[{status}] {code} - {name}")

    def note(code, name, status, detail):

        checks.append({
            "check_id": code,
            "check_name": name,
            "status": status,
            "detail": detail
        })

        print(f"[{status}] {code} - {name}")

    print("=" * 65)
    print("VERIFY OFFICIAL DATA")
    print("=" * 65)

    # ==========================================
    # 1. READ DATA
    # ==========================================

    raw = read_data(
        ROOT / "data/raw/PJME_hourly.csv"
    ).rename(columns={"PJME_MW": "MW"})

    base = read_data(
        DATA / "pjme_features.csv"
    )

    weather = read_data(
        DATA / "pjme_features_weather.csv"
    )

    metadata = read_data(
        DATA / "imputation_metadata.csv"
    )

    weather_meta = read_data(
        DATA / "weather_metadata.csv"
    )

    weather_raw = read_data(
        ROOT / "data/raw/pjme_weather_hourly.csv"
    )[WEATHER_VARS]

    weather_audited = read_data(
        ROOT / "data/raw/weather_audit"
        / "TN02_WEATHER_R01"
        / "weather_mean_before_imputation.csv"
    )[WEATHER_VARS]

    # ==========================================
    # 2. DATA QUALITY AND SPLIT
    # ==========================================

    check(
        "DQ01", "Base shape",
        base.shape == (145224, 19)
    )

    check(
        "DQ02", "Weather shape",
        weather.shape == (145223, 23)
    )

    for name, df in [
        ("Base", base),
        ("Weather", weather)
    ]:

        check(
            f"DQ_{name}_TIME",
            f"{name} continuous hourly index",
            df.index.equals(
                pd.date_range(
                    df.index.min(),
                    df.index.max(),
                    freq="h",
                    name="Datetime"
                )
            )
        )

        check(
            f"DQ_{name}_VALUES",
            f"{name} finite values",
            np.isfinite(
                df.to_numpy(dtype=float)
            ).all()
        )

    check(
        "DL01",
        "Chronological Train/Test split",
        int((base.index < TEST_START).sum()) == 116179
        and int((weather.index < TEST_START).sum()) == 116178
        and int((base.index >= TEST_START).sum()) == 29045
        and int((weather.index >= TEST_START).sum()) == 29045
    )

    check(
        "ALIGN01",
        "Aligned Base and Weather timestamps",
        weather.index.equals(base.index[1:])
    )

    check(
        "ALIGN02",
        "Common feature values identical",
        same_values(
            base.reindex(weather.index),
            weather[base.columns]
        )
    )

    # ==========================================
    # 3. INDEPENDENT LOAD RECONSTRUCTION
    # ==========================================

    duplicate_times = raw.index[
        raw.index.duplicated(keep=False)
    ].unique()

    check(
        "LOAD01",
        "Original duplicate timestamps",
        set(duplicate_times) == set(DUPLICATE_CHOICES)
        and int(raw.index.duplicated().sum()) == 4
    )

    observed = raw.sort_index()

    observed = observed.loc[
        ~observed.index.duplicated(keep="first"),
        ["MW"]
    ].copy()

    for ts, value in DUPLICATE_CHOICES.items():

        if value not in raw.loc[ts, "MW"].to_numpy():
            raise ValueError(
                f"Invalid duplicate choice: {ts}"
            )

        observed.loc[ts, "MW"] = value

    full_index = pd.date_range(
        observed.index.min(),
        observed.index.max(),
        freq="h",
        name="Datetime"
    )

    hourly = observed.reindex(full_index)

    missing = hourly["MW"].isna()

    clock = pd.Series(
        full_index,
        index=full_index
    )

    source = clock.where(~missing).ffill()

    load = hourly["MW"].ffill()

    check(
        "DL04_A",
        "Forward Fill reconstruction",
        same_values(
            base["MW"],
            load.reindex(base.index)
        )
    )

    check(
        "DL04_B",
        "No future load imputation source",
        bool((source <= clock).all())
        and int(missing.sum()) == 30
    )

    # ==========================================
    # 4. VERIFY LAG AND ROLLING
    # ==========================================

    for lag in [1, 24, 168]:

        expected = load.shift(lag).reindex(
            base.index
        )

        src = source.shift(lag).reindex(
            base.index
        )

        cutoff = pd.Series(
            base.index - pd.Timedelta(hours=1),
            index=base.index
        )

        check(
            f"DL02_{lag}",
            f"lag_{lag} values and source time",
            same_values(
                base[f"lag_{lag}"],
                expected
            )
            and bool((src <= cutoff).all())
        )

    for window in [24, 168]:

        past = load.shift(1)

        for stat in ["mean", "std"]:

            col = f"rolling_{stat}_{window}"

            expected = getattr(
                past.rolling(window),
                stat
            )().reindex(base.index)

            check(
                f"DL03_{stat}_{window}",
                f"{col} uses past observations",
                same_values(base[col], expected)
                and bool((source <= clock).all())
            )

    # ==========================================
    # 5. VERIFY TARGET MASK
    # ==========================================

    check(
        "MASK01",
        "Metadata aligned with Base",
        metadata.index.equals(base.index)
        and not metadata.isna().any().any()
    )

    expected_imputed = missing.reindex(
        base.index
    )

    expected_duplicate = base.index.isin(
        duplicate_times
    )

    expected_eligible = (
        ~expected_imputed
        & ~expected_duplicate
    )

    check(
        "MASK02",
        "Imputed target flags",
        np.array_equal(
            metadata["target_imputed"].to_numpy(),
            expected_imputed.to_numpy()
        )
    )

    check(
        "MASK03",
        "Duplicate target flags",
        np.array_equal(
            metadata["duplicate_timestamp"].to_numpy(),
            expected_duplicate
        )
    )

    check(
        "MASK04",
        "Target eligibility",
        np.array_equal(
            metadata["eligible_target"].to_numpy(),
            expected_eligible.to_numpy()
        )
        and np.array_equal(
            metadata["eligible_evaluation"].to_numpy(),
            expected_eligible.to_numpy()
        )
    )

    check(
        "MASK05",
        "Load source timestamps",
        np.array_equal(
            pd.to_datetime(
                metadata["source_timestamp"]
            ).to_numpy(),
            source.reindex(base.index).to_numpy()
        )
    )

    datasets = []

    for name, df in [
        ("Base", base),
        ("Weather", weather)
    ]:

        meta = metadata.reindex(df.index)

        train = df.index < TEST_START
        test = df.index >= TEST_START

        datasets.append({
            "dataset": name,
            "total_rows": len(df),
            "features": len(df.columns) - 1,
            "train_rows": int(train.sum()),
            "eligible_train": int(
                meta.loc[train, "eligible_target"].sum()
            ),
            "test_rows": int(test.sum()),
            "eligible_test": int(
                meta.loc[test, "eligible_target"].sum()
            )
        })

    datasets = pd.DataFrame(datasets)

    check(
        "MASK06",
        "Expected eligible target counts",
        datasets["eligible_train"].tolist()
        == [116151, 116150]
        and datasets["eligible_test"].tolist()
        == [29039, 29039]
    )

    # ==========================================
    # 6. VERIFY WEATHER FEATURES
    # ==========================================

    check(
        "DL05_A",
        "Weather reproduction without interpolation",
        weather_raw.index.equals(
            weather_audited.index
        )
        and not weather_audited.isna().any().any()
        and same_values(
            weather_raw,
            weather_audited
        )
    )

    expected_source = (
        weather.index - pd.Timedelta(hours=2)
    )

    check(
        "DL05_B",
        "Weather provenance aligned",
        weather_meta.index.equals(weather.index)
        and np.array_equal(
            pd.to_datetime(
                weather_meta["weather_source_est"]
            ).to_numpy(),
            expected_source.to_numpy()
        )
        and np.array_equal(
            pd.to_datetime(
                weather_meta["weather_source_utc"]
            ).to_numpy(),
            (
                expected_source
                + pd.Timedelta(hours=5)
            ).to_numpy()
        )
    )

    for variable in WEATHER_VARS:

        expected = weather_audited.loc[
            expected_source,
            variable
        ].copy()

        expected.index = weather.index

        check(
            f"DL05_{variable}",
            f"{variable}_lag2",
            same_values(
                weather[f"{variable}_lag2"],
                expected
            )
        )

    # ==========================================
    # 7. TIMEZONE ASSUMPTION
    # ==========================================

    # UTC conversion under two assumed
    # PJME offsets: EST (-5) and EDT (-4).
    weather_utc = (
        expected_source + pd.Timedelta(hours=5)
    )

    for offset in [-5, -4]:

        assumed_target_utc = (
            weather.index
            - pd.Timedelta(hours=offset)
        )

        cutoff = (
            assumed_target_utc
            - pd.Timedelta(hours=1)
        )

        future_count = int(
            (weather_utc > cutoff).sum()
        )

        check(
            f"DL10_OFFSET_{offset}",
            f"Weather cutoff under UTC{offset}",
            future_count == 0,
            f"Future source rows: {future_count}"
        )

    note(
        "DL10_LIMITATION",
        "Exact PJME timezone and DST convention",
        "REVIEW",
        "Conservative lag2 policy verified under "
        "assumed offsets. Physical time mapping and "
        "duplicate hour ordering remain unresolved."
    )

    # ==========================================
    # 8. MODEL PIPELINE STATUS
    # ==========================================

    for code, name in [
        ("DL06", "Scaling"),
        ("DL07", "LSTM windows"),
        ("DL08", "SARIMA one-step forecasting"),
        ("DL09", "Hyperparameter selection")
    ]:

        note(
            code,
            name,
            "PENDING_MODEL_UPDATE",
            "Previous code inspected. Official target "
            "mask must be applied and verified in "
            "updated model scripts."
        )

    # ==========================================
    # 9. SAVE REPORT
    # ==========================================

    result = pd.DataFrame(checks)

    failed = int(
        (result["status"] == "FAIL").sum()
    )

    passed = int(
        (result["status"] == "PASS").sum()
    )

    excluded = metadata.loc[
        ~metadata["eligible_target"]
    ].copy()

    test_mask = metadata.loc[
        metadata.index >= TEST_START
    ].copy()

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    result.to_csv(
        out / "checks.csv",
        index=False
    )

    datasets.to_csv(
        out / "dataset_summary.csv",
        index=False
    )

    excluded.to_csv(
        out / "excluded_targets.csv"
    )

    test_mask.to_csv(
        out / "evaluation_mask.csv"
    )

    summary = {
        "run_id": args.run_id,
        "status": (
            "PASS_DATA_CHECKS"
            if failed == 0
            else "FAIL"
        ),
        "passed_checks": passed,
        "failed_checks": failed,
        "excluded_train_targets": int(
            (excluded.index < TEST_START).sum()
        ),
        "excluded_test_targets": int(
            (excluded.index >= TEST_START).sum()
        ),
        "eligible_test_targets": int(
            test_mask["eligible_evaluation"].sum()
        ),
        "DL10_status": "REVIEW_LIMITATION",
        "model_pipeline_status": "PENDING_UPDATE",
        "weather_lag_hours": 2,
        "runtime_seconds": (
            time.perf_counter() - started
        ),
        "limitations": [
            "PJME timezone convention not fully established.",
            "Duplicate hour ordering unresolved.",
            "Lag2 checked under assumed fixed offsets.",
            "ERA5 retrospective availability not verified.",
            "Target mask not yet applied in model scripts.",
            "No model retraining performed."
        ]
    }

    (out / "summary.json").write_text(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n===== DATASET SUMMARY =====")
    print(datasets.to_string(index=False))

    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=4))

    print("\n===== REPORT FILES =====")

    for path in sorted(out.iterdir()):
        print(path.name)

    print("\nOutput:", out)
    print("Source data unchanged.")
    print("No models retrained.")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
