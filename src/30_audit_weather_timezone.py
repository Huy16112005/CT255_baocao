
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

TEST_START = pd.Timestamp(
    "2015-04-10 20:00:00"
)

RAW_LOAD = (
    ROOT / "data/raw/PJME_hourly.csv"
)

RAW_WEATHER_V1 = (
    ROOT / "data/raw/pjme_weather_hourly.csv"
)

BASE_V1 = (
    ROOT / "data/processed/pjme_features.csv"
)

WEATHER_V1 = (
    ROOT / "data/processed/pjme_features_weather.csv"
)

TIMEZONE = "America/New_York"


# =====================================================
# 1. LOAD ORIGINAL WEATHER SCRIPT
# =====================================================

def load_weather_module():

    path = ROOT / "src/07_add_weather.py"

    spec = importlib.util.spec_from_file_location(
        "original_weather",
        path
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


def read_data(path):

    df = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True
    )

    df.index = pd.DatetimeIndex(df.index)

    df.index.name = "Datetime"

    return df


# =====================================================
# 2. DOWNLOAD WEATHER BEFORE INTERPOLATION
# =====================================================

def download_weather(module, cache):

    frames = []

    for name, (lat, lon) in module.LOCATIONS.items():

        path = cache / f"{name}.csv"

        if path.exists():

            print(
                f"Using cached weather: {name}",
                flush=True
            )

            frame = read_data(path)

        else:

            frame = module.download_one_location(
                name,
                lat,
                lon
            )

            frame.index.name = "Datetime"

            frame.to_csv(path)

            time.sleep(1)

        frames.append(frame[module.WEATHER_VARS])

    weather = pd.concat(
        frames,
        axis=1,
        keys=module.LOCATIONS.keys()
    )

    mean = pd.DataFrame(
        index=weather.index
    )

    coverage_rows = []

    for variable in module.WEATHER_VARS:

        values = weather.xs(
            variable,
            axis=1,
            level=1
        )

        mean[variable] = values.mean(axis=1)

        for location in values.columns:

            coverage_rows.append({
                "location": location,
                "variable": variable,
                "available_rows": int(
                    values[location].notna().sum()
                ),
                "missing_rows": int(
                    values[location].isna().sum()
                )
            })

    continuous = pd.date_range(
        module.START_DATE,
        module.END_DATE + " 23:00:00",
        freq="h",
        name="Datetime"
    )

    mean = mean.reindex(continuous)

    mean.to_csv(
        cache / "weather_mean_before_imputation.csv"
    )

    return mean, pd.DataFrame(coverage_rows)


# =====================================================
# 3. REPRODUCE WEATHER V1
# =====================================================

def compare_weather(old, reconstructed):

    assert old.index.equals(
        reconstructed.index
    )

    rows = []

    for col in old.columns:

        a = old[col].to_numpy(dtype=float)

        b = reconstructed[col].to_numpy(dtype=float)

        match = np.isclose(
            a,
            b,
            rtol=1e-10,
            atol=1e-7,
            equal_nan=True
        )

        finite = (
            np.isfinite(a)
            & np.isfinite(b)
        )

        diff = np.abs(
            a[finite] - b[finite]
        )

        rows.append({
            "variable": col,
            "total_rows": len(a),
            "mismatch_rows": int(
                (~match).sum()
            ),
            "max_absolute_difference": (
                float(diff.max())
                if len(diff) else None
            )
        })

    return pd.DataFrame(rows)


# =====================================================
# 4. TRACE WEATHER INTERPOLATION
# =====================================================

def audit_interpolation(
    before,
    linear,
    base_index,
    weather_index
):

    rows = []

    timestamps = pd.Series(
        before.index,
        index=before.index
    )

    weather_set = set(weather_index)

    for variable in before.columns:

        observed = before[variable].notna()

        previous_source = (
            timestamps.where(observed).ffill()
        )

        next_source = (
            timestamps.where(observed).bfill()
        )

        missing = ~observed

        for ts in before.index[missing]:

            prediction_ts = (
                ts + pd.Timedelta(hours=1)
            )

            filled = bool(
                pd.notna(linear.loc[ts, variable])
            )

            has_future_source = bool(
                pd.notna(next_source.loc[ts])
                and next_source.loc[ts] > ts
            )

            used_in_model = (
                prediction_ts in weather_set
                and ts in base_index
            )

            # Forecast at t uses information
            # available no later than t-1.
            direct_future = (
                filled
                and has_future_source
                and used_in_model
            )

            rows.append({
                "variable": variable,
                "missing_timestamp": ts,
                "previous_source": (
                    previous_source.loc[ts]
                ),
                "future_source": (
                    next_source.loc[ts]
                ),
                "prediction_timestamp": prediction_ts,
                "linear_filled": filled,
                "used_in_model": used_in_model,
                "direct_future_dependency": direct_future,
                "split": (
                    "Train"
                    if prediction_ts < TEST_START
                    else "Test"
                )
            })

    columns = [
        "variable",
        "missing_timestamp",
        "previous_source",
        "future_source",
        "prediction_timestamp",
        "linear_filled",
        "used_in_model",
        "direct_future_dependency",
        "split"
    ]

    return pd.DataFrame(
        rows,
        columns=columns
    )


# =====================================================
# 5. CHECK LOCAL TIME LABELS
# =====================================================

def classify_local_time(index):

    idx = pd.DatetimeIndex(index)

    nonexistent = idx.tz_localize(
        TIMEZONE,
        ambiguous=True,
        nonexistent="NaT"
    ).isna()

    ambiguous = idx.tz_localize(
        TIMEZONE,
        ambiguous="NaT",
        nonexistent="shift_forward"
    ).isna()

    return np.select(
        [nonexistent, ambiguous],
        [
            "nonexistent_local_time",
            "ambiguous_local_time"
        ],
        default="normal_local_time"
    )


def audit_timezone(raw):

    observed = raw.index.unique().sort_values()

    expected = pd.date_range(
        observed.min(),
        observed.max(),
        freq="h"
    )

    missing = expected.difference(observed)

    duplicates = raw.index[
        raw.index.duplicated(keep=False)
    ].unique().sort_values()

    rows = []

    for issue, idx in [
        ("missing_hour", missing),
        ("duplicate_timestamp", duplicates)
    ]:

        classifications = classify_local_time(idx)

        for ts, classification in zip(
            idx,
            classifications
        ):

            rows.append({
                "timestamp": ts,
                "issue": issue,
                "classification_if_new_york": (
                    classification
                ),
                "split": (
                    "Train"
                    if ts < TEST_START
                    else "Test"
                )
            })

    return pd.DataFrame(rows)


# =====================================================
# 6. MAIN
# =====================================================

def main():

    started = time.perf_counter()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        default="TN02_WEATHER_R01"
    )

    args = parser.parse_args()

    out = (
        ROOT / "reports/TN02" / args.run_id
    )

    cache = (
        ROOT / "data/raw/weather_audit"
        / args.run_id
    )

    if out.exists():
        raise FileExistsError(out)

    cache.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("TN02 - WEATHER AND TIMEZONE AUDIT")
    print("=" * 70)

    module = load_weather_module()

    raw_load = read_data(RAW_LOAD)

    weather_old = read_data(RAW_WEATHER_V1)

    base = read_data(BASE_V1)

    weather_features = read_data(WEATHER_V1)

    # Download new observations using
    # the same original API configuration.
    before, coverage = download_weather(
        module,
        cache
    )

    print("\n===== MISSING BEFORE INTERPOLATION =====")

    print(
        before.isna().sum().to_string()
    )

    # Reconstruct the original preprocessing.
    linear = before.interpolate(
        method="time",
        limit=1,
        limit_area="inside"
    )

    reconstructed = linear.reindex(
        weather_old.index
    )[weather_old.columns]

    comparison = compare_weather(
        weather_old,
        reconstructed
    )

    print("\n===== WEATHER V1 REPRODUCTION =====")

    print(
        comparison.to_string(index=False)
    )

    raw_mismatch = int(
        comparison["mismatch_rows"].sum()
    )

    # Verify lagged weather features.
    lagged = (
        linear.reindex(base.index).shift(1)
    )

    lagged.columns = [
        f"{col}_lag1"
        for col in lagged.columns
    ]

    lagged = lagged.reindex(
        weather_features.index
    )

    lag_comparison = compare_weather(
        weather_features[lagged.columns],
        lagged
    )

    print("\n===== WEATHER FEATURE REPRODUCTION =====")

    print(
        lag_comparison.to_string(index=False)
    )

    feature_mismatch = int(
        lag_comparison["mismatch_rows"].sum()
    )

    # Trace newly downloaded missing observations.
    details = audit_interpolation(
        before,
        linear,
        base.index,
        weather_features.index
    )

    affected = details.loc[
        details["direct_future_dependency"]
    ].copy()

    print("\n===== POTENTIAL WEATHER LEAKAGE =====")

    if affected.empty:

        print(
            "No direct future dependencies "
            "found in reconstructed weather."
        )

    else:

        print(
            affected.to_string(index=False)
        )

    impact_rows = []

    for split in ["Train", "Test"]:

        part = affected.loc[
            affected["split"] == split
        ]

        impact_rows.append({
            "split": split,
            "affected_feature_cells": len(part),
            "affected_prediction_rows": int(
                part["prediction_timestamp"].nunique()
            )
        })

    impact = pd.DataFrame(impact_rows)

    print("\n===== WEATHER IMPACT =====")

    print(
        impact.to_string(index=False)
    )

    # Timezone label diagnostic only.
    timezone = audit_timezone(raw_load)

    print("\n===== DST / TIMEZONE DIAGNOSTIC =====")

    print(
        timezone.to_string(index=False)
    )

    print("\n===== DST SUMMARY =====")

    print(
        pd.crosstab(
            timezone["issue"],
            timezone["classification_if_new_york"]
        ).to_string()
    )

    # Save new audit outputs separately.
    out.mkdir(
        parents=True,
        exist_ok=False
    )

    coverage.to_csv(
        out / "location_coverage.csv",
        index=False
    )

    comparison.to_csv(
        out / "weather_reproduction.csv",
        index=False
    )

    lag_comparison.to_csv(
        out / "weather_feature_reproduction.csv",
        index=False
    )

    details.to_csv(
        out / "weather_missing_details.csv",
        index=False
    )

    affected.to_csv(
        out / "weather_future_dependencies.csv",
        index=False
    )

    impact.to_csv(
        out / "weather_impact_by_split.csv",
        index=False
    )

    timezone.to_csv(
        out / "timezone_issues.csv",
        index=False
    )

    missing_counts = {
        col: int(before[col].isna().sum())
        for col in before.columns
    }

    reproduction_pass = (
        raw_mismatch == 0
        and feature_mismatch == 0
    )

    if not reproduction_pass:

        weather_status = (
            "REVIEW_REPRODUCTION_MISMATCH"
        )

    elif len(affected) > 0:

        weather_status = (
            "FAIL_FUTURE_DEPENDENCY"
        )

    else:

        weather_status = (
            "PASS_RECONSTRUCTED_INTERPOLATION"
        )

    summary = {
        "run_id": args.run_id,
        "DL05_status": weather_status,
        "DL10_status": "REVIEW",
        "weather_reproduction_pass": (
            reproduction_pass
        ),
        "weather_rows": len(before),
        "missing_before_interpolation": (
            missing_counts
        ),
        "missing_after_interpolation": {
            col: int(linear[col].isna().sum())
            for col in linear.columns
        },
        "raw_weather_mismatch_cells": (
            raw_mismatch
        ),
        "weather_feature_mismatch_cells": (
            feature_mismatch
        ),
        "potential_future_feature_cells": (
            len(affected)
        ),
        "potential_future_prediction_rows": int(
            affected["prediction_timestamp"].nunique()
        ),
        "runtime_seconds": (
            time.perf_counter() - started
        ),
        "limitations": [
            "Weather was downloaded again from ERA5.",
            "Original pre-interpolation download is unavailable.",
            "Matching reconstructed values does not prove historical provenance.",
            "Per-location duplicate handling follows the original downloader.",
            "PJME timezone convention is not independently established.",
            "ERA5 retrospective data availability is not an operational weather forecast.",
            "No original data modified.",
            "No models retrained."
        ]
    }

    (out / "summary.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n===== SUMMARY =====")

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        )
    )

    print("\n===== OUTPUT FILES =====")

    for path in sorted(out.iterdir()):

        print(path.name)

    print("\nWeather cache:", cache)

    print("Reports:", out)

    print("\nCOMPLETED")

    print("Original datasets preserved.")

    print("No models retrained.")


if __name__ == "__main__":
    main()
