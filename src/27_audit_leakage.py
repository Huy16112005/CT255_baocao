
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RAW_LOAD = ROOT / "data/raw/PJME_hourly.csv"
RAW_WEATHER = ROOT / "data/raw/pjme_weather_hourly.csv"
BASE_FILE = ROOT / "data/processed/pjme_features.csv"
WEATHER_FILE = ROOT / "data/processed/pjme_features_weather.csv"

TEST_START = pd.Timestamp("2015-04-10 20:00:00")
HOUR = pd.Timedelta(hours=1)
LOOKBACK = 24

checks = []
details = []
impacts = []
affected_records = []


def add_check(code, name, status, evidence):
    checks.append({
        "check_id": code,
        "check_name": name,
        "status": status,
        "evidence": evidence
    })

    print(f"[{code}] {status}: {name}")
    print(f"  {evidence}")


def read_data(path):
    df = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True
    )
    return df.sort_index()


def split_name(ts):
    return "Test" if ts >= TEST_START else "Train"


def compare_values(a, b):
    return np.isclose(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        rtol=1e-9,
        atol=1e-8,
        equal_nan=True
    )


def record_impact(name, mask, index):
    mask = np.asarray(mask, dtype=bool)

    for split in ["Train", "Test"]:

        split_mask = (
            index < TEST_START
            if split == "Train"
            else index >= TEST_START
        )

        total = int(split_mask.sum())
        count = int((mask & split_mask).sum())

        impacts.append({
            "impact_type": name,
            "split": split,
            "total_rows": total,
            "affected_rows": count,
            "affected_percent": (
                count / total * 100
                if total else 0
            )
        })

    for ts in index[mask]:
        affected_records.append({
            "timestamp": str(ts),
            "split": split_name(ts),
            "impact_type": name
        })


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        default="TN02_R01"
    )

    args = parser.parse_args()

    out = ROOT / "reports/TN02" / args.run_id
    out.mkdir(parents=True, exist_ok=True)

    raw = read_data(RAW_LOAD)
    raw_weather = read_data(RAW_WEATHER)
    base = read_data(BASE_FILE)
    weather = read_data(WEATHER_FILE)

    raw = raw.rename(
        columns={"PJME_MW": "MW"}
    )

    idx = base.index

    print("=" * 65)
    print("TN02 - DATA LEAKAGE AUDIT")
    print("=" * 65)

    # =====================================================
    # DL01 - CHRONOLOGICAL SPLIT
    # =====================================================

    train = base.loc[base.index < TEST_START]
    test = base.loc[base.index >= TEST_START]

    weather_train = weather.loc[
        weather.index < TEST_START
    ]

    weather_test = weather.loc[
        weather.index >= TEST_START
    ]

    split_ok = (
        train.index.max() < test.index.min()
        and train.index.intersection(
            test.index
        ).empty
        and test.index.equals(weather_test.index)
        and len(test) == 29045
        and len(train) == 116179
        and len(weather_train) == 116178
        and base.index.is_unique
        and weather.index.is_unique
    )

    add_check(
        "DL01",
        "Chronological train/test split",
        "PASS" if split_ok else "FAIL",
        f"Base train={len(train)}, "
        f"Weather train={len(weather_train)}, "
        f"Test={len(test)}"
    )

    # =====================================================
    # RECONSTRUCT LOAD PREPROCESSING
    # =====================================================

    raw_unique = raw[
        ~raw.index.duplicated(keep="first")
    ]

    full_idx = pd.date_range(
        raw_unique.index.min(),
        raw_unique.index.max(),
        freq="h"
    )

    observed = raw_unique["MW"].reindex(
        full_idx
    )

    missing_mask = observed.isna()

    reconstructed = observed.interpolate(
        method="linear"
    )

    actual_matches = compare_values(
        reconstructed.reindex(idx),
        base["MW"]
    )

    print(
        "\nReconstructed MW mismatch:",
        int((~actual_matches).sum())
    )

    # For each load hour, record the latest observation
    # required to obtain its value.

    source_time = pd.Series(
        full_idx,
        index=full_idx
    ).where(observed.notna())

    previous_source = source_time.ffill()
    next_source = source_time.bfill()

    availability = source_time.copy()

    availability.loc[missing_mask] = (
        next_source.loc[missing_mask]
    )

    interpolated_hours = []

    for ts in full_idx[missing_mask]:

        prev_ts = previous_source.loc[ts]
        next_ts = next_source.loc[ts]

        interpolated_hours.append({
            "timestamp": str(ts),
            "split": split_name(ts),
            "previous_observation": str(prev_ts),
            "next_observation": str(next_ts),
            "previous_MW": (
                float(observed.loc[prev_ts])
                if pd.notna(prev_ts) else None
            ),
            "next_MW": (
                float(observed.loc[next_ts])
                if pd.notna(next_ts) else None
            ),
            "interpolated_MW": float(
                reconstructed.loc[ts]
            ),
            "uses_future": bool(
                pd.notna(next_ts) and next_ts > ts
            )
        })

    # =====================================================
    # DL02 - LAG FEATURES
    # =====================================================

    lag_mismatches = 0

    for lag in [1, 24, 168]:

        col = f"lag_{lag}"

        expected = reconstructed.shift(
            lag
        ).reindex(idx)

        matches = compare_values(
            expected,
            base[col]
        )

        lag_mismatches += int(
            (~matches).sum()
        )

    add_check(
        "DL02",
        "Lag feature reconstruction",
        "PASS" if lag_mismatches == 0 else "FAIL",
        f"Total mismatched lag values={lag_mismatches}; "
        "interpolation provenance checked separately"
    )

    # =====================================================
    # DL03 - ROLLING FEATURES
    # =====================================================

    rolling_mismatches = 0

    for window in [24, 168]:

        shifted = reconstructed.shift(1)

        expected_features = {
            f"rolling_mean_{window}":
                shifted.rolling(window).mean(),

            f"rolling_std_{window}":
                shifted.rolling(window).std()
        }

        for col, expected in expected_features.items():

            matches = compare_values(
                expected.reindex(idx),
                base[col]
            )

            rolling_mismatches += int(
                (~matches).sum()
            )

    add_check(
        "DL03",
        "Rolling feature reconstruction",
        "PASS" if rolling_mismatches == 0 else "FAIL",
        f"Total mismatched rolling values="
        f"{rolling_mismatches}; shift(1) verified"
    )

    # =====================================================
    # DL04 - LOAD INTERPOLATION IMPACT
    # =====================================================

    target_interpolated = idx.isin(
        full_idx[missing_mask]
    )

    future_input = np.zeros(
        len(idx),
        dtype=bool
    )

    imputed_input = np.zeros(
        len(idx),
        dtype=bool
    )

    cutoff = idx - HOUR

    # Identify whether any lag or rolling source
    # requires observations after forecast cutoff.

    feature_sources = {
        "lag_1": [1],
        "lag_24": [24],
        "lag_168": [168],
        "rolling_mean_24": range(1, 25),
        "rolling_std_24": range(1, 25),
        "rolling_mean_168": range(1, 169),
        "rolling_std_168": range(1, 169)
    }

    for feature, offsets in feature_sources.items():

        feature_future = np.zeros(
            len(idx),
            dtype=bool
        )

        feature_imputed = np.zeros(
            len(idx),
            dtype=bool
        )

        for offset in offsets:

            source_idx = idx - offset * HOUR

            is_imputed = (
                missing_mask.reindex(
                    source_idx,
                    fill_value=False
                ).to_numpy()
            )

            feature_imputed |= is_imputed

            if not is_imputed.any():
                continue

            positions = np.flatnonzero(
                is_imputed
            )

            available_at = availability.reindex(
                source_idx[positions]
            )

            violates = (
                available_at.to_numpy()
                > cutoff[positions].to_numpy()
            )

            bad_positions = positions[violates]

            feature_future[bad_positions] = True

            for p in bad_positions:

                details.append({
                    "timestamp": str(idx[p]),
                    "split": split_name(idx[p]),
                    "feature": feature,
                    "source_timestamp": str(
                        source_idx[p]
                    ),
                    "available_at": str(
                        availability.loc[source_idx[p]]
                    ),
                    "forecast_cutoff": str(cutoff[p])
                })

        future_input |= feature_future
        imputed_input |= feature_imputed

        record_impact(
            f"imputed_dependency_{feature}",
            feature_imputed,
            idx
        )

        record_impact(
            f"future_dependency_{feature}",
            feature_future,
            idx
        )

    record_impact(
        "interpolated_target",
        target_interpolated,
        idx
    )

    record_impact(
        "any_imputed_load_feature",
        imputed_input,
        idx
    )

    record_impact(
        "direct_future_load_feature",
        future_input,
        idx
    )

    # A window can contain an interpolated value without
    # requiring future data at the window's final cutoff.

    lstm_imputed = (
        pd.Series(
            imputed_input.astype(int),
            index=idx
        )
        .rolling(LOOKBACK, min_periods=1)
        .max()
        .astype(bool)
        .to_numpy()
    )

    # For one-hour isolated gaps, direct future access
    # at a window endpoint is captured by future_input.
    # Check older feature rows using the final cutoff.

    lstm_future = np.zeros(
        len(idx),
        dtype=bool
    )

    for row in details:

        feature_ts = pd.Timestamp(
            row["timestamp"]
        )

        available_at = pd.Timestamp(
            row["available_at"]
        )

        candidate_ends = pd.date_range(
            feature_ts,
            feature_ts + (LOOKBACK - 1) * HOUR,
            freq="h"
        )

        invalid_ends = candidate_ends[
            available_at > candidate_ends - HOUR
        ]

        positions = idx.get_indexer(
            invalid_ends
        )

        positions = positions[
            positions >= 0
        ]

        lstm_future[positions] = True

    record_impact(
        "lstm_window_imputed_dependency",
        lstm_imputed,
        idx
    )

    record_impact(
        "lstm_window_future_dependency",
        lstm_future,
        idx
    )

    record_impact(
        "xgboost_target_or_future_input",
        target_interpolated | future_input,
        idx
    )

    record_impact(
        "lstm_target_or_future_input",
        target_interpolated | lstm_future,
        idx
    )

    add_check(
        "DL04",
        "Two-sided load interpolation",
        "FAIL" if missing_mask.any() else "PASS",
        f"Interpolated hours={int(missing_mask.sum())}; "
        f"direct future input rows={int(future_input.sum())}; "
        f"reconstruction mismatch="
        f"{int((~actual_matches).sum())}"
    )

    # =====================================================
    # DL05 - WEATHER FEATURES
    # =====================================================

    weather_mismatches = 0

    weather_cols = [
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "precipitation"
    ]

    for col in weather_cols:

        expected = (
            raw_weather[col]
            .reindex(base.index)
            .shift(1)
            .reindex(weather.index)
        )

        matches = compare_values(
            expected,
            weather[f"{col}_lag1"]
        )

        weather_mismatches += int(
            (~matches).sum()
        )

    add_check(
        "DL05",
        "Weather interpolation and lag",
        "REVIEW" if weather_mismatches == 0 else "FAIL",
        f"Weather lag mismatch={weather_mismatches}. "
        "Saved raw weather is already interpolated. "
        "Original per-location observations unavailable."
    )

    # =====================================================
    # DL06 - SCALING
    # Static source review, not runtime verification.
    # =====================================================

    add_check(
        "DL06",
        "StandardScaler scope",
        "PASS_STATIC",
        "Scripts 20 and 23 fit scalers on Train; "
        "Validation/Test use transform only. "
        "Other tuning/default scripts require full review."
    )

    # =====================================================
    # DL07 - LSTM WINDOWS
    # =====================================================

    add_check(
        "DL07",
        "LSTM window alignment",
        "PASS_STATIC",
        "Scripts 20 and 23 exclude MW from features; "
        "windows end at target timestamp; "
        "lookback=24; preceding context=23 rows. "
        "Interpolated inputs assessed in DL04."
    )

    # =====================================================
    # DL08 - ONE-STEP FORECAST
    # =====================================================

    add_check(
        "DL08",
        "One-step forecasting protocol",
        "PASS_STATIC",
        "SARIMA script 18 uses fixed fitted parameters, "
        "apply(refit=False), dynamic=False. "
        "Past observed load is allowed in one-step "
        "evaluation; interpolated values remain a concern."
    )

    # =====================================================
    # DL09 - HYPERPARAMETER TUNING
    # =====================================================

    add_check(
        "DL09",
        "Hyperparameter selection",
        "REVIEW",
        "_tuning_shared.py separates Train/Validation/Test. "
        "Need verify full objective functions of "
        "scripts 10, 11 and 12."
    )

    # =====================================================
    # DL10 - TIMEZONE / DST
    # =====================================================

    duplicate_rows = raw[
        raw.index.duplicated(keep=False)
    ].copy()

    duplicate_rows.to_csv(
        out / "duplicate_load_values.csv"
    )

    add_check(
        "DL10",
        "Timezone and DST",
        "REVIEW",
        "Raw load has naive timestamps. "
        "Weather API requests America/New_York. "
        "Exact load timestamp convention unverified. "
        "DST dates are candidates, not confirmed causes."
    )

    # =====================================================
    # EXPORT RESULTS
    # =====================================================

    checks_df = pd.DataFrame(checks)
    impact_df = pd.DataFrame(impacts)

    checks_df.to_csv(
        out / "checks.csv",
        index=False
    )

    impact_df.to_csv(
        out / "impact_by_split.csv",
        index=False
    )

    pd.DataFrame(
        affected_records,
        columns=[
            "timestamp",
            "split",
            "impact_type"
        ]
    ).to_csv(
        out / "affected_timestamps.csv",
        index=False
    )

    pd.DataFrame(
        details,
        columns=[
            "timestamp",
            "split",
            "feature",
            "source_timestamp",
            "available_at",
            "forecast_cutoff"
        ]
    ).to_csv(
        out / "future_feature_details.csv",
        index=False
    )

    pd.DataFrame(
        interpolated_hours
    ).to_csv(
        out / "interpolated_load_hours.csv",
        index=False
    )

    summary = {
        "experiment": "TN02",
        "run_id": args.run_id,
        "test_start": str(TEST_START),
        "checks": checks,
        "impact_by_split": impacts,
        "interpolated_load_hours": len(
            interpolated_hours
        ),
        "load_reconstruction_mismatch": int(
            (~actual_matches).sum()
        ),
        "weather_lag_mismatch": weather_mismatches,
        "notes": [
            "Source data unchanged.",
            "Train includes validation in impact counts.",
            "Forecast cutoff is t-1 hour.",
            "Imputed dependency is not always future leakage.",
            "Interpolated targets are not measured ground truth.",
            "Weather interpolation provenance is unavailable.",
            "SARIMA state propagation requires separate review.",
            "PASS_STATIC denotes source-code review only.",
            "No models retrained."
        ]
    }

    with open(
        out / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 65)
    print("TONG HOP KIEM TRA TN02")
    print("=" * 65)

    print(
        checks_df[
            ["check_id", "check_name", "status"]
        ].to_string(index=False)
    )

    print("\n===== IMPACT BY SPLIT =====")

    print(
        impact_df.to_string(index=False)
    )

    print("\n===== INTERPOLATED LOAD HOURS =====")

    print(
        pd.DataFrame(
            interpolated_hours
        ).to_string(index=False)
    )

    print("\n===== FUTURE FEATURE DETAILS =====")

    print(
        pd.DataFrame(
            details
        ).to_string(index=False)
    )

    print("\n===== FILES CREATED =====")

    for file in sorted(out.iterdir()):
        print(file.name)

    print("\nOutput:", out)
    print("TN02 AUDIT COMPLETED")
    print("Khong thay doi du lieu goc.")
    print("Khong huan luyen lai mo hinh.")


if __name__ == "__main__":
    main()
