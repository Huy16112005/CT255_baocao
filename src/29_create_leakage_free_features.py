
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RAW_LOAD = ROOT / "data/raw/PJME_hourly.csv"

BASE_V1 = ROOT / "data/processed/pjme_features.csv"

WEATHER_V1 = (
    ROOT / "data/processed/pjme_features_weather.csv"
)

OUTPUT_DATA = ROOT / "data/processed/v2"

TEST_START = pd.Timestamp("2015-04-10 20:00:00")

LAGS = [1, 24, 168]

WINDOWS = [24, 168]

EXPECTED_TEST_ROWS = 29045


# =====================================================
# 1. LOAD DATA
# =====================================================

def load_data(path):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True
    )

    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "Datetime"

    return df


# =====================================================
# 2. RECONSTRUCT LOAD
# =====================================================

def reconstruct_load(raw):

    if "PJME_MW" in raw.columns:
        raw = raw.rename(
            columns={"PJME_MW": "MW"}
        )

    if "MW" not in raw.columns:
        raise ValueError("MW column not found")

    raw = raw[["MW"]].copy()

    raw["MW"] = pd.to_numeric(
        raw["MW"],
        errors="raise"
    )

    assert not raw.index.isna().any()
    assert np.isfinite(raw["MW"]).all()

    raw = raw.sort_index()

    duplicate_count = int(
        raw.index.duplicated(
            keep="first"
        ).sum()
    )

    duplicate_times = raw.index[
        raw.index.duplicated(keep=False)
    ].unique()

    raw = raw.loc[
        ~raw.index.duplicated(keep="first")
    ]

    full_index = pd.date_range(
        raw.index.min(),
        raw.index.max(),
        freq="h",
        name="Datetime"
    )

    hourly = raw.reindex(full_index)

    missing = hourly["MW"].isna()

    # Store timestamp of the actual observation
    # used for each reconstructed value.
    source_time = pd.Series(
        full_index,
        index=full_index
    ).where(~missing).ffill()

    # Causal imputation:
    # use past observations only.
    hourly["MW"] = hourly["MW"].ffill()

    assert not hourly["MW"].isna().any()

    current_time = pd.Series(
        full_index,
        index=full_index
    )

    assert (
        source_time <= current_time
    ).all()

    metadata = pd.DataFrame({
        "Datetime": full_index,
        "target_imputed": missing.to_numpy(),
        "source_timestamp": source_time.to_numpy(),
        "duplicate_timestamp": full_index.isin(
            duplicate_times
        )
    }).set_index("Datetime")

    metadata["source_age_hours"] = (
        (
            current_time
            - source_time
        ).dt.total_seconds() / 3600
    )

    metadata["split"] = np.where(
        metadata.index < TEST_START,
        "Train",
        "Test"
    )

    metadata["eligible_evaluation"] = (
        ~metadata["target_imputed"]
    )

    info = {
        "duplicate_extra_rows": duplicate_count,
        "missing_hours": int(missing.sum()),
        "reconstructed_rows": len(hourly)
    }

    return hourly, metadata, info


# =====================================================
# 3. REBUILD LOAD FEATURES
# =====================================================

def rebuild_features(hourly, base_v1):

    features = hourly.copy()

    for lag in LAGS:

        features[f"lag_{lag}"] = (
            features["MW"].shift(lag)
        )

    for window in WINDOWS:

        previous = features["MW"].shift(1)

        features[f"rolling_mean_{window}"] = (
            previous.rolling(window).mean()
        )

        features[f"rolling_std_{window}"] = (
            previous.rolling(window).std()
        )

    # Keep the original calendar features unchanged.
    # These features do not depend on imputed load.
    load_columns = list(features.columns)

    calendar_columns = [
        col for col in base_v1.columns
        if col not in load_columns
    ]

    features = features.reindex(
        base_v1.index
    )

    for col in calendar_columns:

        features[col] = base_v1[col]

    # Preserve the original feature order.
    features = features[
        base_v1.columns
    ]

    assert features.index.equals(
        base_v1.index
    )

    assert features.shape == base_v1.shape

    assert not features.isna().any().any()

    assert np.isfinite(
        features.to_numpy(dtype=float)
    ).all()

    return features


# =====================================================
# 4. BUILD WEATHER V2
# =====================================================

def rebuild_weather(base_v2, weather_v1):

    weather_columns = [
        col for col in weather_v1.columns
        if col not in base_v2.columns
    ]

    assert len(weather_columns) == 4

    weather_v2 = base_v2.reindex(
        weather_v1.index
    ).copy()

    # Preserve weather features for a controlled
    # comparison of load imputation methods.
    for col in weather_columns:

        weather_v2[col] = weather_v1[col]

    weather_v2 = weather_v2[
        weather_v1.columns
    ]

    assert weather_v2.index.equals(
        weather_v1.index
    )

    assert weather_v2.shape == weather_v1.shape

    assert not weather_v2.isna().any().any()

    assert np.isfinite(
        weather_v2.to_numpy(dtype=float)
    ).all()

    return weather_v2, weather_columns


# =====================================================
# 5. VERIFY CAUSAL FEATURES
# =====================================================

def audit_features(
    hourly,
    metadata,
    base_v2
):

    checks = []

    def add(name, passed, detail):

        checks.append({
            "check": name,
            "status": (
                "PASS" if passed else "FAIL"
            ),
            "detail": detail
        })

    source = metadata["source_timestamp"]

    current = pd.Series(
        metadata.index,
        index=metadata.index
    )

    cutoff = current - pd.Timedelta(hours=1)

    add(
        "target_imputation_causal",
        bool((source <= current).all()),
        "Imputation source is not in the future"
    )

    for lag in LAGS:

        expected = hourly["MW"].shift(
            lag
        ).reindex(base_v2.index)

        actual = base_v2[f"lag_{lag}"]

        mismatch = int(
            (
                ~np.isclose(
                    actual,
                    expected,
                    rtol=0,
                    atol=1e-8
                )
            ).sum()
        )

        lag_source = source.shift(lag)

        valid = lag_source.notna()

        future_count = int(
            (
                lag_source[valid]
                > cutoff[valid]
            ).sum()
        )

        add(
            f"lag_{lag}_values",
            mismatch == 0,
            f"Mismatch rows: {mismatch}"
        )

        add(
            f"lag_{lag}_causality",
            future_count == 0,
            f"Future source rows: {future_count}"
        )

    for window in WINDOWS:

        past = hourly["MW"].shift(1)

        for statistic in ["mean", "std"]:

            name = (
                f"rolling_{statistic}_{window}"
            )

            rolling = past.rolling(window)

            expected = getattr(
                rolling,
                statistic
            )().reindex(base_v2.index)

            mismatch = int(
                (
                    ~np.isclose(
                        base_v2[name],
                        expected,
                        rtol=0,
                        atol=1e-8
                    )
                ).sum()
            )

            add(
                name,
                mismatch == 0,
                f"Mismatch rows: {mismatch}"
            )

        # Every rolling window ends at t-1.
        # Since all reconstructed observations use
        # source timestamps <= their own timestamps,
        # no rolling window can use a source after t-1.
        latest_source = source.shift(1)

        valid = latest_source.notna()

        future_count = int(
            (
                latest_source[valid]
                > cutoff[valid]
            ).sum()
        )

        add(
            f"rolling_{window}_causality",
            future_count == 0,
            f"Future source rows: {future_count}"
        )

    return pd.DataFrame(checks)


# =====================================================
# 6. COMPARE V1 AND V2
# =====================================================

def compare_versions(
    old,
    new,
    dataset_name
):

    assert old.index.equals(new.index)

    rows = []

    for col in old.columns:

        a = old[col].to_numpy(dtype=float)
        b = new[col].to_numpy(dtype=float)

        difference = np.abs(a - b)

        changed = ~np.isclose(
            a,
            b,
            rtol=0,
            atol=1e-8
        )

        for split in ["Train", "Test"]:

            if split == "Train":
                mask = old.index < TEST_START
            else:
                mask = old.index >= TEST_START

            rows.append({
                "dataset": dataset_name,
                "feature": col,
                "split": split,
                "total_rows": int(mask.sum()),
                "changed_rows": int(
                    changed[mask].sum()
                ),
                "changed_percent": float(
                    changed[mask].mean() * 100
                ),
                "max_absolute_difference": float(
                    difference[mask].max()
                ),
                "mean_absolute_difference": float(
                    difference[mask].mean()
                )
            })

    return pd.DataFrame(rows)


# =====================================================
# 7. DATASET SUMMARY
# =====================================================

def dataset_summary(
    df,
    metadata,
    name
):

    meta = metadata.reindex(df.index)

    train = df.index < TEST_START
    test = df.index >= TEST_START

    train_imputed = int(
        meta.loc[
            train,
            "target_imputed"
        ].sum()
    )

    test_imputed = int(
        meta.loc[
            test,
            "target_imputed"
        ].sum()
    )

    return {
        "dataset": name,
        "total_rows": len(df),
        "columns": len(df.columns),
        "features": len(df.columns) - 1,
        "train_rows": int(train.sum()),
        "test_rows": int(test.sum()),
        "train_imputed_targets": train_imputed,
        "test_imputed_targets": test_imputed,
        "observed_train_targets": (
            int(train.sum()) - train_imputed
        ),
        "eligible_test_rows": (
            int(test.sum()) - test_imputed
        ),
        "missing_cells": int(
            df.isna().sum().sum()
        ),
        "duplicate_timestamps": int(
            df.index.duplicated().sum()
        ),
        "start": str(df.index.min()),
        "end": str(df.index.max())
    }


# =====================================================
# 8. MAIN
# =====================================================

def main():

    start = time.perf_counter()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        default="TN02_FIX_R01"
    )

    args = parser.parse_args()

    out = (
        ROOT / "reports/TN02"
        / args.run_id
    )

    base_path = (
        OUTPUT_DATA / "pjme_features_v2.csv"
    )

    weather_path = (
        OUTPUT_DATA
        / "pjme_features_weather_v2.csv"
    )

    metadata_path = (
        OUTPUT_DATA
        / "imputation_metadata_v2.csv"
    )

    # Protect existing datasets and audit results.
    for path in [
        base_path,
        weather_path,
        metadata_path,
        out
    ]:

        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    print("=" * 70)
    print("TN02 - CAUSAL LOAD IMPUTATION")
    print("=" * 70)

    raw = load_data(RAW_LOAD)

    base_v1 = load_data(BASE_V1)

    weather_v1 = load_data(WEATHER_V1)

    # Reconstruct load using past information.
    hourly, metadata, info = (
        reconstruct_load(raw)
    )

    print("\n===== RAW LOAD =====")

    print(json.dumps(
        info,
        indent=2
    ))

    assert info["missing_hours"] == 30

    assert info["duplicate_extra_rows"] == 4

    # Confirm reconstruction of V1 before comparing V2.
    reconstructed_v1 = (
        raw.rename(
            columns={"PJME_MW": "MW"}
        )[["MW"]]
        .sort_index()
    )

    reconstructed_v1 = reconstructed_v1.loc[
        ~reconstructed_v1.index.duplicated(
            keep="first"
        )
    ]

    reconstructed_v1 = (
        reconstructed_v1
        .reindex(hourly.index)
        .interpolate(method="linear")
        .reindex(base_v1.index)
    )

    assert np.allclose(
        reconstructed_v1["MW"],
        base_v1["MW"],
        rtol=0,
        atol=1e-8
    ), "Cannot reproduce original V1 load"

    # Rebuild Base and Weather.
    base_v2 = rebuild_features(
        hourly,
        base_v1
    )

    weather_v2, weather_columns = (
        rebuild_weather(
            base_v2,
            weather_v1
        )
    )

    assert len(base_v2) == 145224

    assert len(weather_v2) == 145223

    assert len(
        base_v2.loc[
            base_v2.index >= TEST_START
        ]
    ) == EXPECTED_TEST_ROWS

    assert len(
        weather_v2.loc[
            weather_v2.index >= TEST_START
        ]
    ) == EXPECTED_TEST_ROWS

    # Verify alignment.
    aligned_base = base_v2.reindex(
        weather_v2.index
    )

    assert np.allclose(
        aligned_base.to_numpy(dtype=float),
        weather_v2[
            base_v2.columns
        ].to_numpy(dtype=float),
        rtol=0,
        atol=1e-8
    )

    # Verify observed targets were not changed.
    base_meta = metadata.reindex(
        base_v2.index
    )

    observed = ~base_meta["target_imputed"]

    assert np.allclose(
        base_v1.loc[observed, "MW"],
        base_v2.loc[observed, "MW"],
        rtol=0,
        atol=1e-8
    )

    # Verify causal load features.
    checks = audit_features(
        hourly,
        metadata,
        base_v2
    )

    print("\n===== CAUSALITY CHECKS =====")

    print(
        checks.to_string(index=False)
    )

    failed = int(
        (checks["status"] == "FAIL").sum()
    )

    if failed > 0:

        raise RuntimeError(
            f"{failed} causality checks failed"
        )

    # Compare V1 and V2.
    comparison = pd.concat([
        compare_versions(
            base_v1,
            base_v2,
            "Base"
        ),
        compare_versions(
            weather_v1,
            weather_v2,
            "Weather"
        )
    ], ignore_index=True)

    # Dataset summary.
    datasets = pd.DataFrame([
        dataset_summary(
            base_v2,
            metadata,
            "Base V2"
        ),
        dataset_summary(
            weather_v2,
            metadata,
            "Weather V2"
        )
    ])

    assert (
        datasets["eligible_test_rows"] == 29042
    ).all()

    # Imputed load comparison.
    imputed = metadata.loc[
        metadata["target_imputed"]
    ].copy()

    linear = (
        raw.rename(
            columns={"PJME_MW": "MW"}
        )[["MW"]]
        .sort_index()
    )

    linear = linear.loc[
        ~linear.index.duplicated(keep="first")
    ]

    linear = (
        linear.reindex(hourly.index)
        .interpolate(method="linear")
    )

    imputed["MW_v1_linear"] = (
        linear.loc[imputed.index, "MW"]
    )

    imputed["MW_v2_ffill"] = (
        hourly.loc[imputed.index, "MW"]
    )

    imputed["absolute_difference_MW"] = (
        (
            imputed["MW_v1_linear"]
            - imputed["MW_v2_ffill"]
        ).abs()
    )

    # Evaluation mask:
    # Keep hourly sequence but exclude imputed targets
    # when calculating official test metrics.
    evaluation_mask = metadata.reindex(
        base_v2.index
    ).loc[
        lambda x: x.index >= TEST_START
    ].copy()

    evaluation_mask = evaluation_mask[[
        "target_imputed",
        "duplicate_timestamp",
        "eligible_evaluation"
    ]]

    # Create output directories only after checks.
    OUTPUT_DATA.mkdir(
        parents=True,
        exist_ok=True
    )

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    # Save datasets.
    base_v2.to_csv(base_path)

    weather_v2.to_csv(weather_path)

    metadata.to_csv(metadata_path)

    # Save audit outputs.
    checks.to_csv(
        out / "causality_checks.csv",
        index=False
    )

    comparison.to_csv(
        out / "feature_changes.csv",
        index=False
    )

    datasets.to_csv(
        out / "dataset_summary.csv",
        index=False
    )

    imputed.to_csv(
        out / "imputation_comparison.csv"
    )

    evaluation_mask.to_csv(
        out / "evaluation_mask.csv"
    )

    elapsed = time.perf_counter() - start

    report = {
        "run_id": args.run_id,
        "status": "PASS_LOAD_CAUSALITY",
        "imputation_method": "forward_fill",
        "missing_load_hours": info[
            "missing_hours"
        ],
        "duplicate_extra_rows": info[
            "duplicate_extra_rows"
        ],
        "base_rows": len(base_v2),
        "weather_rows": len(weather_v2),
        "test_rows": EXPECTED_TEST_ROWS,
        "observed_test_targets": 29042,
        "causality_checks": len(checks),
        "failed_causality_checks": failed,
        "weather_features": weather_columns,
        "runtime_seconds": elapsed,
        "limitations": [
            "Weather features preserved from V1.",
            "Weather interpolation provenance unresolved.",
            "Duplicate timestamp and DST policy unchanged.",
            "Training target exclusion must be implemented in model scripts.",
            "Evaluation mask must be applied when calculating metrics.",
            "No model retraining performed."
        ]
    }

    with open(
        out / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=4
        )

    # Terminal output.
    print("\n===== DATASET SUMMARY =====")

    print(
        datasets.to_string(index=False)
    )

    print("\n===== IMPUTED TEST TARGETS =====")

    print(
        imputed.loc[
            imputed["split"] == "Test",
            [
                "source_timestamp",
                "MW_v1_linear",
                "MW_v2_ffill",
                "absolute_difference_MW"
            ]
        ].to_string()
    )

    print("\n===== CHANGED FEATURES =====")

    print(
        comparison.loc[
            comparison["changed_rows"] > 0
        ].to_string(index=False)
    )

    print("\n===== SUMMARY =====")

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ))

    print("\n===== DATASETS CREATED =====")

    print(base_path)
    print(weather_path)
    print(metadata_path)

    print("\n===== REPORT FILES =====")

    for path in sorted(out.iterdir()):

        print(path.name)

    print("\nOutput:", out)

    print(
        f"\nCOMPLETED | Runtime: {elapsed:.2f}s"
    )

    print("Original datasets preserved.")
    print("No models retrained.")


if __name__ == "__main__":
    main()
