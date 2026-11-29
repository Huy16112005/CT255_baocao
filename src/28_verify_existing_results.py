
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

TUNED = ROOT / "reports/test_tuned"
WEATHER = ROOT / "reports/test_weather"

TN02 = ROOT / "reports/TN02/TN02_R01"

DATA = ROOT / "data/processed/pjme_features.csv"

TEST_START = pd.Timestamp("2015-04-10 20:00:00")

N_TEST = 29045
SEEDS = list(range(1, 11))

METRICS = ["MAE", "RMSE", "MAPE (%)"]

EXPECTED_RUNS = 61
EXPECTED_PREDICTIONS = EXPECTED_RUNS * N_TEST

SCENARIOS = [
    "S0_Full",
    "S1_Observed_Target",
    "S2_No_Direct_Leakage",
    "S3_No_Imputed_Dependency"
]

verification = []
results = []
runs = []


# =====================================================
# 1. COMMON FUNCTIONS
# =====================================================

def read_csv(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def evaluate(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError("Prediction length mismatch")

    if not np.isfinite(actual).all():
        raise ValueError("Invalid actual values")

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid predicted values")

    error = actual - predicted
    mask = actual != 0

    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAPE (%)": float(
            np.mean(
                np.abs(error[mask] / actual[mask])
            ) * 100
        )
    }


def add_check(name, status, detail):

    verification.append({
        "check": name,
        "status": status,
        "detail": detail
    })


def add_run(
    experiment,
    model,
    condition,
    seed,
    df,
    prediction_col,
    original
):

    df = df.copy()

    df["Datetime"] = pd.to_datetime(
        df["Datetime"]
    )

    df = df.sort_values("Datetime")

    run_id = (
        f"{experiment}_{model}_"
        f"{condition}_seed{seed}"
    )

    if len(df) != N_TEST:
        raise ValueError(
            f"{run_id}: invalid row count {len(df)}"
        )

    if df["Datetime"].duplicated().any():
        raise ValueError(
            f"{run_id}: duplicate timestamps"
        )

    runs.append({
        "experiment": experiment,
        "model": model,
        "condition": condition,
        "seed": seed,
        "run_id": run_id,
        "data": df[
            ["Datetime", "actual_MW", prediction_col]
        ].rename(
            columns={prediction_col: "predicted_MW"}
        ),
        "original": original
    })


# =====================================================
# 2. LOAD SARIMA
# =====================================================

def load_sarima():

    folder = TUNED / "sarima"

    pred = read_csv(
        folder / "pred_sarima.csv"
    )

    metrics = read_csv(
        folder / "metrics_sarima.csv"
    )

    assert len(metrics) == 1

    add_run(
        "4.2",
        "SARIMA",
        "Base",
        0,
        pred,
        "predicted_MW",
        metrics.iloc[0]
    )


# =====================================================
# 3. LOAD XGBOOST AND LSTM BASE
# =====================================================

def load_tuned(model):

    name = model.lower()
    folder = TUNED / name

    pred = read_csv(
        folder / f"pred_{name}_all_runs.csv"
    )

    metrics = read_csv(
        folder / f"metrics_{name}.csv"
    )

    assert len(metrics) == 10

    assert set(metrics["seed"]) == set(SEEDS)

    assert not metrics["seed"].duplicated().any()

    for seed in SEEDS:

        original = metrics.loc[
            metrics["seed"] == seed
        ].iloc[0]

        add_run(
            "4.2",
            model,
            "Base",
            seed,
            pred,
            f"pred_seed_{seed}",
            original
        )

        # Verify individual prediction file
        individual = read_csv(
            folder / f"pred_{name}_seed_{seed}.csv"
        )

        individual["Datetime"] = pd.to_datetime(
            individual["Datetime"]
        )

        combined = pred.copy()

        combined["Datetime"] = pd.to_datetime(
            combined["Datetime"]
        )

        individual = individual.sort_values(
            "Datetime"
        )

        combined = combined.sort_values(
            "Datetime"
        )

        assert len(individual) == N_TEST

        assert np.array_equal(
            individual["Datetime"].to_numpy(),
            combined["Datetime"].to_numpy()
        )

        assert np.allclose(
            individual["actual_MW"],
            combined["actual_MW"],
            rtol=0,
            atol=1e-8
        )

        assert np.allclose(
            individual["predicted_MW"],
            combined[f"pred_seed_{seed}"],
            rtol=0,
            atol=1e-8
        )

    add_check(
        f"4.2_{model}_individual_files",
        "PASS",
        "10 individual prediction files match combined file"
    )


# =====================================================
# 4. LOAD WEATHER EXPERIMENTS
# =====================================================

def load_weather(model):

    name = model.lower()
    folder = WEATHER / name

    pred = read_csv(
        folder / f"pred_{name}_weather_all_runs.csv"
    )

    metrics = read_csv(
        folder / f"metrics_{name}_weather.csv"
    )

    assert len(metrics) == 20
    assert len(pred) == 20 * N_TEST

    assert not metrics.duplicated(
        ["condition", "seed"]
    ).any()

    assert set(metrics["condition"]) == {
        "Base", "Weather"
    }

    for condition in ["Base", "Weather"]:

        selected = metrics.loc[
            metrics["condition"] == condition
        ]

        assert set(selected["seed"]) == set(SEEDS)

        for seed in SEEDS:

            subset = pred.loc[
                (pred["condition"] == condition)
                & (pred["seed"] == seed)
            ]

            original = selected.loc[
                selected["seed"] == seed
            ].iloc[0]

            add_run(
                "4.3",
                model,
                condition,
                seed,
                subset,
                "predicted_MW",
                original
            )

            # LSTM also has individual files
            if model == "LSTM":

                path = (
                    folder / "predictions"
                    / f"pred_{condition.lower()}_seed_{seed}.csv"
                )

                individual = read_csv(path)

                individual["Datetime"] = pd.to_datetime(
                    individual["Datetime"]
                )

                subset = subset.copy()

                subset["Datetime"] = pd.to_datetime(
                    subset["Datetime"]
                )

                individual = individual.sort_values(
                    "Datetime"
                )

                subset = subset.sort_values(
                    "Datetime"
                )

                assert len(individual) == N_TEST

                assert np.array_equal(
                    individual["Datetime"].to_numpy(),
                    subset["Datetime"].to_numpy()
                )

                assert np.allclose(
                    individual["actual_MW"],
                    subset["actual_MW"],
                    rtol=0,
                    atol=1e-8
                )

                assert np.allclose(
                    individual["predicted_MW"],
                    subset["predicted_MW"],
                    rtol=0,
                    atol=1e-8
                )

    add_check(
        f"4.3_{model}_runs",
        "PASS",
        "20 runs; Base and Weather; seeds 1-10"
    )


# =====================================================
# 5. BUILD SENSITIVITY SCENARIOS
# =====================================================

def build_scenarios(test_index):

    affected = read_csv(
        TN02 / "affected_timestamps.csv"
    )

    affected["timestamp"] = pd.to_datetime(
        affected["timestamp"]
    )

    affected = affected.loc[
        affected["split"] == "Test"
    ]

    def timestamps(impact_type):

        return pd.DatetimeIndex(
            affected.loc[
                affected["impact_type"] == impact_type,
                "timestamp"
            ].unique()
        )

    targets = timestamps(
        "interpolated_target"
    )

    direct = timestamps(
        "direct_future_load_feature"
    ).union(
        timestamps("lstm_window_future_dependency")
    )

    dependent = timestamps(
        "lstm_window_imputed_dependency"
    ).union(
        timestamps("any_imputed_load_feature")
    )

    excluded = {
        "S0_Full": pd.DatetimeIndex([]),

        "S1_Observed_Target":
            targets,

        "S2_No_Direct_Leakage":
            targets.union(direct),

        "S3_No_Imputed_Dependency":
            targets.union(direct).union(dependent)
    }

    masks = {}
    scenario_rows = []
    excluded_rows = []

    for scenario, removed in excluded.items():

        mask = ~test_index.isin(removed)

        masks[scenario] = mask

        scenario_rows.append({
            "scenario": scenario,
            "original_rows": len(test_index),
            "excluded_rows": int((~mask).sum()),
            "remaining_rows": int(mask.sum()),
            "remaining_percent": float(
                mask.mean() * 100
            )
        })

        for ts in test_index[~mask]:

            excluded_rows.append({
                "scenario": scenario,
                "timestamp": str(ts)
            })

    return (
        masks,
        pd.DataFrame(scenario_rows),
        pd.DataFrame(excluded_rows)
    )


# =====================================================
# 6. VERIFY AND RECALCULATE METRICS
# =====================================================

def verify_runs(test, masks):

    expected_index = test.index
    expected_actual = test["MW"].to_numpy(
        dtype=float
    )

    for run in runs:

        df = run["data"]
        original = run["original"]

        idx = pd.DatetimeIndex(
            df["Datetime"]
        )

        if not idx.equals(expected_index):

            raise ValueError(
                f"{run['run_id']}: timestamp mismatch"
            )

        actual = df["actual_MW"].to_numpy(
            dtype=float
        )

        predicted = df["predicted_MW"].to_numpy(
            dtype=float
        )

        if not np.allclose(
            actual,
            expected_actual,
            rtol=0,
            atol=1e-8
        ):

            raise ValueError(
                f"{run['run_id']}: actual MW mismatch"
            )

        recalculated = evaluate(
            actual,
            predicted
        )

        # Compare stored and recalculated metrics
        for metric in METRICS:

            stored = float(original[metric])

            computed = recalculated[metric]

            difference = abs(stored - computed)

            passed = np.isclose(
                stored,
                computed,
                rtol=1e-8,
                atol=1e-5
            )

            verification.append({
                "check": "metric_recalculation",
                "run_id": run["run_id"],
                "metric": metric,
                "stored_value": stored,
                "recalculated_value": computed,
                "absolute_difference": difference,
                "status": (
                    "PASS" if passed else "FAIL"
                )
            })

        # Sensitivity scenarios
        for scenario, mask in masks.items():

            scores = evaluate(
                actual[mask],
                predicted[mask]
            )

            results.append({
                "experiment": run["experiment"],
                "model": run["model"],
                "condition": run["condition"],
                "seed": run["seed"],
                "run_id": run["run_id"],
                "scenario": scenario,
                "test_rows": int(mask.sum()),
                **scores
            })

        print(
            f"[OK] {run['run_id']} | "
            f"MAE={recalculated['MAE']:.6f} | "
            f"RMSE={recalculated['RMSE']:.6f} | "
            f"MAPE={recalculated['MAPE (%)']:.6f}%"
        )


# =====================================================
# 7. SUMMARY STATISTICS
# =====================================================

def summarize(results_df):

    rows = []

    group_cols = [
        "experiment",
        "model",
        "condition",
        "scenario"
    ]

    for keys, group in results_df.groupby(
        group_cols,
        sort=False
    ):

        experiment, model, condition, scenario = keys

        for metric in METRICS:

            values = group[metric]

            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            outliers = (
                (values < lower)
                | (values > upper)
            )

            rows.append({
                "experiment": experiment,
                "model": model,
                "condition": condition,
                "scenario": scenario,
                "metric": metric,
                "n_runs": len(group),
                "test_rows": int(
                    group["test_rows"].iloc[0]
                ),
                "mean": float(values.mean()),
                "std": (
                    float(values.std(ddof=1))
                    if len(values) > 1
                    else np.nan
                ),
                "min": float(values.min()),
                "q1": q1,
                "median": float(values.median()),
                "q3": q3,
                "max": float(values.max()),
                "iqr": iqr,
                "outlier_count": int(
                    outliers.sum()
                )
            })

    return pd.DataFrame(rows)


# =====================================================
# 8. SENSITIVITY COMPARISON
# =====================================================

def compare_scenarios(summary):

    rows = []

    group_cols = [
        "experiment",
        "model",
        "condition",
        "metric"
    ]

    for keys, group in summary.groupby(
        group_cols,
        sort=False
    ):

        experiment, model, condition, metric = keys

        full = group.loc[
            group["scenario"] == "S0_Full",
            "mean"
        ].iloc[0]

        for _, row in group.iterrows():

            value = row["mean"]

            rows.append({
                "experiment": experiment,
                "model": model,
                "condition": condition,
                "metric": metric,
                "scenario": row["scenario"],
                "test_rows": row["test_rows"],
                "original_mean": full,
                "scenario_mean": value,
                "absolute_change": value - full,
                "relative_change_percent": (
                    (value - full) / full * 100
                    if full != 0
                    else np.nan
                )
            })

    return pd.DataFrame(rows)


# =====================================================
# 9. WEATHER IMPROVEMENT
# =====================================================

def weather_improvement(summary):

    rows = []

    data = summary.loc[
        summary["experiment"] == "4.3"
    ]

    for model in ["XGBoost", "LSTM"]:

        for scenario in SCENARIOS:

            for metric in METRICS:

                selected = data.loc[
                    (data["model"] == model)
                    & (data["scenario"] == scenario)
                    & (data["metric"] == metric)
                ]

                base = selected.loc[
                    selected["condition"] == "Base",
                    "mean"
                ].iloc[0]

                weather = selected.loc[
                    selected["condition"] == "Weather",
                    "mean"
                ].iloc[0]

                rows.append({
                    "model": model,
                    "scenario": scenario,
                    "metric": metric,
                    "base_mean": base,
                    "weather_mean": weather,
                    "absolute_improvement": (
                        base - weather
                    ),
                    "improvement_percent": (
                        (base - weather) / base * 100
                    )
                })

    return pd.DataFrame(rows)


# =====================================================
# 10. MODEL COMPARISON
# =====================================================

def model_comparison(summary):

    rows = []

    data = summary.loc[
        summary["experiment"] == "4.2"
    ]

    for scenario in SCENARIOS:

        for metric in METRICS:

            selected = data.loc[
                (data["scenario"] == scenario)
                & (data["metric"] == metric)
            ]

            selected = selected.sort_values("mean")

            for rank, (_, row) in enumerate(
                selected.iterrows(),
                start=1
            ):

                rows.append({
                    "scenario": scenario,
                    "metric": metric,
                    "rank": rank,
                    "model": row["model"],
                    "mean": row["mean"],
                    "std": row["std"]
                })

    return pd.DataFrame(rows)


# =====================================================
# 11. PAIRED WEATHER COMPARISON
# =====================================================

def paired_weather(results_df):

    rows = []

    data = results_df.loc[
        results_df["experiment"] == "4.3"
    ]

    for keys, group in data.groupby(
        ["model", "scenario", "seed"]
    ):

        model, scenario, seed = keys

        base = group.loc[
            group["condition"] == "Base"
        ].iloc[0]

        weather = group.loc[
            group["condition"] == "Weather"
        ].iloc[0]

        for metric in METRICS:

            rows.append({
                "model": model,
                "scenario": scenario,
                "seed": seed,
                "metric": metric,
                "base": base[metric],
                "weather": weather[metric],
                "difference": (
                    base[metric] - weather[metric]
                ),
                "improvement_percent": (
                    (base[metric] - weather[metric])
                    / base[metric] * 100
                )
            })

    return pd.DataFrame(rows)


# =====================================================
# 12. MAIN
# =====================================================

def main():

    start = time.perf_counter()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        default="KT01_R01"
    )

    args = parser.parse_args()

    out = ROOT / "reports/KT01" / args.run_id

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("KT01 - VERIFY EXISTING RESULTS")
    print("=" * 70)

    data = pd.read_csv(
        DATA,
        index_col=0,
        parse_dates=True
    ).sort_index()

    test = data.loc[
        data.index >= TEST_START
    ]

    assert len(test) == N_TEST
    assert test.index.is_unique

    # Load all existing predictions
    load_sarima()

    load_tuned("XGBoost")
    load_tuned("LSTM")

    load_weather("XGBoost")
    load_weather("LSTM")

    total_predictions = sum(
        len(run["data"])
        for run in runs
    )

    assert len(runs) == EXPECTED_RUNS

    assert total_predictions == (
        EXPECTED_PREDICTIONS
    )

    assert len({
        run["run_id"]
        for run in runs
    }) == EXPECTED_RUNS

    add_check(
        "total_runs",
        "PASS",
        str(len(runs))
    )

    add_check(
        "total_predictions",
        "PASS",
        str(total_predictions)
    )

    masks, scenarios, excluded = (
        build_scenarios(test.index)
    )

    print("\n===== SCENARIOS =====")

    print(
        scenarios.to_string(index=False)
    )

    print("\n===== VERIFY EACH RUN =====")

    verify_runs(test, masks)

    add_check(
        "test_timestamps_and_actual_values",
        "PASS",
        "All 61 runs match official Base Test"
    )

    results_df = pd.DataFrame(results)

    assert len(results_df) == 61 * 4

    verification_df = pd.DataFrame(
        verification
    )

    summary = summarize(results_df)

    sensitivity = compare_scenarios(summary)

    improvement = weather_improvement(summary)

    ranking = model_comparison(summary)

    paired = paired_weather(results_df)

    # Compare aggregate statistics from saved metrics
    aggregate_rows = []

    for keys, group in results_df.loc[
        results_df["scenario"] == "S0_Full"
    ].groupby(
        ["experiment", "model", "condition"]
    ):

        experiment, model, condition = keys

        selected_runs = [
            run for run in runs
            if run["experiment"] == experiment
            and run["model"] == model
            and run["condition"] == condition
        ]

        for metric in METRICS:

            stored = pd.Series([
                float(run["original"][metric])
                for run in selected_runs
            ])

            computed = group[metric]

            for statistic in [
                "mean", "std", "min",
                "median", "max"
            ]:

                if statistic == "std" and len(stored) == 1:
                    continue

                old = float(
                    getattr(stored, statistic)()
                )

                new = float(
                    getattr(computed, statistic)()
                )

                aggregate_rows.append({
                    "experiment": experiment,
                    "model": model,
                    "condition": condition,
                    "metric": metric,
                    "statistic": statistic,
                    "stored_metrics_statistic": old,
                    "recalculated_statistic": new,
                    "absolute_difference": abs(
                        old - new
                    ),
                    "status": (
                        "PASS"
                        if np.isclose(
                            old,
                            new,
                            rtol=1e-8,
                            atol=1e-5
                        )
                        else "FAIL"
                    )
                })

    aggregate_checks = pd.DataFrame(
        aggregate_rows
    )

    # Save output files
    outputs = {
        "verification_checks.csv":
            verification_df,

        "aggregate_checks.csv":
            aggregate_checks,

        "metrics_recalculated.csv":
            results_df,

        "summary_statistics.csv":
            summary,

        "scenario_counts.csv":
            scenarios,

        "excluded_timestamps.csv":
            excluded,

        "sensitivity_comparison.csv":
            sensitivity,

        "weather_improvement.csv":
            improvement,

        "model_ranking.csv":
            ranking,

        "paired_weather_results.csv":
            paired
    }

    for filename, frame in outputs.items():

        frame.to_csv(
            out / filename,
            index=False
        )

    failed = int(
        (verification_df["status"] == "FAIL").sum()
    )

    aggregate_failed = int(
        (aggregate_checks["status"] == "FAIL").sum()
    )

    metric_checks = verification_df.loc[
        verification_df["check"]
        == "metric_recalculation"
    ]

    elapsed = time.perf_counter() - start

    report = {
        "experiment": "KT01",
        "run_id": args.run_id,
        "total_runs": len(runs),
        "total_predictions": total_predictions,
        "test_rows_per_run": N_TEST,
        "metric_checks": len(metric_checks),
        "failed_checks": failed,
        "aggregate_failed_checks": aggregate_failed,
        "scenario_results": len(results_df),
        "runtime_seconds": elapsed,
        "status": (
            "PASS"
            if failed == 0 and aggregate_failed == 0
            else "REVIEW"
        ),
        "limitations": [
            "Existing predictions only.",
            "No model retraining.",
            "Sensitivity analysis does not remove training leakage.",
            "Weather interpolation provenance unresolved.",
            "SARIMA state propagation not corrected.",
            "Duplicate timestamp ambiguity not corrected.",
            "Word and published summary tables require separate comparison."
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

    # Terminal output
    print("\n" + "=" * 70)
    print("KT01 - SUMMARY")
    print("=" * 70)

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ))

    print("\n===== SCENARIO COUNTS =====")

    print(
        scenarios.to_string(index=False)
    )

    print("\n===== ORIGINAL ACCURACY =====")

    print(
        summary.loc[
            summary["scenario"] == "S0_Full",
            [
                "experiment",
                "model",
                "condition",
                "metric",
                "mean",
                "std"
            ]
        ].to_string(index=False)
    )

    print("\n===== S2 SENSITIVITY =====")

    print(
        sensitivity.loc[
            sensitivity["scenario"]
            == "S2_No_Direct_Leakage"
        ].to_string(index=False)
    )

    print("\n===== S3 SENSITIVITY =====")

    print(
        sensitivity.loc[
            sensitivity["scenario"]
            == "S3_No_Imputed_Dependency"
        ].to_string(index=False)
    )

    print("\n===== WEATHER IMPROVEMENT =====")

    print(
        improvement.to_string(index=False)
    )

    print("\n===== MODEL RANKING =====")

    print(
        ranking.to_string(index=False)
    )

    print("\n===== FILES CREATED =====")

    for file in sorted(out.iterdir()):
        print(file.name)

    print("\nOutput:", out)

    print(
        "\nKT01 COMPLETED | "
        f"Runtime: {elapsed:.2f} seconds"
    )

    print("No source data modified.")
    print("No models retrained.")


if __name__ == "__main__":
    main()
