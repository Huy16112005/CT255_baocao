"""
CT255 - Tong hop thuc nghiem doi chung
XGBoost va LSTM truoc va sau khi bo sung thoi tiet.

Khong huan luyen lai mo hinh.
Su dung ket qua cua 40 lan thuc nghiem.
"""

from pathlib import Path
from _tuning_shared import eligible_mask, evaluate

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==================================================
# 1. THIET LAP DUONG DAN
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

WEATHER_DIR = ROOT / "reports/test_weather"

XGB_DIR = WEATHER_DIR / "xgboost"

LSTM_DIR = WEATHER_DIR / "lstm"

OUT = WEATHER_DIR / "comparison"

MODELS = ["XGBoost", "LSTM"]

CONDITIONS = ["Base", "Weather"]

SEEDS = list(range(1, 11))

METRICS = ["MAE", "RMSE", "MAPE (%)"]

UNITS = ["MW", "MW", "%"]

LABELS = [
    "Không thời tiết",
    "Có thời tiết"
]

BASE_COLOR = "#4C78A8"

WEATHER_COLOR = "#59A14F"

MODEL_COLORS = [
    "#4C78A8",
    "#F28E2B"
]

TEST_SIZE = 29045

TEST_START = pd.Timestamp(
    "2015-04-10 20:00:00"
)

TEST_END = pd.Timestamp(
    "2018-08-03 00:00:00"
)


# ==================================================
# 2. DOC KET QUA THUC NGHIEM
# ==================================================

def load_metrics():

    xgb = pd.read_csv(
        XGB_DIR / "metrics_xgboost_weather.csv"
    )

    lstm = pd.read_csv(
        LSTM_DIR / "metrics_lstm_weather.csv"
    )

    required_columns = [
        "model",
        "condition",
        "seed",
        "n_features",
        "eligible_test_rows",
        "MAE",
        "RMSE",
        "MAPE (%)",
        "fit_seconds",
        "predict_seconds"
    ]

    frames = []

    for model, df in zip(
        MODELS, [xgb, lstm]
    ):

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:

            raise ValueError(
                f"{model} thieu cot: {missing}"
            )

        df = df[required_columns].copy()

        assert len(df) == 20
        assert (df['eligible_test_rows'] == 29039).all()

        assert not df.isna().any().any()

        assert set(df["model"]) == {model}

        assert set(df["condition"]) == set(
            CONDITIONS
        )

        assert not df.duplicated(
            ["condition", "seed"]
        ).any()

        for condition in CONDITIONS:

            subset = df[
                df["condition"] == condition
            ]

            assert len(subset) == 10

            assert set(subset["seed"]) == set(
                SEEDS
            )

            expected_features = (
                18 if condition == "Base"
                else 22
            )

            assert (
                subset["n_features"]
                == expected_features
            ).all()

        assert np.isfinite(
            df[
                METRICS + [
                    "fit_seconds",
                    "predict_seconds"
                ]
            ].to_numpy(dtype=float)
        ).all()

        frames.append(df)

    results = pd.concat(
        frames,
        ignore_index=True
    )

    assert len(results) == 40

    print("Da doc du 40 lan thuc nghiem.")

    return results


# ==================================================
# 3. KIEM TRA DU LIEU DU BAO TREN TAP TEST
# ==================================================

def validate_predictions(results):

    files = {
        "XGBoost":
            XGB_DIR /
            "pred_xgboost_weather_all_runs.csv",

        "LSTM":
            LSTM_DIR /
            "pred_lstm_weather_all_runs.csv"
    }

    reference_index = None
    reference_actual = None

    for model, file in files.items():

        df = pd.read_csv(
            file,
            parse_dates=["Datetime"]
        )

        assert len(df) == 20 * TEST_SIZE

        assert set(df["condition"]) == set(
            CONDITIONS
        )

        assert set(df["seed"]) == set(SEEDS)

        assert not df.duplicated(
            ["condition", "seed", "Datetime"]
        ).any()

        for condition in CONDITIONS:

            for seed in SEEDS:

                subset = df[
                    (df["condition"] == condition)
                    & (df["seed"] == seed)
                ].sort_values("Datetime")

                assert len(subset) == TEST_SIZE

                index = pd.DatetimeIndex(
                    subset["Datetime"]
                )

                assert index[0] == TEST_START

                assert index[-1] == TEST_END

                assert index.equals(
                    pd.date_range(
                        TEST_START,
                        TEST_END,
                        freq="h"
                    )
                )

                actual = subset[
                    "actual_MW"
                ].to_numpy(dtype=float)

                pred = subset[
                    "predicted_MW"
                ].to_numpy(dtype=float)

                assert np.isfinite(actual).all()
                assert np.isfinite(pred).all()

                if reference_index is None:

                    reference_index = index
                    reference_actual = actual

                else:

                    assert index.equals(
                        reference_index
                    )

                    np.testing.assert_allclose(
                        actual,
                        reference_actual,
                        rtol=0,
                        atol=1e-8
                    )

                # Verify the common official evaluation mask.
                mask = eligible_mask(index, evaluation=True)
                assert int(mask.sum()) == 29039
                assert np.array_equal(subset['eligible_evaluation'].to_numpy(), mask)
                scores = evaluate(actual, pred, eligible=mask)

                recorded = results[
                    (results["model"] == model)
                    & (
                        results["condition"]
                        == condition
                    )
                    & (results["seed"] == seed)
                ].iloc[0]

                assert int(recorded["eligible_test_rows"]) == 29039
                np.testing.assert_allclose(
                    [scores[m] for m in METRICS],
                    [recorded[m] for m in METRICS],
                    rtol=1e-5,
                    atol=1e-3
                )

        print(
            f"{model}: kiem tra du bao hop le."
        )

    print(
        "Tat ca 40 lan du bao su dung "
        "cung 29.045 moc thoi gian Test."
    )


# ==================================================
# 4. TONG HOP DO CHINH XAC
# ==================================================

def summarize_accuracy(results):

    rows = []

    for model in MODELS:

        for condition in CONDITIONS:

            subset = results[
                (results["model"] == model)
                & (
                    results["condition"]
                    == condition
                )
            ]

            row = {
                "model": model,
                "condition": condition,
                "n_runs": len(subset),
                "n_features": int(
                    subset["n_features"].iloc[0]
                )
            }

            for metric in METRICS:

                row[f"{metric}_mean"] = (
                    subset[metric].mean()
                )

                row[f"{metric}_std"] = (
                    subset[metric].std(ddof=1)
                )

                row[f"{metric}_min"] = (
                    subset[metric].min()
                )

                row[f"{metric}_max"] = (
                    subset[metric].max()
                )

                row[f"{metric}_median"] = (
                    subset[metric].median()
                )

            rows.append(row)

    accuracy = pd.DataFrame(rows)

    accuracy.to_csv(
        OUT / "accuracy_weather_comparison.csv",
        index=False
    )

    return accuracy


# ==================================================
# 5. TINH TY LE CAI THIEN
# ==================================================

def summarize_improvement(results):

    rows = []

    for model in MODELS:

        subset = results[
            results["model"] == model
        ]

        for metric in METRICS:

            paired = subset.pivot(
                index="seed",
                columns="condition",
                values=metric
            )

            base_mean = paired["Base"].mean()

            weather_mean = (
                paired["Weather"].mean()
            )

            reduction = (
                base_mean - weather_mean
            )

            improvement = (
                reduction / base_mean * 100
            )

            rows.append({
                "model": model,
                "metric": metric,
                "base_mean": base_mean,
                "weather_mean": weather_mean,
                "absolute_reduction": reduction,
                "improvement_percent": improvement,
                "improved_runs": int(
                    (
                        paired["Weather"]
                        < paired["Base"]
                    ).sum()
                ),
                "worsened_runs": int(
                    (
                        paired["Weather"]
                        > paired["Base"]
                    ).sum()
                ),
                "unchanged_runs": int(
                    (
                        paired["Weather"]
                        == paired["Base"]
                    ).sum()
                ),
                "total_runs": len(paired)
            })

    improvement = pd.DataFrame(rows)

    improvement.to_csv(
        OUT /
        "improvement_weather_comparison.csv",
        index=False
    )

    return improvement


# ==================================================
# 6. DOI SANH TUNG CAP SEED
# ==================================================

def summarize_paired(results):

    rows = []

    for model in MODELS:

        subset = results[
            results["model"] == model
        ]

        for metric in METRICS:

            paired = subset.pivot(
                index="seed",
                columns="condition",
                values=metric
            )

            for seed in SEEDS:

                base = paired.loc[
                    seed, "Base"
                ]

                weather = paired.loc[
                    seed, "Weather"
                ]

                rows.append({
                    "model": model,
                    "seed": seed,
                    "metric": metric,
                    "base": base,
                    "weather": weather,
                    "error_reduction":
                        base - weather,
                    "improvement_percent":
                        (base - weather)
                        / base * 100
                })

    paired_results = pd.DataFrame(rows)

    paired_results.to_csv(
        OUT / "paired_weather_comparison.csv",
        index=False
    )

    return paired_results


# ==================================================
# 7. SO SANH CHI PHI TINH TOAN
# ==================================================

def summarize_runtime(results):

    rows = []

    for model in MODELS:

        for condition in CONDITIONS:

            subset = results[
                (results["model"] == model)
                & (
                    results["condition"]
                    == condition
                )
            ]

            rows.append({
                "model": model,
                "condition": condition,
                "fit_mean":
                    subset["fit_seconds"].mean(),
                "fit_std":
                    subset["fit_seconds"].std(),
                "predict_mean":
                    subset["predict_seconds"].mean(),
                "predict_std":
                    subset["predict_seconds"].std()
            })

    runtime = pd.DataFrame(rows)

    runtime.to_csv(
        OUT / "runtime_weather_comparison.csv",
        index=False
    )

    changes = []

    for model in MODELS:

        subset = runtime[
            runtime["model"] == model
        ].set_index("condition")

        for metric in [
            "fit_mean",
            "predict_mean"
        ]:

            base = subset.loc[
                "Base", metric
            ]

            weather = subset.loc[
                "Weather", metric
            ]

            changes.append({
                "model": model,
                "metric": metric,
                "base_seconds": base,
                "weather_seconds": weather,
                "change_seconds": weather - base,
                "change_percent":
                    (weather - base)
                    / base * 100
            })

    changes = pd.DataFrame(changes)

    changes.to_csv(
        OUT / "runtime_weather_change.csv",
        index=False
    )

    return runtime, changes


# ==================================================
# 8. BIEU DO SO SANH DO CHINH XAC
# ==================================================

def plot_accuracy(accuracy):

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    x = np.arange(len(MODELS))

    width = 0.34

    for ax, metric, unit in zip(
        axes, METRICS, UNITS
    ):

        base = [
            accuracy.loc[
                (accuracy["model"] == model)
                & (
                    accuracy["condition"]
                    == "Base"
                ),
                f"{metric}_mean"
            ].iloc[0]
            for model in MODELS
        ]

        weather = [
            accuracy.loc[
                (accuracy["model"] == model)
                & (
                    accuracy["condition"]
                    == "Weather"
                ),
                f"{metric}_mean"
            ].iloc[0]
            for model in MODELS
        ]

        bars_base = ax.bar(
            x - width / 2,
            base,
            width,
            color=BASE_COLOR,
            label=LABELS[0]
        )

        bars_weather = ax.bar(
            x + width / 2,
            weather,
            width,
            color=WEATHER_COLOR,
            label=LABELS[1]
        )

        decimals = (
            4 if metric == "MAPE (%)" else 2
        )

        for bars in [
            bars_base, bars_weather
        ]:

            ax.bar_label(
                bars,
                labels=[
                    f"{bar.get_height():.{decimals}f}"
                    for bar in bars
                ],
                padding=3,
                fontsize=9
            )

        ax.set_title(metric)
        ax.set_ylabel(unit)

        ax.set_xticks(x)
        ax.set_xticklabels(MODELS)

        ax.set_ylim(
            0,
            max(base + weather) * 1.20
        )

        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=9)

    fig.suptitle(
        "So sánh độ chính xác XGBoost và LSTM "
        "trước và sau khi bổ sung thời tiết",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "accuracy_weather_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 9. BIEU DO TY LE CAI THIEN
# ==================================================

def plot_improvement(improvement):

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    x = np.arange(len(METRICS))

    width = 0.34

    all_values = []

    for i, model in enumerate(MODELS):

        values = [
            improvement.loc[
                (improvement["model"] == model)
                & (
                    improvement["metric"]
                    == metric
                ),
                "improvement_percent"
            ].iloc[0]
            for metric in METRICS
        ]

        all_values.extend(values)

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            color=MODEL_COLORS[i],
            label=model
        )

        ax.bar_label(
            bars,
            labels=[
                f"{v:.2f}%"
                for v in values
            ],
            padding=4
        )

    ax.set_xticks(x)
    ax.set_xticklabels(METRICS)

    ax.set_ylabel("Tỷ lệ cải thiện (%)")

    ax.set_title(
        "So sánh tỷ lệ cải thiện khi "
        "bổ sung đặc trưng thời tiết"
    )

    ax.set_ylim(
        min(0, min(all_values) * 1.2),
        max(1, max(all_values) * 1.2)
    )

    ax.axhline(
        0, color="black", linewidth=0.8
    )

    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT /
        "improvement_weather_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 10. BIEU DO SO LAN DUOC CAI THIEN
# ==================================================

def plot_improved_runs(improvement):

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    x = np.arange(len(METRICS))

    width = 0.34

    for i, model in enumerate(MODELS):

        values = [
            improvement.loc[
                (improvement["model"] == model)
                & (
                    improvement["metric"]
                    == metric
                ),
                "improved_runs"
            ].iloc[0]
            for metric in METRICS
        ]

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            color=MODEL_COLORS[i],
            label=model
        )

        ax.bar_label(
            bars,
            labels=[
                f"{v}/10"
                for v in values
            ],
            padding=4
        )

    ax.set_xticks(x)
    ax.set_xticklabels(METRICS)

    ax.set_ylabel(
        "Số lần sai số được cải thiện"
    )

    ax.set_ylim(0, 11.5)
    ax.set_yticks(range(0, 11, 2))

    ax.set_title(
        "So sánh số lần thực nghiệm "
        "được cải thiện khi bổ sung thời tiết"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUT /
        "improved_runs_weather_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 11. BIEU DO CHI PHI TINH TOAN
# ==================================================

def plot_runtime(runtime):

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    x = np.arange(len(MODELS))

    width = 0.34

    settings = [
        (
            "fit_mean",
            "Thời gian huấn luyện"
        ),
        (
            "predict_mean",
            "Thời gian dự báo"
        )
    ]

    for ax, (metric, title) in zip(
        axes, settings
    ):

        all_values = []

        for i, condition in enumerate(
            CONDITIONS
        ):

            values = [
                runtime.loc[
                    (
                        runtime["model"]
                        == model
                    )
                    & (
                        runtime["condition"]
                        == condition
                    ),
                    metric
                ].iloc[0]
                for model in MODELS
            ]

            all_values.extend(values)

            color = (
                BASE_COLOR
                if condition == "Base"
                else WEATHER_COLOR
            )

            bars = ax.bar(
                x + (i - 0.5) * width,
                values,
                width,
                color=color,
                label=LABELS[i]
            )

            decimals = (
                2 if metric == "fit_mean"
                else 4
            )

            ax.bar_label(
                bars,
                labels=[
                    f"{v:.{decimals}f}"
                    for v in values
                ],
                padding=4
            )

        ax.set_title(title)
        ax.set_ylabel("Thời gian (giây)")

        ax.set_xticks(x)
        ax.set_xticklabels(MODELS)

        ax.set_ylim(
            0, max(all_values) * 1.25
        )

        ax.legend()
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "So sánh chi phí tính toán XGBoost "
        "và LSTM trong hai điều kiện",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "runtime_weather_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 12. CHUONG TRINH CHINH
# ==================================================

def main():

    print("=" * 65)
    print("TONG HOP THUC NGHIEM THOI TIET")
    print("=" * 65)

    results = load_metrics()

    validate_predictions(results)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    if any(OUT.iterdir()):
        print(f"Replacing previous results in {OUT}", flush=True)

    results.to_csv(
        OUT / "metrics_all_weather_models.csv",
        index=False
    )

    accuracy = summarize_accuracy(
        results
    )

    improvement = summarize_improvement(
        results
    )

    summarize_paired(results)

    runtime, changes = summarize_runtime(
        results
    )

    plt.rcParams["font.family"] = (
        "DejaVu Sans"
    )

    plot_accuracy(accuracy)

    plot_improvement(improvement)

    plot_improved_runs(improvement)

    plot_runtime(runtime)

    # Hien thi ket qua
    print("\n" + "=" * 65)
    print("1. SO SANH DO CHINH XAC")
    print("=" * 65)

    accuracy_columns = [
        "model",
        "condition",
        "MAE_mean",
        "RMSE_mean",
        "MAPE (%)_mean"
    ]

    print(
        accuracy[accuracy_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("2. TY LE CAI THIEN")
    print("=" * 65)

    print(
        improvement.round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("3. THOI GIAN HUAN LUYEN VA DU BAO")
    print("=" * 65)

    print(
        runtime.round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("4. MUC THAY DOI THOI GIAN XU LY")
    print("=" * 65)

    print(
        changes.round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("5. KIEM TRA TONG SO THUC NGHIEM")
    print("=" * 65)

    print(
        results.groupby(
            ["model", "condition"]
        ).size().to_string()
    )

    print(
        "\nTong so lan thuc nghiem:",
        len(results)
    )

    print(
        "So quan sat Test moi lan:",
        TEST_SIZE
    )

    print(
        "Tong so gia tri du bao:",
        len(results) * TEST_SIZE
    )

    print("\nThu muc ket qua:", OUT)

    for file in sorted(OUT.iterdir()):

        print("-", file.name)

    print(
        "\nHOAN THANH TONG HOP "
        "THUC NGHIEM THOI TIET"
    )


if __name__ == "__main__":

    main()
