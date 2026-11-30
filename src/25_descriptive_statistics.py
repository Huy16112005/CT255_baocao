from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CAU HINH
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TUNED_FILE = (
    ROOT
    / "reports/test_tuned_official/comparison/metrics_all_models.csv"
)

WEATHER_FILE = (
    ROOT
    / "reports/test_weather_official/comparison/metrics_all_weather_models.csv"
)

OUT_DIR = ROOT / "reports/descriptive_statistics_official"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS = ["MAE", "RMSE", "MAPE (%)"]

TIME_METRICS = [
    "fit_seconds",
    "predict_seconds"
]

ALL_METRICS = METRICS + TIME_METRICS

SEEDS = list(range(1, 11))

MODELS = ["XGBoost", "LSTM"]

CONDITIONS = ["Base", "Weather"]

MODEL_COLORS = {
    "SARIMA": "#9C9C9C",
    "XGBoost": "#4C78A8",
    "LSTM": "#F28E2B"
}

CONDITION_COLORS = {
    "Base": "#4C78A8",
    "Weather": "#59A14F"
}

CONDITION_LABELS = {
    "Base": "Không thời tiết",
    "Weather": "Có thời tiết"
}

METRIC_UNITS = {
    "MAE": "MW",
    "RMSE": "MW",
    "MAPE (%)": "%",
    "fit_seconds": "giây",
    "predict_seconds": "giây"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.titlesize": 16,
    "axes.unicode_minus": False,
    "savefig.dpi": 300
})


# ============================================================
# 2. DOC DU LIEU
# ============================================================

print("=" * 75)
print("TONG HOP THONG KE MO TA VA DANH GIA DO ON DINH")
print("=" * 75)

tuned = pd.read_csv(TUNED_FILE)
weather = pd.read_csv(WEATHER_FILE)

tuned.columns = tuned.columns.str.strip()
weather.columns = weather.columns.str.strip()

required_tuned = [
    "model",
    "seed"
] + ALL_METRICS

required_weather = [
    "model",
    "condition",
    "seed"
] + ALL_METRICS

for col in required_tuned:
    if col not in tuned.columns:
        raise ValueError(
            f"Thieu cot {col} trong du lieu tuned"
        )

for col in required_weather:
    if col not in weather.columns:
        raise ValueError(
            f"Thieu cot {col} trong du lieu weather"
        )

assert len(tuned) == 21, (
    "Du lieu tuned phai co 21 lan thuc nghiem"
)

assert len(weather) == 40, (
    "Du lieu weather phai co 40 lan thuc nghiem"
)

assert set(tuned["model"]) == {
    "SARIMA", "XGBoost", "LSTM"
}

assert set(weather["model"]) == set(MODELS)

assert set(weather["condition"]) == set(CONDITIONS)

for df in [tuned, weather]:
    for metric in ALL_METRICS:
        df[metric] = pd.to_numeric(
            df[metric],
            errors="raise"
        )

        assert np.isfinite(df[metric]).all(), (
            f"Gia tri khong hop le trong {metric}"
        )

        assert (df[metric] >= 0).all(), (
            f"Gia tri am trong {metric}"
        )

    df["seed"] = pd.to_numeric(
        df["seed"],
        errors="raise"
    )

print("\nDa doc du lieu:")
print("Tuned:", tuned.shape)
print("Weather:", weather.shape)


# ============================================================
# 3. KIEM TRA SO LAN THUC NGHIEM
# ============================================================

sarima = tuned[tuned["model"] == "SARIMA"]

assert len(sarima) == 1
assert sarima["seed"].isna().all()

for model in MODELS:

    group = tuned[tuned["model"] == model]

    assert len(group) == 10

    assert sorted(group["seed"].tolist()) == SEEDS

    for condition in CONDITIONS:

        group = weather[
            (weather["model"] == model)
            & (weather["condition"] == condition)
        ]

        assert len(group) == 10

        assert sorted(
            group["seed"].tolist()
        ) == SEEDS

if "test_rows" in tuned.columns:
    assert (tuned["test_rows"] == 29045).all()

assert (tuned["eligible_test_rows"] == 29039).all()
assert (weather["eligible_test_rows"] == 29039).all()

if "n_features" in weather.columns:
    assert (
        weather.loc[
            weather["condition"] == "Base",
            "n_features"
        ] == 18
    ).all()

    assert (
        weather.loc[
            weather["condition"] == "Weather",
            "n_features"
        ] == 22
    ).all()

print("\nKIEM TRA SO LAN THUC NGHIEM:")

print("\nNhom 4.2:")
print(tuned.groupby("model").size())

print("\nNhom 4.3:")
print(
    weather.groupby(
        ["model", "condition"]
    ).size()
)

print("\nTat ca random seed deu hop le.")


# ============================================================
# 4. LUU DU LIEU TUNG LAN THUC NGHIEM
# ============================================================

tuned_runs = tuned[
    ["model", "seed"] + ALL_METRICS
].copy()

weather_runs = weather[
    ["model", "condition", "seed"] + ALL_METRICS
].copy()

tuned_runs = tuned_runs.sort_values(
    ["model", "seed"]
)

weather_runs = weather_runs.sort_values(
    ["model", "condition", "seed"]
)

tuned_runs.to_csv(
    OUT_DIR / "metrics_tuned_runs.csv",
    index=False
)

weather_runs.to_csv(
    OUT_DIR / "metrics_weather_runs.csv",
    index=False
)


# ============================================================
# 5. HAM TINH THONG KE MO TA
# ============================================================

def calculate_statistics(values):

    values = pd.Series(
        values,
        dtype=float
    )

    n = len(values)

    mean = values.mean()

    # Do lech chuan mau: ddof = 1
    std = (
        values.std(ddof=1)
        if n > 1
        else np.nan
    )

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    cv = (
        std / mean * 100
        if n > 1 and mean != 0
        else np.nan
    )

    if n > 1:

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = values[
            (values < lower_bound)
            | (values > upper_bound)
        ]

        outlier_count = len(outliers)

    else:

        lower_bound = np.nan
        upper_bound = np.nan
        outlier_count = np.nan

    return {
        "runs": n,
        "mean": mean,
        "std": std,
        "min": values.min(),
        "max": values.max(),
        "median": values.median(),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "cv_percent": cv,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outlier_count": outlier_count
    }


def summarize_data(df, group_columns):

    records = []

    for keys, group in df.groupby(
        group_columns,
        sort=False
    ):

        if not isinstance(keys, tuple):
            keys = (keys,)

        group_info = dict(
            zip(group_columns, keys)
        )

        for metric in ALL_METRICS:

            record = {
                **group_info,
                "metric": metric,
                "unit": METRIC_UNITS[metric],
                **calculate_statistics(
                    group[metric]
                )
            }

            records.append(record)

    return pd.DataFrame(records)


stats_tuned = summarize_data(
    tuned_runs,
    ["model"]
)

stats_weather = summarize_data(
    weather_runs,
    ["model", "condition"]
)

stats_tuned.to_csv(
    OUT_DIR / "descriptive_statistics_tuned.csv",
    index=False
)

stats_weather.to_csv(
    OUT_DIR / "descriptive_statistics_weather.csv",
    index=False
)


# ============================================================
# 6. TONG HOP DO ON DINH
# ============================================================

stability_tuned = stats_tuned[
    stats_tuned["metric"].isin(METRICS)
].copy()

stability_tuned["experiment"] = "Tuned"
stability_tuned["condition"] = "Base"

stability_weather = stats_weather[
    stats_weather["metric"].isin(METRICS)
].copy()

stability_weather["experiment"] = "Weather"

stability = pd.concat(
    [stability_tuned, stability_weather],
    ignore_index=True
)

stability = stability[
    [
        "experiment",
        "model",
        "condition",
        "metric",
        "runs",
        "mean",
        "std",
        "median",
        "iqr",
        "cv_percent",
        "outlier_count"
    ]
]

stability.to_csv(
    OUT_DIR / "stability_comparison.csv",
    index=False
)


# ============================================================
# 7. XAC DINH CAC DIEM NGOAI LE
# ============================================================

outlier_records = []


def collect_outliers(
    df,
    group_columns,
    experiment
):

    for keys, group in df.groupby(
        group_columns,
        sort=False
    ):

        if len(group) < 2:
            continue

        if not isinstance(keys, tuple):
            keys = (keys,)

        info = dict(
            zip(group_columns, keys)
        )

        for metric in METRICS:

            q1 = group[metric].quantile(0.25)
            q3 = group[metric].quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            mask = (
                (group[metric] < lower)
                | (group[metric] > upper)
            )

            for _, row in group[mask].iterrows():

                outlier_records.append({
                    "experiment": experiment,
                    "model": info["model"],
                    "condition": info.get(
                        "condition",
                        "Base"
                    ),
                    "metric": metric,
                    "seed": int(row["seed"]),
                    "value": row[metric],
                    "lower_bound": lower,
                    "upper_bound": upper
                })


collect_outliers(
    tuned_runs,
    ["model"],
    "Tuned"
)

collect_outliers(
    weather_runs,
    ["model", "condition"],
    "Weather"
)

outliers = pd.DataFrame(
    outlier_records,
    columns=[
        "experiment",
        "model",
        "condition",
        "metric",
        "seed",
        "value",
        "lower_bound",
        "upper_bound"
    ]
)

outliers.to_csv(
    OUT_DIR / "outlier_details.csv",
    index=False
)


# ============================================================
# 8. HAM HO TRO VE BIEU DO
# ============================================================

def save_figure(fig, filename):

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    fig.savefig(
        OUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


def style_axis(ax, metric):

    ax.set_title(metric)

    ax.set_ylabel(
        METRIC_UNITS[metric]
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)


# ============================================================
# 9. BIEU DO KET QUA 10 SEED - NHOM TUNED
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 8),
    sharex=True
)

fig.suptitle(
    "Kết quả qua 10 lần huấn luyện "
    "sau tối ưu siêu tham số"
)

for i, model in enumerate(MODELS):

    group = tuned_runs[
        tuned_runs["model"] == model
    ].sort_values("seed")

    for j, metric in enumerate(METRICS):

        ax = axes[i, j]

        ax.plot(
            group["seed"],
            group[metric],
            marker="o",
            linewidth=1.8,
            color=MODEL_COLORS[model],
            label=model
        )

        ax.axhline(
            group[metric].mean(),
            linestyle="--",
            color=MODEL_COLORS[model],
            alpha=0.7,
            label="Trung bình"
        )

        style_axis(ax, metric)

        ax.set_title(
            f"{model} - {metric}"
        )

        ax.set_xticks(SEEDS)

        ax.legend(
            fontsize=9
        )

        if i == 1:
            ax.set_xlabel("Random seed")

save_figure(
    fig,
    "metrics_runs_tuned.png"
)


# ============================================================
# 10. BIEU DO 10 SEED - NHOM WEATHER
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 8),
    sharex=True
)

fig.suptitle(
    "Kết quả thực nghiệm lặp lại "
    "trước và sau khi bổ sung thời tiết"
)

for i, model in enumerate(MODELS):

    for j, metric in enumerate(METRICS):

        ax = axes[i, j]

        for condition in CONDITIONS:

            group = weather_runs[
                (weather_runs["model"] == model)
                & (
                    weather_runs["condition"]
                    == condition
                )
            ].sort_values("seed")

            ax.plot(
                group["seed"],
                group[metric],
                marker="o",
                linewidth=1.8,
                color=CONDITION_COLORS[
                    condition
                ],
                label=CONDITION_LABELS[
                    condition
                ]
            )

        style_axis(ax, metric)

        ax.set_title(
            f"{model} - {metric}"
        )

        ax.set_xticks(SEEDS)

        ax.legend(
            fontsize=9
        )

        if i == 1:
            ax.set_xlabel("Random seed")

save_figure(
    fig,
    "metrics_runs_weather.png"
)


# ============================================================
# 11. BIEU DO HE SO BIEN THIEN CV
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 8)
)

fig.suptitle(
    "So sánh hệ số biến thiên CV "
    "của các chỉ số sai số"
)

for j, metric in enumerate(METRICS):

    # Hang 1: Nhom tuned

    ax = axes[0, j]

    values = []

    for model in MODELS:

        value = stats_tuned.loc[
            (stats_tuned["model"] == model)
            & (stats_tuned["metric"] == metric),
            "cv_percent"
        ].iloc[0]

        values.append(value)

    bars = ax.bar(
        MODELS,
        values,
        color=[
            MODEL_COLORS[m]
            for m in MODELS
        ],
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.3f%%",
        padding=4
    )

    ax.set_title(
        f"Sau tối ưu - {metric}"
    )

    ax.set_ylabel("CV (%)")

    ax.set_ylim(
        0,
        max(values) * 1.25
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    # Hang 2: Nhom weather

    ax = axes[1, j]

    x = np.arange(len(MODELS))

    width = 0.34

    all_values = []

    for k, condition in enumerate(CONDITIONS):

        values = []

        for model in MODELS:

            value = stats_weather.loc[
                (
                    stats_weather["model"]
                    == model
                )
                & (
                    stats_weather["condition"]
                    == condition
                )
                & (
                    stats_weather["metric"]
                    == metric
                ),
                "cv_percent"
            ].iloc[0]

            values.append(value)

        all_values.extend(values)

        offset = (
            -width / 2
            if k == 0
            else width / 2
        )

        bars = ax.bar(
            x + offset,
            values,
            width,
            color=CONDITION_COLORS[
                condition
            ],
            label=CONDITION_LABELS[
                condition
            ]
        )

        ax.bar_label(
            bars,
            fmt="%.3f%%",
            padding=3,
            fontsize=9
        )

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)

    ax.set_title(
        f"Đối chứng thời tiết - {metric}"
    )

    ax.set_ylabel("CV (%)")

    ax.set_ylim(
        0,
        max(all_values) * 1.3
    )

    ax.legend(
        fontsize=9
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

save_figure(
    fig,
    "cv_comparison.png"
)


# ============================================================
# 12. BOXPLOT - NHOM TUNED
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5)
)

fig.suptitle(
    "Phân bố sai số qua 10 lần huấn luyện "
    "sau tối ưu siêu tham số"
)

for ax, metric in zip(
    axes,
    METRICS
):

    values = [
        tuned_runs.loc[
            tuned_runs["model"] == model,
            metric
        ].values
        for model in MODELS
    ]

    bp = ax.boxplot(
        values,
        patch_artist=True,
        showmeans=True,
        whis=1.5,
        widths=0.45,
        meanprops={
            "marker": "^",
            "markerfacecolor": "#2CA02C",
            "markeredgecolor": "#2CA02C"
        },
        medianprops={
            "color": "#D97706",
            "linewidth": 1.8
        },
        flierprops={
            "marker": "o",
            "markerfacecolor": "none",
            "markeredgecolor": "black"
        }
    )

    for patch, model in zip(
        bp["boxes"],
        MODELS
    ):

        patch.set_facecolor(
            MODEL_COLORS[model]
        )

        patch.set_alpha(0.55)

    ax.set_xticks([1, 2])
    ax.set_xticklabels(MODELS)

    style_axis(ax, metric)

save_figure(
    fig,
    "boxplot_tuned.png"
)


# ============================================================
# 13. BOXPLOT - NHOM WEATHER
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 8)
)

fig.suptitle(
    "Phân bố sai số trước và sau "
    "khi bổ sung đặc trưng thời tiết"
)

for i, model in enumerate(MODELS):

    for j, metric in enumerate(METRICS):

        ax = axes[i, j]

        values = [
            weather_runs.loc[
                (
                    weather_runs["model"]
                    == model
                )
                & (
                    weather_runs["condition"]
                    == condition
                ),
                metric
            ].values
            for condition in CONDITIONS
        ]

        bp = ax.boxplot(
            values,
            patch_artist=True,
            showmeans=True,
            whis=1.5,
            widths=0.45,
            meanprops={
                "marker": "^",
                "markerfacecolor": "#2CA02C",
                "markeredgecolor": "#2CA02C"
            },
            medianprops={
                "color": "#D97706",
                "linewidth": 1.8
            },
            flierprops={
                "marker": "o",
                "markerfacecolor": "none",
                "markeredgecolor": "black"
            }
        )

        for patch, condition in zip(
            bp["boxes"],
            CONDITIONS
        ):

            patch.set_facecolor(
                CONDITION_COLORS[condition]
            )

            patch.set_alpha(0.55)

        ax.set_xticks([1, 2])

        ax.set_xticklabels([
            CONDITION_LABELS[c]
            for c in CONDITIONS
        ])

        style_axis(ax, metric)

        ax.set_title(
            f"{model} - {metric}"
        )

save_figure(
    fig,
    "boxplot_weather.png"
)


# ============================================================
# 14. IN KET QUA
# ============================================================

pd.set_option(
    "display.max_columns",
    None
)

pd.set_option(
    "display.width",
    200
)

pd.set_option(
    "display.float_format",
    lambda x: f"{x:.6f}"
)

print("\n" + "=" * 75)
print("1. KET QUA TUNG LAN THUC NGHIEM - NHOM TUNED")
print("=" * 75)

print(
    tuned_runs[
        ["model", "seed"] + METRICS
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("2. KET QUA TUNG LAN THUC NGHIEM - NHOM WEATHER")
print("=" * 75)

print(
    weather_runs[
        ["model", "condition", "seed"] + METRICS
    ].to_string(index=False)
)

display_columns = [
    "metric",
    "runs",
    "mean",
    "std",
    "min",
    "max",
    "median",
    "q1",
    "q3",
    "iqr",
    "cv_percent",
    "outlier_count"
]

print("\n" + "=" * 75)
print("3. THONG KE MO TA - NHOM TUNED")
print("=" * 75)

print(
    stats_tuned.loc[
        stats_tuned["metric"].isin(METRICS),
        ["model"] + display_columns
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("4. THONG KE MO TA - NHOM WEATHER")
print("=" * 75)

print(
    stats_weather.loc[
        stats_weather["metric"].isin(METRICS),
        ["model", "condition"] + display_columns
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("5. SO SANH DO ON DINH")
print("=" * 75)

print(
    stability.to_string(
        index=False
    )
)

print("\n" + "=" * 75)
print("6. CAC DIEM NGOAI LE THEO QUY TAC 1.5 IQR")
print("=" * 75)

if outliers.empty:

    print("Khong co diem ngoai le.")

else:

    print(
        outliers.to_string(
            index=False
        )
    )

print("\nLuu y:")
print("- Diem ngoai le khong bi loai khoi du lieu.")
print("- SARIMA chi co 1 lan chay.")
print("- Khong tinh SD va CV cho SARIMA.")
print("- Hai nhom thuc nghiem duoc phan tich rieng.")

print("\n" + "=" * 75)
print("7. KIEM TRA TONG SO THUC NGHIEM")
print("=" * 75)

print("Nhom tuned:", len(tuned_runs))
print("Nhom weather:", len(weather_runs))

print(
    "Tong so lan thuc nghiem:",
    len(tuned_runs) + len(weather_runs)
)

print(
    "So lan huan luyen lai: 0"
)

print("\nThu muc ket qua:", OUT_DIR)

for file in sorted(OUT_DIR.iterdir()):

    if file.is_file():
        print("-", file.name)

print("\n" + "=" * 75)
print("HOAN THANH THONG KE MO TA")
print("=" * 75)
