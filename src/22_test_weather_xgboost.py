from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from _tuning_shared import evaluate, eligible_mask

# ==================================================
# 1. THIET LAP DUONG DAN VA SIEU THAM SO
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

BASE_FILE = ROOT / "data/processed/pjme_features.csv"
WEATHER_FILE = ROOT / "data/processed/pjme_features_weather.csv"

OUT = ROOT / "reports/test_weather_official/xgboost"
OUT.mkdir(parents=True, exist_ok=True)
if any(OUT.iterdir()):
    raise FileExistsError(f"Existing results: {OUT}")

SEEDS = list(range(1, 11))

TEST_START = pd.Timestamp("2015-04-10 20:00:00")

PARAMS = {
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "objective": "reg:squarederror",
    "n_jobs": 2,
    "tree_method": "hist",
}

METRICS = ["MAE", "RMSE", "MAPE (%)"]

# ==================================================
# 2. DOC VA DONG NHAT DU LIEU
# ==================================================

base = pd.read_csv(
    BASE_FILE, index_col=0, parse_dates=True
).sort_index()

weather = pd.read_csv(
    WEATHER_FILE, index_col=0, parse_dates=True
).sort_index()

assert base.index.is_unique
assert weather.index.is_unique

common_index = base.index.intersection(
    weather.index
).sort_values()

base = base.loc[common_index].copy()
weather = weather.loc[common_index].copy()

base_features = [
    c for c in base.columns if c != "MW"
]

weather_features = [
    c for c in weather.columns if c != "MW"
]

assert len(base_features) == 18
assert len(weather_features) == 22
assert len(common_index) == 145223

# Kiem tra cac cot chung co cung gia tri
np.testing.assert_allclose(
    base.to_numpy(dtype=float),
    weather[base.columns].to_numpy(dtype=float),
    rtol=0,
    atol=1e-8
)

assert not base.isna().any().any()
assert not weather.isna().any().any()

train_mask = common_index < TEST_START
test_mask = common_index >= TEST_START

assert train_mask.sum() == 116178
assert test_mask.sum() == 29045
train_valid = eligible_mask(common_index[train_mask])
test_valid = eligible_mask(common_index[test_mask], evaluation=True)
assert int(train_valid.sum()) == 116150
assert int(test_valid.sum()) == 29039
print("Eligible Train:", int(train_valid.sum()))
print("Eligible Test:", int(test_valid.sum()))

print("=" * 65)
print("THUC NGHIEM DOI CHUNG XGBOOST")
print("=" * 65)

print("Tong so quan sat:", len(common_index))
print("Tap Train:", train_mask.sum())
print("Tap Test:", test_mask.sum())
print("Random seed:", SEEDS)
print("So dac trung Base:", len(base_features))
print("So dac trung Weather:", len(weather_features))

# ==================================================
# 3. HAM DANH GIA
# ==================================================

# ==================================================
# 4. THUC NGHIEM 20 LAN
# ==================================================

rows = []
predictions = []

datasets = {
    "Base": (base, base_features),
    "Weather": (weather, weather_features),
}

for seed in SEEDS:

    for condition, (df, features) in datasets.items():

        X_train = df.loc[train_mask, features]
        y_train = df.loc[train_mask, "MW"]

        X_test = df.loc[test_mask, features]
        y_test = df.loc[test_mask, "MW"]

        model = XGBRegressor(
            **PARAMS,
            random_state=seed
        )

        start = time.perf_counter()

        model.fit(X_train.loc[train_valid], y_train.loc[train_valid])

        fit_seconds = time.perf_counter() - start

        start = time.perf_counter()

        pred = model.predict(X_test)

        predict_seconds = time.perf_counter() - start

        actual = y_test.to_numpy(dtype=float)
        pred = np.asarray(pred, dtype=float)

        scores = evaluate(actual, pred, eligible=test_valid)

        rows.append({
            "model": "XGBoost",
            "condition": condition,
            "seed": seed,
            "n_features": len(features),
            "train_rows": int(train_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "eligible_train_rows": int(train_valid.sum()),
            "eligible_test_rows": int(test_valid.sum()),
            **scores,
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
        })

        pred_df = pd.DataFrame({
            "Datetime": y_test.index,
            "condition": condition,
            "seed": seed,
            "actual_MW": actual,
            "eligible_evaluation": test_valid,
            "predicted_MW": pred,
            "error_MW": actual - pred,
        })

        predictions.append(pred_df)

        print(
            f"{condition:8s} | Seed {seed:2d} | "
            f"MAE={scores['MAE']:.4f} | "
            f"RMSE={scores['RMSE']:.4f} | "
            f"MAPE={scores['MAPE (%)']:.6f}% | "
            f"Train={fit_seconds:.3f}s",
            flush=True
        )

# ==================================================
# 5. LUU KET QUA
# ==================================================

results = pd.DataFrame(rows)

results.to_csv(
    OUT / "metrics_xgboost_weather.csv",
    index=False
)

pred_all = pd.concat(
    predictions, ignore_index=True
)

pred_all.to_csv(
    OUT / "pred_xgboost_weather_all_runs.csv",
    index=False
)

summary = results.groupby("condition")[
    METRICS + ["fit_seconds", "predict_seconds"]
].agg(["mean", "std", "min", "max", "median"])

summary.to_csv(
    OUT / "summary_xgboost_weather.csv"
)

# ==================================================
# 6. TINH TY LE CAI THIEN
# ==================================================

means = results.groupby("condition")[METRICS].mean()

improvement = []

for metric in METRICS:

    base_value = means.loc["Base", metric]
    weather_value = means.loc["Weather", metric]

    percent = (
        (base_value - weather_value)
        / base_value * 100
    )

    improvement.append({
        "metric": metric,
        "base_mean": base_value,
        "weather_mean": weather_value,
        "improvement_percent": percent,
    })

improvement = pd.DataFrame(improvement)

improvement.to_csv(
    OUT / "improvement_xgboost_weather.csv",
    index=False
)

# Chenh lech sai so theo tung cap seed
paired = results.pivot(
    index="seed",
    columns="condition",
    values=METRICS
)

paired_rows = []

for seed in SEEDS:
    for metric in METRICS:

        b = paired.loc[seed, (metric, "Base")]
        w = paired.loc[seed, (metric, "Weather")]

        paired_rows.append({
            "seed": seed,
            "metric": metric,
            "base": b,
            "weather": w,
            "error_reduction": b - w,
            "improvement_percent": (b - w) / b * 100,
        })

pd.DataFrame(paired_rows).to_csv(
    OUT / "paired_xgboost_weather.csv",
    index=False
)

# ==================================================
# 7. BIEU DO SO SANH DO CHINH XAC
# ==================================================

plt.rcParams["font.family"] = "DejaVu Sans"

colors = ["#4C78A8", "#59A14F"]

labels = [
    "Không thời tiết",
    "Có thời tiết"
]

units = ["MW", "MW", "%"]

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5)
)

for ax, metric, unit in zip(
    axes, METRICS, units
):

    values = [
        means.loc["Base", metric],
        means.loc["Weather", metric]
    ]

    bars = ax.bar(
        labels, values,
        color=colors, width=0.55
    )

    ax.set_title(metric)
    ax.set_ylabel(unit)
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", alpha=0.25)

    decimals = 4 if metric == "MAPE (%)" else 2

    ax.bar_label(
        bars,
        labels=[
            f"{v:.{decimals}f}" for v in values
        ],
        padding=4
    )

fig.suptitle(
    "So sánh độ chính xác XGBoost trước và sau "
    "khi bổ sung thời tiết",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    OUT / "accuracy_xgboost_weather.png",
    dpi=300, bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 8. BIEU DO KET QUA QUA 10 LAN
# ==================================================

fig, axes = plt.subplots(
    1, 3, figsize=(16, 5)
)

for ax, metric, unit in zip(
    axes, METRICS, units
):

    for condition, label, color in zip(
        ["Base", "Weather"], labels, colors
    ):

        subset = results[
            results["condition"] == condition
        ].sort_values("seed")

        ax.plot(
            subset["seed"],
            subset[metric],
            marker="o",
            color=color,
            label=label
        )

    ax.set_title(metric)
    ax.set_xlabel("Lần thực nghiệm")
    ax.set_ylabel(unit)
    ax.set_xticks(SEEDS)
    ax.grid(alpha=0.25)
    ax.legend()

fig.suptitle(
    "Kết quả XGBoost qua 10 lần thực nghiệm "
    "trong hai điều kiện",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    OUT / "metrics_10_runs_xgboost_weather.png",
    dpi=300, bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 9. BIEU DO BOXPLOT
# ==================================================

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5)
)

for ax, metric, unit in zip(
    axes, METRICS, units
):

    values = [
        results.loc[
            results["condition"] == condition,
            metric
        ].to_numpy()
        for condition in ["Base", "Weather"]
    ]

    bp = ax.boxplot(
        values,
        patch_artist=True,
        showmeans=True
    )

    ax.set_xticks([1, 2])
    ax.set_xticklabels(labels)

    for patch, color in zip(
        bp["boxes"], colors
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)

    ax.set_title(metric)
    ax.set_ylabel(unit)
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Phân bố kết quả XGBoost trước và sau "
    "khi bổ sung thời tiết",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    OUT / "boxplot_xgboost_weather.png",
    dpi=300, bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 10. SO SANH DU BAO TRONG 7 NGAY CUOI
# ==================================================

fig, axes = plt.subplots(
    2, 1, figsize=(15, 8),
    sharex=True, sharey=True
)

for ax, condition, label, color in zip(
    axes,
    ["Base", "Weather"],
    labels,
    colors
):

    subset = pred_all[
        (pred_all["seed"] == 1)
        & (pred_all["condition"] == condition)
    ].sort_values("Datetime").tail(168)

    ax.plot(
        subset["Datetime"],
        subset["actual_MW"],
        color="black",
        label="Thực tế"
    )

    ax.plot(
        subset["Datetime"],
        subset["predicted_MW"],
        color=color,
        linestyle="--",
        label="Dự báo XGBoost"
    )

    ax.set_title(label)
    ax.set_ylabel("Phụ tải (MW)")
    ax.grid(alpha=0.25)
    ax.legend()

axes[-1].set_xlabel("Thời gian")

fig.suptitle(
    "So sánh dự báo XGBoost trong 7 ngày cuối "
    "tập Test (seed 1)",
    fontsize=15
)

fig.autofmt_xdate()
fig.tight_layout()

fig.savefig(
    OUT / "forecast_xgboost_weather_7days.png",
    dpi=300, bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 11. IN KET QUA TONG HOP
# ==================================================

print("\n" + "=" * 65)
print("KET QUA 20 LAN THUC NGHIEM")
print("=" * 65)

print(results.to_string(index=False))

print("\nTHONG KE TONG HOP:")
print(summary.T.to_string())

print("\nTY LE CAI THIEN:")
print(improvement.to_string(index=False))

print("\nTong so lan thuc nghiem:", len(results))

print("\nThu muc ket qua:", OUT)

for file in sorted(OUT.iterdir()):
    print("-", file.name)

print("\nHOAN THANH THUC NGHIEM XGBOOST")
