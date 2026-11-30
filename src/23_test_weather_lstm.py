"""
CT255 - Thuc nghiem doi chung LSTM
truoc va sau khi bo sung dac trung thoi tiet.

20 lan huan luyen:
- Base: 10 lan, seed 1-10
- Weather: 10 lan, seed 1-10
"""

import os
import importlib.util

if importlib.util.find_spec("tensorflow") is None:
    os.environ.setdefault("KERAS_BACKEND", "torch")

os.environ.setdefault("OMP_NUM_THREADS", "2")

from pathlib import Path
import time
import gc

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import keras

from sklearn.preprocessing import StandardScaler
from _tuning_shared import evaluate, eligible_mask


# ==================================================
# 1. THIET LAP DUONG DAN VA SIEU THAM SO
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

BASE_FILE = ROOT / "data/processed/pjme_features.csv"

WEATHER_FILE = (
    ROOT / "data/processed/pjme_features_weather.csv"
)

OUT = ROOT / "reports/test_weather_official/lstm"

SEEDS = list(range(1, 11))

METRICS = ["MAE", "RMSE", "MAPE (%)"]

TEST_START = pd.Timestamp("2015-04-10 20:00:00")

CONFIG = {
    "lookback": 24,
    "units": 16,
    "dense_units": 8,
    "learning_rate": 0.001,
    "batch_size": 64,
    "dropout": 0.0,
    "max_epochs": 15,
    "patience": 3,
}

LOOKBACK = CONFIG["lookback"]

CONDITIONS = ["Base", "Weather"]

LABELS = [
    "Không thời tiết",
    "Có thời tiết"
]

COLORS = ["#4C78A8", "#59A14F"]

UNITS = ["MW", "MW", "%"]


# ==================================================
# 2. HAM TAO CUA SO THOI GIAN
# ==================================================

def make_windows(x):

    return (
        np.lib.stride_tricks.sliding_window_view(
            x,
            LOOKBACK,
            axis=0
        )
        .transpose(0, 2, 1)
        .copy()
    )


# ==================================================
# 3. HAM XAY DUNG MO HINH LSTM
# ==================================================

def build_model(n_features):

    model = keras.Sequential([

        keras.layers.Input(
            shape=(LOOKBACK, n_features)
        ),

        keras.layers.LSTM(
            CONFIG["units"],
            activation="tanh",
            recurrent_activation="sigmoid",
            dropout=CONFIG["dropout"],
            recurrent_dropout=0.0
        ),

        keras.layers.Dense(
            CONFIG["dense_units"],
            activation="relu"
        ),

        keras.layers.Dense(1)
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=CONFIG["learning_rate"]
        ),
        loss="mse"
    )

    return model


# ==================================================
# 4. DOC VA DONG NHAT DU LIEU
# ==================================================

def load_datasets():

    base = pd.read_csv(
        BASE_FILE,
        index_col=0,
        parse_dates=True
    ).sort_index()

    weather = pd.read_csv(
        WEATHER_FILE,
        index_col=0,
        parse_dates=True
    ).sort_index()

    for df in [base, weather]:

        if (
            df.index.has_duplicates
            or df.isna().any().any()
        ):
            raise ValueError("Du lieu khong hop le")

    common_index = base.index.intersection(
        weather.index
    ).sort_values()

    base = base.loc[common_index].copy()
    weather = weather.loc[common_index].copy()

    assert len(common_index) == 145223

    assert common_index.to_series().diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all(), "Chuoi du lieu khong lien tuc"

    # Kiem tra gia tri cua cac cot chung
    np.testing.assert_allclose(
        base.to_numpy(dtype=float),
        weather[base.columns].to_numpy(dtype=float),
        rtol=0,
        atol=1e-8
    )

    assert len(base.columns) - 1 == 18
    assert len(weather.columns) - 1 == 22

    return {
        "Base": base,
        "Weather": weather
    }


# ==================================================
# 5. CHIA DU LIEU, CHUAN HOA VA TAO CHUOI
# ==================================================

def prepare_data(df, condition):

    features = [
        col for col in df.columns
        if col != "MW"
    ]

    train_end = int(
        (df.index < TEST_START).sum()
    )

    val_n = int(train_end * 0.1)

    train = df.iloc[:train_end - val_n]

    val = df.iloc[
        train_end - val_n:train_end
    ]

    test = df.iloc[train_end:]

    assert train_end == 116178
    assert len(train) == 104561
    assert len(val) == 11617
    assert len(test) == 29045

    assert test.index[0] == TEST_START

    # Chi fit scaler tren tap Train thuc te
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    train_valid = eligible_mask(train.index)
    val_valid = eligible_mask(val.index)
    test_valid = eligible_mask(test.index, evaluation=True)
    assert int(test_valid.sum()) == 29039

    xtr = scaler_x.fit_transform(
        train[features]
    ).astype(np.float32)

    scaler_y.fit(train.loc[train_valid, ["MW"]])
    ytr = scaler_y.transform(train[["MW"]]).astype(np.float32).ravel()

    xval = scaler_x.transform(
        val[features]
    ).astype(np.float32)

    yval = scaler_y.transform(
        val[["MW"]]
    ).astype(np.float32).ravel()

    xtest = scaler_x.transform(
        test[features]
    ).astype(np.float32)

    actual = test["MW"].to_numpy()

    # Tao chuoi Train
    X_train = make_windows(xtr)
    y_train = ytr[LOOKBACK - 1:]

    # Bo sung 23 gio cuoi Train cho Validation
    val_context = np.concatenate([
        xtr[-(LOOKBACK - 1):],
        xval
    ], axis=0)

    X_val = make_windows(val_context)
    y_val = yval

    # Bo sung 23 gio cuoi Validation cho Test
    test_context = np.concatenate([
        xval[-(LOOKBACK - 1):],
        xtest
    ], axis=0)

    X_test = make_windows(test_context)

    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(actual)

    assert len(X_train) == 104538
    assert len(X_val) == 11617
    assert len(X_test) == 29045
    window_valid = train_valid[LOOKBACK - 1:]
    X_train = X_train[window_valid]
    y_train = y_train[window_valid]
    X_val = X_val[val_valid]
    y_val = y_val[val_valid]
    print("Eligible Train windows:", len(X_train))
    print("Eligible Validation:", int(val_valid.sum()))
    print("Eligible Test:", int(test_valid.sum()))

    print("\n" + "=" * 65)
    print("DIEU KIEN:", condition)
    print("=" * 65)

    print("Tong so quan sat:", len(df))
    print("Train ban dau:", train_end)
    print("Train thuc te:", len(train))
    print("Validation:", len(val))
    print("Test:", len(test))
    print("So dac trung:", len(features))

    print(
        "Train:",
        train.index[0],
        "->",
        train.index[-1]
    )

    print(
        "Validation:",
        val.index[0],
        "->",
        val.index[-1]
    )

    print(
        "Test:",
        test.index[0],
        "->",
        test.index[-1]
    )

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)
    print("X_test:", X_test.shape)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "actual": actual,
        "test_index": test.index,
        "test_valid": test_valid,
        "eligible_train_rows": int(train_valid.sum()),
        "eligible_val_rows": int(val_valid.sum()),
        "scaler_y": scaler_y,
        "n_features": len(features),
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
    }


# ==================================================
# 6. HUAN LUYEN VA DANH GIA MOT LAN
# ==================================================

def run_experiment(data, condition, seed):

    keras.backend.clear_session()
    gc.collect()

    keras.utils.set_random_seed(seed)

    model = build_model(
        data["n_features"]
    )

    if seed == 1:

        model.summary()

        with open(
            OUT / f"model_summary_{condition.lower()}.txt",
            "w",
            encoding="utf-8"
        ) as f:

            model.summary(
                print_fn=lambda line: f.write(
                    line + "\n"
                )
            )

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=CONFIG["patience"],
        restore_best_weights=True,
        mode="min"
    )

    print("Dang huan luyen...", flush=True)

    t = time.monotonic()

    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(
            data["X_val"],
            data["y_val"]
        ),
        epochs=CONFIG["max_epochs"],
        batch_size=CONFIG["batch_size"],
        callbacks=[early_stopping],
        shuffle=True,
        verbose=2
    )

    fit_seconds = time.monotonic() - t

    epochs_run = len(
        history.history["loss"]
    )

    best_epoch = int(
        np.argmin(
            history.history["val_loss"]
        ) + 1
    )

    best_val_loss = float(
        np.min(
            history.history["val_loss"]
        )
    )

    # Luu lich su huan luyen
    history_df = pd.DataFrame(
        history.history
    )

    history_df.insert(
        0,
        "epoch",
        range(1, epochs_run + 1)
    )

    history_df.to_csv(
        OUT / "histories" /
        f"history_{condition.lower()}_seed_{seed}.csv",
        index=False
    )

    # Du bao tren tap Test
    print("Dang du bao...", flush=True)

    t = time.monotonic()

    pred_scaled = model.predict(
        data["X_test"],
        batch_size=CONFIG["batch_size"],
        verbose=0
    )

    pred = data["scaler_y"].inverse_transform(
        pred_scaled.reshape(-1, 1)
    ).ravel()

    predict_seconds = time.monotonic() - t

    actual = data["actual"]

    metrics = evaluate(actual, pred, eligible=data['test_valid'])

    row = {
        "model": "LSTM",
        "condition": condition,
        "seed": seed,
        "n_features": data["n_features"],
        **CONFIG,
        "train_rows": data["train_rows"],
        "val_rows": data["val_rows"],
        "test_rows": data["test_rows"],
        "eligible_train_rows": data["eligible_train_rows"],
        "eligible_val_rows": data["eligible_val_rows"],
        "eligible_test_rows": int(data["test_valid"].sum()),
        "train_windows": len(data["X_train"]),
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        **metrics,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
    }

    pred_df = pd.DataFrame({
        "Datetime": data["test_index"],
        "condition": condition,
        "seed": seed,
        "actual_MW": actual,
        "eligible_evaluation": data["test_valid"],
        "predicted_MW": pred,
        "error_MW": actual - pred,
    })

    pred_df.to_csv(
        OUT / "predictions" /
        f"pred_{condition.lower()}_seed_{seed}.csv",
        index=False
    )

    print(
        f"{condition:8s} | Seed {seed:2d} | "
        f"MAE={metrics['MAE']:.6f} | "
        f"RMSE={metrics['RMSE']:.6f} | "
        f"MAPE={metrics['MAPE (%)']:.6f}%"
    )

    print("Epochs da chay:", epochs_run)
    print("Epoch tot nhat:", best_epoch)

    print(
        f"Huan luyen: {fit_seconds:.3f} giay"
    )

    print(
        f"Du bao: {predict_seconds:.3f} giay"
    )

    del model
    del history

    keras.backend.clear_session()
    gc.collect()

    return row, pred_df


# ==================================================
# 7. TONG HOP KET QUA
# ==================================================

def summarize(results, pred_all):

    results.to_csv(
        OUT / "metrics_lstm_weather.csv",
        index=False
    )

    pred_all.to_csv(
        OUT / "pred_lstm_weather_all_runs.csv",
        index=False
    )

    summary = results.groupby("condition")[
        METRICS + [
            "fit_seconds",
            "predict_seconds",
            "epochs_run",
            "best_epoch"
        ]
    ].agg([
        "mean",
        "std",
        "min",
        "max",
        "median"
    ])

    summary.to_csv(
        OUT / "summary_lstm_weather.csv"
    )

    means = results.groupby(
        "condition"
    )[METRICS].mean()

    improvement = []

    for metric in METRICS:

        base_value = means.loc[
            "Base", metric
        ]

        weather_value = means.loc[
            "Weather", metric
        ]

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

    improvement = pd.DataFrame(
        improvement
    )

    improvement.to_csv(
        OUT / "improvement_lstm_weather.csv",
        index=False
    )

    # Doi sanh tung cap random seed
    paired = results.pivot(
        index="seed",
        columns="condition",
        values=METRICS
    )

    paired_rows = []

    for seed in SEEDS:

        for metric in METRICS:

            b = paired.loc[
                seed, (metric, "Base")
            ]

            w = paired.loc[
                seed, (metric, "Weather")
            ]

            paired_rows.append({
                "seed": seed,
                "metric": metric,
                "base": b,
                "weather": w,
                "error_reduction": b - w,
                "improvement_percent":
                    (b - w) / b * 100,
            })

    pd.DataFrame(paired_rows).to_csv(
        OUT / "paired_lstm_weather.csv",
        index=False
    )

    return summary, means, improvement


# ==================================================
# 8. BIEU DO SO SANH DO CHINH XAC
# ==================================================

def plot_accuracy(means):

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    for ax, metric, unit in zip(
        axes, METRICS, UNITS
    ):

        values = [
            means.loc["Base", metric],
            means.loc["Weather", metric]
        ]

        bars = ax.bar(
            LABELS,
            values,
            color=COLORS,
            width=0.55
        )

        ax.set_title(metric)
        ax.set_ylabel(unit)

        ax.set_ylim(
            0, max(values) * 1.18
        )

        ax.grid(axis="y", alpha=0.25)

        decimals = (
            4 if metric == "MAPE (%)" else 2
        )

        ax.bar_label(
            bars,
            labels=[
                f"{v:.{decimals}f}"
                for v in values
            ],
            padding=4
        )

    fig.suptitle(
        "So sánh độ chính xác LSTM trước và sau "
        "khi bổ sung thời tiết",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "accuracy_lstm_weather.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 9. BIEU DO KET QUA QUA 10 LAN
# ==================================================

def plot_runs(results):

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    for ax, metric, unit in zip(
        axes, METRICS, UNITS
    ):

        for condition, label, color in zip(
            CONDITIONS, LABELS, COLORS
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
        "Kết quả LSTM qua 10 lần thực nghiệm "
        "trong hai điều kiện",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "metrics_10_runs_lstm_weather.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 10. BIEU DO BOXPLOT
# ==================================================

def plot_boxplot(results):

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    for ax, metric, unit in zip(
        axes, METRICS, UNITS
    ):

        values = [
            results.loc[
                results["condition"] == condition,
                metric
            ].to_numpy()
            for condition in CONDITIONS
        ]

        bp = ax.boxplot(
            values,
            patch_artist=True,
            showmeans=True
        )

        ax.set_xticks([1, 2])
        ax.set_xticklabels(LABELS)

        for patch, color in zip(
            bp["boxes"], COLORS
        ):

            patch.set_facecolor(color)
            patch.set_alpha(0.55)

        ax.set_title(metric)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Phân bố kết quả LSTM trước và sau "
        "khi bổ sung thời tiết",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "boxplot_lstm_weather.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 11. BIEU DO DU BAO 7 NGAY CUOI
# ==================================================

def plot_forecast(pred_all):

    fig, axes = plt.subplots(
        2, 1,
        figsize=(15, 8),
        sharex=True,
        sharey=True
    )

    for ax, condition, label, color in zip(
        axes,
        CONDITIONS,
        LABELS,
        COLORS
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
            label="Dự báo LSTM"
        )

        ax.set_title(label)
        ax.set_ylabel("Phụ tải (MW)")
        ax.grid(alpha=0.25)
        ax.legend()

    axes[-1].set_xlabel("Thời gian")

    fig.suptitle(
        "So sánh dự báo LSTM trong 7 ngày cuối "
        "tập Test (seed 1)",
        fontsize=15
    )

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        OUT / "forecast_lstm_weather_7days.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 12. BIEU DO LEARNING CURVE CUA SEED 1
# ==================================================

def plot_learning_curve():

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5),
        sharey=True
    )

    for ax, condition, label in zip(
        axes, CONDITIONS, LABELS
    ):

        history = pd.read_csv(
            OUT / "histories" /
            f"history_{condition.lower()}_seed_1.csv"
        )

        best_epoch = int(
            history.loc[
                history["val_loss"].idxmin(),
                "epoch"
            ]
        )

        ax.plot(
            history["epoch"],
            history["loss"],
            marker="o",
            label="Training Loss"
        )

        ax.plot(
            history["epoch"],
            history["val_loss"],
            marker="s",
            label="Validation Loss"
        )

        ax.axvline(
            best_epoch,
            linestyle="--",
            color="gray",
            label=f"Best epoch: {best_epoch}"
        )

        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss (dữ liệu chuẩn hóa)")

        ax.set_xticks(
            history["epoch"]
        )

        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle(
        "So sánh đường cong học tập LSTM "
        "trong hai điều kiện (seed 1)",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "learning_curve_lstm_weather.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 13. CHUONG TRINH CHINH
# ==================================================

def main():

    print("=" * 65)
    print("THUC NGHIEM DOI CHUNG LSTM")
    print("=" * 65)

    print("Cau hinh:", CONFIG)
    print("Random seeds:", SEEDS)

    print(
        "Keras backend:",
        keras.backend.backend()
    )

    datasets = load_datasets()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Bao ve ket qua da co
    if any(OUT.iterdir()):

        raise FileExistsError(
            "Thu muc da co ket qua. "
            "Hay sao luu truoc khi chay lai."
        )

    (OUT / "histories").mkdir(
        exist_ok=True
    )

    (OUT / "predictions").mkdir(
        exist_ok=True
    )

    rows = []
    predictions = []

    total_runs = (
        len(CONDITIONS) * len(SEEDS)
    )

    run = 0

    # Xu ly lan luot tung dieu kien
    # de han che su dung RAM
    for condition in CONDITIONS:

        data = prepare_data(
            datasets[condition],
            condition
        )

        for seed in SEEDS:

            run += 1

            print("\n" + "=" * 65)

            print(
                f"Lan {run}/{total_runs} | "
                f"{condition} | Seed {seed}"
            )

            print("=" * 65)

            row, pred_df = run_experiment(
                data,
                condition,
                seed
            )

            rows.append(row)
            predictions.append(pred_df)

            # Luu ket qua sau moi lan chay
            pd.DataFrame(rows).to_csv(
                OUT / "metrics_lstm_weather.csv",
                index=False
            )

        del data
        gc.collect()

    results = pd.DataFrame(rows)

    pred_all = pd.concat(
        predictions,
        ignore_index=True
    )

    assert len(results) == 20

    assert len(pred_all) == (
        20 * 29045
    )

    assert not results.duplicated(
        ["condition", "seed"]
    ).any()

    summary, means, improvement = summarize(
        results,
        pred_all
    )

    # Tao cac bieu do
    plt.rcParams["font.family"] = "DejaVu Sans"

    plot_accuracy(means)
    plot_runs(results)
    plot_boxplot(results)
    plot_forecast(pred_all)
    plot_learning_curve()

    # In ket qua tong hop
    print("\n" + "=" * 65)
    print("KET QUA 20 LAN THUC NGHIEM")
    print("=" * 65)

    print(
        results[
            [
                "condition",
                "seed",
                "n_features",
                "epochs_run",
                "best_epoch"
            ]
            + METRICS
            + [
                "fit_seconds",
                "predict_seconds"
            ]
        ].to_string(index=False)
    )

    print("\nTHONG KE TONG HOP:")
    print(summary.T.round(6).to_string())

    print("\nTY LE CAI THIEN:")
    print(
        improvement.round(6).to_string(
            index=False
        )
    )

    print("\nSO CAP SEED DUOC CAI THIEN:")

    for metric in METRICS:

        paired = results.pivot(
            index="seed",
            columns="condition",
            values=metric
        )

        count = (
            paired["Weather"] < paired["Base"]
        ).sum()

        print(
            f"{metric}: {count}/{len(SEEDS)}"
        )

    print(
        "\nTong so lan thuc nghiem:",
        len(results)
    )

    print(
        "Tong so gia tri du bao:",
        len(pred_all)
    )

    print(
        "Tong thoi gian huan luyen:",
        f"{results['fit_seconds'].sum():.3f} giay"
    )

    print("\nThu muc ket qua:", OUT)

    for file in sorted(OUT.iterdir()):

        print("-", file.name)

    print("\nHOAN THANH THUC NGHIEM LSTM")


if __name__ == "__main__":

    main()
