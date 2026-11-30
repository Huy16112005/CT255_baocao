
"""CT255 - Toi uu LSTM MO RONG bang Optuna TPE.

File: src/18_optuna_lstm_mo_rong.py

Chay 30 thu nghiem:
    python3 src/18_optuna_lstm_mo_rong.py --mode full --trials 30

Ve lai bieu do:
    python3 src/18_optuna_lstm_mo_rong.py --mode full --plot-only

Ket qua luu rieng, khong ghi de 30 thu nghiem cu.
"""

from __future__ import annotations

import os
import importlib.util

if importlib.util.find_spec("tensorflow") is None:
    os.environ.setdefault("KERAS_BACKEND", "torch")

os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import gc
import json
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import keras

from sklearn.preprocessing import StandardScaler
from optuna.trial import TrialState

from _tuning_shared import eligible_mask
from _tuning_shared import (
    get_sets,
    evaluate,
    output_dir,
    record_csv,
)


# ==========================================
# 1. CAU HINH
# ==========================================

SEED = 42
LOOKBACK = 24
PATIENCE = 3

# Thu nghiem 1:
# Dung dung sieu tham so cua LSTM co so o muc c.

FIRST_TRIAL = {
    "units": 32,
    "dense_units": 16,
    "learning_rate": 0.001,
    "batch_size": 32,
    "dropout": 0.0,
}

# Khong gian tim kiem mo rong

SPACE = {
    "units": [16, 32, 64],
    "dense_units": [8, 16, 32],
    "learning_rate": [0.0005, 0.001, 0.002],
    "batch_size": [32, 64, 128, 256],
    "dropout": [0.0, 0.1, 0.2],
}


# ==========================================
# 2. DOC CAC THU NGHIEM
# ==========================================

def get_rows(study):

    rows = []

    for trial in study.trials:

        if trial.state in (
            TrialState.RUNNING,
            TrialState.WAITING,
        ):
            continue

        row = {
            "trial": trial.number + 1,
            **trial.params,
            "status": (
                "ok"
                if trial.state == TrialState.COMPLETE
                else "error"
            ),
            "is_first_config": int(
                trial.params == FIRST_TRIAL
            ),
            **trial.user_attrs,
        }

        if (
            trial.state == TrialState.COMPLETE
            and trial.value is not None
        ):
            row["MAE"] = float(trial.value)

        rows.append(row)

    return sorted(
        rows,
        key=lambda r: r["trial"],
    )


# ==========================================
# 3. LUU KET QUA
# ==========================================

def save_results(study, folder, meta):

    rows = get_rows(study)

    record_csv(rows, folder)

    valid = [
        row
        for row in rows
        if (
            row["status"] == "ok"
            and np.isfinite(
                pd.to_numeric(
                    row.get("MAE"),
                    errors="coerce",
                )
            )
        )
    ]

    best = (
        min(
            valid,
            key=lambda r: float(r["MAE"]),
        )
        if valid
        else None
    )

    (
        folder / "sieu_tham_so_tot_nhat.json"
    ).write_text(
        json.dumps(
            best or {
                "status": "chua_co_ket_qua"
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        folder / "thong_tin_chay.json"
    ).write_text(
        json.dumps(
            {
                **meta,
                "completed_trials": len(rows),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return rows, best


# ==========================================
# 4. VE HAI BIEU DO OPTUNA
# ==========================================

def plot_grid(rows, folder, total):

    df = pd.DataFrame(rows)

    if df.empty or "MAE" not in df.columns:
        print("Chua co ket qua de ve bieu do.")
        return

    df = (
        df.sort_values("trial")
        .copy()
    )

    df["MAE"] = pd.to_numeric(
        df["MAE"],
        errors="coerce",
    )

    good = (
        df["status"].eq("ok")
        & np.isfinite(df["MAE"])
    )

    if not good.any():
        print("Khong co thu nghiem thanh cong.")
        return

    best = (
        df.loc[good]
        .sort_values(["MAE", "trial"])
        .iloc[0]
    )

    best_trial = int(best["trial"])
    best_mae = float(best["MAE"])

    trials = df["trial"].to_numpy(
        dtype=int
    )

    maes = df["MAE"].to_numpy(
        dtype=float
    )

    ok = good.to_numpy()

    # --------------------------------------
    # HINH 1: SO SANH MAE
    # --------------------------------------

    fig, ax = plt.subplots(
        figsize=(
            max(13, total * 0.72),
            6.5,
        )
    )

    colors = []

    for trial_number, valid in zip(
        trials,
        ok,
    ):

        if not valid:
            colors.append("#a6aab3")

        elif int(trial_number) == best_trial:
            colors.append("#25825b")

        else:
            colors.append("#2785b8")

    bars = ax.bar(
        np.arange(len(df)),
        np.nan_to_num(
            maes,
            nan=0.0,
        ),
        color=colors,
        width=0.76,
    )

    for bar, value, valid in zip(
        bars,
        maes,
        ok,
    ):

        if not valid:
            bar.set_hatch("//")

        label = (
            f"{value:.2f}"
            if np.isfinite(value)
            else "Lỗi"
        )

        if not valid:
            label += "*"

        ax.annotate(
            label,
            (
                bar.get_x()
                + bar.get_width() / 2,
                bar.get_height(),
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=8,
        )

    ax.set_xticks(
        np.arange(len(df))
    )

    ax.set_xticklabels(
        [
            f"Thử nghiệm {n}"
            for n in trials
        ],
        rotation=55,
        ha="right",
        fontsize=9,
    )

    ax.set_title(
        f"So sánh MAE giữa {len(df)} "
        "thử nghiệm LSTM bằng Optuna (TPE)"
    )

    ax.set_xlabel("Các thử nghiệm")

    ax.set_ylabel(
        "MAE trên tập xác thực (MW)"
    )

    ax.set_ylim(
        0,
        max(
            maes[np.isfinite(maes)]
        ) * 1.23,
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.set_axisbelow(True)

    ax.text(
        0.99,
        0.96,
        (
            f"Tốt nhất: Thử nghiệm {best_trial} "
            f"| MAE = {best_mae:.2f} MW"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox=dict(
            facecolor="white",
            edgecolor="0.8",
            alpha=0.9,
        ),
    )

    fig.tight_layout()

    path1 = (
        folder
        / f"so_sanh_mae_lstm_optuna{total}.png"
    )

    fig.savefig(
        path1,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------
    # HINH 2: TIEN TRINH OPTUNA
    # --------------------------------------

    values = np.where(
        ok,
        maes,
        np.nan,
    )

    best_so_far = []
    current = float("inf")

    for value in values:

        if np.isfinite(value):
            current = min(
                current,
                float(value),
            )

        best_so_far.append(
            current
            if np.isfinite(current)
            else np.nan
        )

    fig, ax = plt.subplots(
        figsize=(12, 5.5)
    )

    ax.plot(
        trials,
        values,
        "-o",
        label="MAE từng thử nghiệm thành công",
    )

    ax.plot(
        trials,
        best_so_far,
        linewidth=2.6,
        label="MAE tốt nhất tích lũy",
    )

    ax.scatter(
        [best_trial],
        [best_mae],
        s=100,
        color="#25825b",
        zorder=5,
        label=(
            f"Tốt nhất: Thử nghiệm {best_trial} "
            f"({best_mae:.2f} MW)"
        ),
    )

    ax.set_xticks(trials)

    ax.set_xlabel(
        "Số thứ tự thử nghiệm"
    )

    ax.set_ylabel(
        "MAE trên tập xác thực (MW)"
    )

    ax.set_title(
        "Tiến trình tối ưu siêu tham số "
        "LSTM bằng Optuna (TPE)"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    path2 = (
        folder / "tien_trinh_optuna_lstm.png"
    )

    fig.savefig(
        path2,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nHai bieu do Optuna:")
    print(path1)
    print(path2)


# ==========================================
# 5. SO SANH VOI LSTM CO SO
# ==========================================

def compare_baseline(
    rows,
    folder,
    mode,
    train_rows,
    val_rows,
    feature_count,
    epochs,
):

    baseline_path = (
        output_dir(
            "lstm/mac_dinh",
            mode,
        )
        / "ket_qua_lstm_mac_dinh.csv"
    )

    if not baseline_path.exists():

        print(
            "Chua thay ket qua LSTM co so. "
            "Bo qua bieu do so sanh."
        )

        return

    baseline = (
        pd.read_csv(baseline_path)
        .iloc[0]
    )

    required = {
        "train_rows": train_rows,
        "val_rows": val_rows,
        "feature_count": feature_count,
        "lookback": LOOKBACK,
        "max_epochs": epochs,
    }

    for key, expected in required.items():

        if (
            key not in baseline
            or int(baseline[key]) != expected
        ):

            print(
                f"Khong so sanh: {key} "
                "cua LSTM co so khac Optuna."
            )

            return

    valid = [
        row
        for row in rows
        if (
            row["status"] == "ok"
            and np.isfinite(
                pd.to_numeric(
                    row.get("MAE"),
                    errors="coerce",
                )
            )
        )
    ]

    if not valid:
        return

    best = min(
        valid,
        key=lambda r: float(r["MAE"]),
    )

    metrics = [
        ("MAE", "MW"),
        ("RMSE", "MW"),
        ("MAPE (%)", "%"),
    ]

    table = []

    for metric, unit in metrics:

        a = float(
            baseline[metric]
        )

        b = float(
            best[metric]
        )

        table.append({
            "Chi so": metric,
            "Don vi": unit,
            "LSTM co so": a,
            "LSTM sau Optuna": b,
            "Muc giam (%)": (
                (a - b) / a * 100
                if a != 0
                else np.nan
            ),
        })

    result = pd.DataFrame(table)

    csv_path = (
        folder
        / "so_sanh_mac_dinh_toi_uu_lstm.csv"
    )

    result.to_csv(
        csv_path,
        index=False,
        float_format="%.6f",
    )

    # --------------------------------------
    # HINH 3: SO SANH MAE TRUOC / SAU
    # --------------------------------------

    a = float(
        baseline["MAE"]
    )

    b = float(
        best["MAE"]
    )

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5)
    )

    bars = ax.bar(
        [
            "LSTM cơ sở",
            "LSTM sau Optuna",
        ],
        [a, b],
        color=[
            "#8994a5",
            "#25825b",
        ],
        width=0.55,
    )

    for bar, value in zip(
        bars,
        [a, b],
    ):

        ax.annotate(
            f"{value:.2f} MW",
            (
                bar.get_x()
                + bar.get_width() / 2,
                value,
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            weight="bold",
        )

    ax.set_ylim(
        0,
        max(a, b) * 1.20,
    )

    ax.set_ylabel(
        "MAE trên tập xác thực (MW)"
    )

    ax.set_title(
        "So sánh LSTM cơ sở và LSTM sau Optuna"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    image_path = (
        folder
        / "so_sanh_mac_dinh_toi_uu_lstm.png"
    )

    fig.savefig(
        image_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nSO SANH VOI LSTM CO SO")

    print(
        result.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print("Da luu:", csv_path)
    print("Da luu:", image_path)


# ==========================================
# 6. CHUONG TRINH CHINH
# ==========================================

def run(
    mode="full",
    trials=None,
    val_hours=None,
    train_hours=None,
    epochs=None,
    plot_only=False,
    representative=False,
):

    total = (
        trials
        if trials is not None
        else (
            5 if mode == "quick" else 30
        )
    )

    max_epochs = (
        epochs
        if epochs is not None
        else (
            6 if mode == "quick" else 15
        )
    )

    if representative:
        total = 2

    if total < 1 or max_epochs < 1:
        raise ValueError(
            "trials va epochs phai >= 1"
        )

    # THU MUC MOI, KHONG GHI DE NGHIEN CUU CU
    folder = output_dir(
        "lstm_representative"
        if representative else "lstm",
        mode
    )

    csv_path = (
        folder / "cac_lan_thu.csv"
    )

    meta_path = (
        folder / "thong_tin_chay.json"
    )

    # --------------------------------------
    # CHI VE LAI BIEU DO
    # --------------------------------------

    if plot_only:

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Chua co ket qua: {csv_path}"
            )

        df = pd.read_csv(csv_path)

        if (
            trials is None
            and meta_path.exists()
        ):

            saved_meta = json.loads(
                meta_path.read_text(
                    encoding="utf-8"
                )
            )

            total = int(
                saved_meta["target_trials"]
            )

        rows = df.to_dict("records")

        plot_grid(
            rows,
            folder,
            total,
        )

        if meta_path.exists():

            meta = json.loads(
                meta_path.read_text(
                    encoding="utf-8"
                )
            )

            compare_baseline(
                rows,
                folder,
                mode,
                int(meta["train_rows"]),
                int(meta["val_rows"]),
                int(meta["features"]),
                int(meta["max_epochs"]),
            )

        return

    # --------------------------------------
    # CHIA TRAIN / VALIDATION
    # --------------------------------------

    train, val, ntest = get_sets(
        mode,
        val_hours,
    )

    n_train = train_hours or (
        4000
        if mode == "quick"
        else len(train)
    )

    selected = train.iloc[
        -min(n_train, len(train)):
    ]

    features = [
        col
        for col in train.columns
        if col != "MW"
    ]

    if len(selected) <= LOOKBACK:
        raise ValueError(
            "Khong du du lieu de tao chuoi 24 gio."
        )

    # --------------------------------------
    # CHUAN HOA NHU LSTM CO SO
    # --------------------------------------

    train_valid = eligible_mask(selected.index)

    val_valid = eligible_mask(
        val.index, evaluation=True
    )

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    xtr = scaler_x.fit_transform(
        selected[features]
    ).astype(np.float32)

    scaler_y.fit(
        selected.loc[train_valid, ["MW"]]
    )

    ytr = scaler_y.transform(
        selected[["MW"]]
    ).astype(np.float32).ravel()

    xval = scaler_x.transform(
        val[features]
    ).astype(np.float32)

    yval_scaled = scaler_y.transform(
        val[["MW"]]
    ).astype(np.float32)

    # --------------------------------------
    # TAO CUA SO 24 GIO
    # --------------------------------------

    xtr_win = (
        np.lib.stride_tricks.sliding_window_view(
            xtr,
            LOOKBACK,
            axis=0,
        )
        .transpose(0, 2, 1)
        .copy()
    )

    ytr_win = ytr[
        LOOKBACK - 1:
    ]

    context = np.concatenate(
        [
            xtr[-(LOOKBACK - 1):],
            xval,
        ],
        axis=0,
    )

    xval_win = (
        np.lib.stride_tricks.sliding_window_view(
            context,
            LOOKBACK,
            axis=0,
        )
        .transpose(0, 2, 1)
        .copy()
    )

    assert len(xtr_win) == len(ytr_win)
    assert len(xval_win) == len(val)

    # Construct all chronological windows FIRST.
    # Then remove windows with invalid target values.
    window_valid = train_valid[LOOKBACK - 1:]

    assert len(window_valid) == len(xtr_win)

    xtr_win = xtr_win[window_valid]
    ytr_win = ytr_win[window_valid]

    print("Eligible LSTM training windows:", len(xtr_win))
    print("Eligible Validation targets:", val_valid.sum())

    # --------------------------------------
    # THONG TIN THUC NGHIEM
    # --------------------------------------

    meta = {
        "method": "Optuna TPE - mo rong batch_size",
        "target_trials": total,
        "search_space": SPACE,
        "seed": SEED,
        "lookback": LOOKBACK,
        "train_rows": len(selected),
        "val_rows": len(val),
        "train_start": str(
            selected.index.min()
        ),
        "train_end": str(
            selected.index.max()
        ),
        "val_start": str(
            val.index.min()
        ),
        "val_end": str(
            val.index.max()
        ),
        "features": len(features),
        "max_epochs": max_epochs,
        "patience": PATIENCE,
        "test_rows_not_used": ntest,
        "keras_backend": keras.backend.backend(),
    }

    # SQLite luu tung thu nghiem
    db_path = (
        folder / "optuna_lstm.db"
    )

    # Kiem tra dieu kien truoc khi chay tiep
    if (
        db_path.exists()
        and meta_path.exists()
    ):

        previous = json.loads(
            meta_path.read_text(
                encoding="utf-8"
            )
        )

        for field in (
            "search_space",
            "seed",
            "lookback",
            "train_rows",
            "val_rows",
            "train_start",
            "train_end",
            "val_start",
            "val_end",
            "features",
            "max_epochs",
            "patience",
            "keras_backend",
        ):

            if previous.get(field) != meta.get(field):

                raise ValueError(
                    f"Thong so {field} "
                    "khac lan chay truoc."
                )

    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    sampler = optuna.samplers.TPESampler(
        seed=SEED,
        n_startup_trials=5,
    )

    study = optuna.create_study(
        study_name=f"ct255_lstm_mo_rong_{mode}",
        direction="minimize",
        sampler=sampler,
        storage=(
            f"sqlite:///{db_path.as_posix()}"
        ),
        load_if_exists=True,
    )

    # Thu nghiem 1 dung dung cau hinh LSTM co so
    if len(study.trials) == 0:

        study.enqueue_trial(
            FIRST_TRIAL
        )

        if representative:
            study.enqueue_trial({
                "units": 16,
                "dense_units": 8,
                "learning_rate": 0.001,
                "batch_size": 64,
                "dropout": 0.0
            })

    print("\nLSTM - OPTUNA TPE MO RONG")

    print(
        "Backend:",
        keras.backend.backend(),
    )

    print(
        f"Train: {len(selected)} | "
        f"Validation: {len(val)} | "
        f"So dac trung: {len(features)} | "
        f"LOOKBACK: {LOOKBACK}"
    )

    done_trials = sum(
        trial.state not in (
            TrialState.WAITING,
            TrialState.RUNNING,
        )
        for trial in study.trials
    )

    print(
        f"So thu nghiem da luu: "
        f"{done_trials}/{total} | "
        f"Epoch toi da: {max_epochs}"
    )

    print(
        "Tap Test khong duoc su dung "
        "de chon sieu tham so."
    )

    # ======================================
    # HUAN LUYEN MOT THU NGHIEM
    # ======================================

    def objective(trial):

        cfg = {
            key: trial.suggest_categorical(
                key,
                values,
            )
            for key, values in SPACE.items()
        }

        started = time.monotonic()

        print(
            f"\nLSTM - Thu nghiem "
            f"{trial.number + 1}/{total}: "
            f"{cfg}",
            flush=True,
        )

        model = None

        try:

            keras.backend.clear_session()

            keras.utils.set_random_seed(
                SEED
            )

            model = keras.Sequential([
                keras.layers.Input(
                    shape=(
                        LOOKBACK,
                        len(features),
                    )
                ),

                keras.layers.LSTM(
                    cfg["units"],
                    dropout=cfg["dropout"],
                ),

                keras.layers.Dense(
                    cfg["dense_units"],
                    activation="relu",
                ),

                keras.layers.Dense(1),
            ])

            model.compile(
                optimizer=keras.optimizers.Adam(
                    learning_rate=(
                        cfg["learning_rate"]
                    )
                ),
                loss="mse",
            )

            early_stop = (
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=PATIENCE,
                    restore_best_weights=True,
                )
            )

            history = model.fit(
                xtr_win,
                ytr_win,

                validation_data=(
                    xval_win[val_valid],
                    yval_scaled[val_valid],
                ),

                epochs=max_epochs,

                batch_size=(
                    cfg["batch_size"]
                ),

                shuffle=False,

                verbose=0,

                callbacks=[early_stop],
            )

            # ------------------------------
            # DU BAO VALIDATION
            # ------------------------------

            scaled = model.predict(
                xval_win,
                batch_size=(
                    cfg["batch_size"]
                ),
                verbose=0,
            )

            predictions = (
                scaler_y.inverse_transform(
                    scaled.reshape(-1, 1)
                )
                .ravel()
            )

            metrics = evaluate(
                val["MW"].to_numpy(),
                predictions,
                eligible=val_valid,
            )

            for key, value in metrics.items():

                trial.set_user_attr(
                    key,
                    float(value),
                )

            trial.set_user_attr(
                "epochs_ran",
                len(history.history["loss"]),
            )

            trial.set_user_attr(
                "best_epoch",
                int(
                    np.argmin(
                        history.history["val_loss"]
                    ) + 1
                ),
            )

            trial.set_user_attr(
                "seconds",
                round(
                    time.monotonic() - started,
                    2,
                ),
            )

            print(
                f"  => MAE={metrics['MAE']:.2f} MW | "
                f"RMSE={metrics['RMSE']:.2f} MW | "
                f"MAPE={metrics['MAPE (%)']:.2f}%",
                flush=True,
            )

            return float(
                metrics["MAE"]
            )

        except Exception as exc:

            trial.set_user_attr(
                "error",
                str(exc)[:300],
            )

            trial.set_user_attr(
                "seconds",
                round(
                    time.monotonic() - started,
                    2,
                ),
            )

            print(
                f"  => Loi: {exc}",
                flush=True,
            )

            raise

        finally:

            if model is not None:
                del model

            keras.backend.clear_session()
            gc.collect()

    # ======================================
    # LUU SAU MOI THU NGHIEM
    # ======================================

    def on_complete(study, trial):

        save_results(
            study,
            folder,
            meta,
        )

        print(
            f"Da luu: {len(get_rows(study))} "
            "thu nghiem",
            flush=True,
        )

    # --------------------------------------
    # CHAY TIEP TU SQLITE
    # --------------------------------------

    remaining = max(
        0,
        total - done_trials,
    )

    try:

        if remaining:

            study.optimize(
                objective,
                n_trials=remaining,
                callbacks=[on_complete],
                catch=(Exception,),
                show_progress_bar=False,
            )

        else:

            print(
                "Da du so thu nghiem, "
                "khong huan luyen lai."
            )

    except KeyboardInterrupt:

        print(
            "\nDa dung. Chay lai cung lenh "
            "de tiep tuc tu SQLite."
        )

    # --------------------------------------
    # TONG HOP KET QUA
    # --------------------------------------

    rows, best = save_results(
        study,
        folder,
        meta,
    )

    if best:

        print(
            "\nSIEU THAM SO TOT NHAT "
            "TREN VALIDATION"
        )

        print(
            "Thu nghiem:",
            best["trial"],
        )

        for key in SPACE:

            print(
                f"{key}: {best[key]}"
            )

        print(
            f"MAE={best['MAE']:.2f} MW | "
            f"RMSE={best['RMSE']:.2f} MW | "
            f"MAPE={best['MAPE (%)']:.2f}%"
        )

        plot_grid(
            rows,
            folder,
            total,
        )

        compare_baseline(
            rows,
            folder,
            mode,
            len(selected),
            len(val),
            len(features),
            max_epochs,
        )

    else:

        print(
            "Chua co thu nghiem thanh cong."
        )

    print(
        "\nKet qua luu trong:",
        folder,
    )


# ==========================================
# 7. CHAY CHUONG TRINH
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="full",
    )

    parser.add_argument(
        "--trials",
        type=int,
    )

    parser.add_argument(
        "--val-hours",
        type=int,
    )

    parser.add_argument(
        "--train-hours",
        type=int,
    )

    parser.add_argument(
        "--epochs",
        type=int,
    )

    parser.add_argument(
        "--plot-only",
        action="store_true",
    )

    parser.add_argument(
        "--representative",
        action="store_true"
    )

    run(**vars(parser.parse_args()))
