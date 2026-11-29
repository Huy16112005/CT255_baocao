
"""CT255 - LSTM co so, de so sanh voi LSTM sau Optuna.

Dat: src/17_lstm_mac_dinh.py

Chay chinh thuc:
    python3 src/17_lstm_mac_dinh.py --mode full

Ve lai bieu do, khong huan luyen:
    python3 src/17_lstm_mac_dinh.py --mode full --plot-only

KHONG sua 03_train_lstm.py hay 12_optuna_lstm.py.
"""

from __future__ import annotations

import os
import importlib.util

# Giong file Optuna LSTM:
# Neu may khong co TensorFlow thi dung Keras + PyTorch.
if importlib.util.find_spec("tensorflow") is None:
    os.environ.setdefault("KERAS_BACKEND", "torch")

os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import keras

from sklearn.preprocessing import StandardScaler

from _tuning_shared import (
    get_sets,
    evaluate,
    output_dir,
)


# ==========================================
# 1. CAU HINH MO HINH CO SO
# ==========================================

SEED = 42

LOOKBACK = 24

# Kien truc co so do nhom xac dinh
LSTM_UNITS = 32
DENSE_UNITS = 16

# Batch size mac dinh cua Keras model.fit
BATCH_SIZE = 32

# Ngan sach huan luyen chung voi Optuna
EPOCHS = 15
PATIENCE = 3


# ==========================================
# 2. VE BA HINH MINH CHUNG
# ==========================================

def ve_hinh(
    du_bao: pd.DataFrame,
    lich_su: pd.DataFrame,
    chi_so: dict,
    folder,
):

    mae = float(chi_so["MAE"])
    rmse = float(chi_so["RMSE"])
    mape = float(chi_so["MAPE (%)"])

    # --------------------------------------
    # HINH 1: CAC CHI SO DANH GIA
    # --------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 5.5)
    )

    bars = ax.bar(
        ["MAE", "RMSE"],
        [mae, rmse],
        width=0.52,
    )

    for bar, value in zip(
        bars, [mae, rmse]
    ):

        ax.annotate(
            f"{value:.2f} MW",
            (
                bar.get_x() + bar.get_width() / 2,
                value,
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            weight="bold",
        )

    ax.set_ylim(
        0,
        max(mae, rmse) * 1.25,
    )

    ax.set_title(
        "Kết quả đánh giá LSTM cơ sở trước tối ưu"
    )

    ax.set_ylabel(
        "Sai số trên tập xác thực (MW)"
    )

    ax.text(
        0.98,
        0.94,
        f"MAPE = {mape:.2f}%",
        ha="right",
        va="top",
        transform=ax.transAxes,
        bbox={
            "facecolor": "white",
            "edgecolor": "0.7",
        },
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    hinh1 = (
        folder / "hinh_chi_so_lstm_mac_dinh.png"
    )

    fig.savefig(
        hinh1,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------
    # HINH 2: LEARNING CURVE
    # --------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.plot(
        lich_su["epoch"],
        lich_su["loss"],
        "-o",
        label="Train Loss",
        markersize=4,
    )

    ax.plot(
        lich_su["epoch"],
        lich_su["val_loss"],
        "-o",
        label="Validation Loss",
        markersize=4,
    )

    ax.set_title(
        "Learning Curve – LSTM cơ sở trước tối ưu"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel(
        "MSE trên dữ liệu chuẩn hóa"
    )

    ax.set_xticks(
        lich_su["epoch"].astype(int).tolist()
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    hinh2 = (
        folder / "hinh_learning_curve_lstm_mac_dinh.png"
    )

    fig.savefig(
        hinh2,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------
    # HINH 3: DU BAO 7 NGAY CUOI
    # --------------------------------------

    # Chi ve 168 gio cuoi cho de quan sat.
    # MAE/RMSE/MAPE tinh tren TOAN BO Validation.

    view = du_bao.tail(
        min(168, len(du_bao))
    )

    fig, ax = plt.subplots(
        figsize=(13, 5.5)
    )

    ax.plot(
        view.index,
        view["ThucTe_MW"],
        label="Phụ tải thực tế",
        linewidth=1.8,
    )

    ax.plot(
        view.index,
        view["DuBao_MW"],
        label="LSTM cơ sở",
        linewidth=1.5,
    )

    ax.set_title(
        "LSTM cơ sở – "
        "Dự báo 7 ngày cuối tập xác thực"
    )

    ax.set_xlabel("Thời gian")
    ax.set_ylabel("Phụ tải điện (MW)")

    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")

    ax.text(
        0.99,
        0.04,
        (
            f"Chỉ số trên toàn bộ Validation "
            f"({len(du_bao):,} giờ)\n"
            f"MAE = {mae:.2f} MW | "
            f"RMSE = {rmse:.2f} MW | "
            f"MAPE = {mape:.2f}%"
        ),
        ha="right",
        va="bottom",
        fontsize=9,
        transform=ax.transAxes,
        bbox={
            "facecolor": "white",
            "edgecolor": "0.7",
            "alpha": 0.92,
        },
    )

    fig.autofmt_xdate()
    fig.tight_layout()

    hinh3 = (
        folder / "hinh_du_bao_lstm_mac_dinh_7_ngay.png"
    )

    fig.savefig(
        hinh3,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nDA LUU BA HINH MINH CHUNG:")
    print(hinh1)
    print(hinh2)
    print(hinh3)


# ==========================================
# 3. HUAN LUYEN LSTM CO SO
# ==========================================

def chay(
    mode="full",
    val_hours=None,
    train_hours=None,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    plot_only=False,
    force=False,
):

    # Thu muc rieng, khong ghi de Optuna
    folder = output_dir(
        "lstm/mac_dinh",
        mode,
    )

    path_ket_qua = (
        folder / "ket_qua_lstm_mac_dinh.csv"
    )

    path_du_bao = (
        folder / "du_bao_validation_lstm_mac_dinh.csv"
    )

    path_lich_su = (
        folder / "lich_su_huan_luyen_lstm_mac_dinh.csv"
    )

    path_cau_hinh = (
        folder / "cau_hinh_lstm_mac_dinh.json"
    )

    # --------------------------------------
    # CHI VE LAI BIEU DO
    # --------------------------------------

    if plot_only:

        for p in [
            path_ket_qua,
            path_du_bao,
            path_lich_su,
        ]:
            if not p.exists():
                raise FileNotFoundError(
                    f"Chua co file: {p}"
                )

        result = (
            pd.read_csv(path_ket_qua)
            .iloc[0]
            .to_dict()
        )

        du_bao = pd.read_csv(
            path_du_bao,
            index_col="Datetime",
            parse_dates=True,
        )

        lich_su = pd.read_csv(
            path_lich_su
        )

        ve_hinh(
            du_bao,
            lich_su,
            result,
            folder,
        )

        return

    if int(epochs) < 1 or int(batch_size) < 1:
        raise ValueError(
            "epochs va batch_size phai >= 1"
        )

    # Neu da co ket qua thi khong huan luyen lai
    # tru khi dung --force

    if path_ket_qua.exists() and not force:

        old = (
            pd.read_csv(path_ket_qua)
            .iloc[0]
            .to_dict()
        )

        old_epochs = int(
            old.get("max_epochs", -1)
        )

        old_batch = int(
            old.get("batch_size", -1)
        )

        if (
            old_epochs != epochs
            or old_batch != batch_size
        ):
            raise ValueError(
                "Da co ket qua voi epochs/batch_size "
                "khac. Dung --force de chay lai."
            )

        print(
            "Da co ket qua LSTM co so. "
            "Dung --plot-only de ve lai "
            "hoac --force de huan luyen lai."
        )

        print(
            f"MAE = {float(old['MAE']):.2f} MW"
        )

        print(
            f"RMSE = {float(old['RMSE']):.2f} MW"
        )

        print(
            f"MAPE = {float(old['MAPE (%)']):.2f}%"
        )

        return

    # --------------------------------------
    # DOC DU LIEU TRAIN / VALIDATION
    # --------------------------------------

    train, val, ntest = get_sets(
        mode,
        val_hours,
    )

    so_dong_train = train_hours or (
        4000
        if mode == "quick"
        else len(train)
    )

    selected = train.iloc[
        -min(so_dong_train, len(train)):
    ]

    features = [
        c for c in train.columns
        if c != "MW"
    ]

    if len(selected) <= LOOKBACK:
        raise ValueError(
            "Tap Train khong du 24 gio"
        )

    # --------------------------------------
    # CHUAN HOA DU LIEU
    # --------------------------------------

    # Giong quy trinh cua 12_optuna_lstm.py:
    # Fit StandardScaler tren Train,
    # khong Fit tren Validation/Test.

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    x_train = scaler_x.fit_transform(
        selected[features]
    ).astype(np.float32)

    y_train = scaler_y.fit_transform(
        selected[["MW"]]
    ).astype(np.float32).ravel()

    x_val = scaler_x.transform(
        val[features]
    ).astype(np.float32)

    y_val_scaled = scaler_y.transform(
        val[["MW"]]
    ).astype(np.float32)

    # --------------------------------------
    # TAO CHUOI DAU VAO 24 GIO
    # --------------------------------------

    x_train_win = (
        np.lib.stride_tricks.sliding_window_view(
            x_train,
            LOOKBACK,
            axis=0,
        )
        .transpose(0, 2, 1)
        .copy()
    )

    y_train_win = y_train[
        LOOKBACK - 1:
    ]

    # Dung 23 gio Train cuoi de tao
    # cua so cho thoi diem Validation dau.

    context = np.concatenate(
        [
            x_train[-(LOOKBACK - 1):],
            x_val,
        ],
        axis=0,
    )

    x_val_win = (
        np.lib.stride_tricks.sliding_window_view(
            context,
            LOOKBACK,
            axis=0,
        )
        .transpose(0, 2, 1)
        .copy()
    )

    assert (
        len(x_train_win)
        == len(y_train_win)
    )

    assert (
        len(x_val_win)
        == len(y_val_scaled)
        == len(val)
    )

    # --------------------------------------
    # KHOI TAO LSTM
    # --------------------------------------

    keras.backend.clear_session()

    keras.utils.set_random_seed(SEED)

    # Kien truc do nhom xac dinh:
    # LSTM(32) -> Dense(16) -> Dense(1)
    #
    # Cac tham so khong truyen vao LSTM
    # su dung mac dinh cua Keras.

    model = keras.Sequential([
        keras.layers.Input(
            shape=(LOOKBACK, len(features))
        ),

        keras.layers.LSTM(
            LSTM_UNITS
        ),

        keras.layers.Dense(
            DENSE_UNITS,
            activation="relu",
        ),

        keras.layers.Dense(1),
    ])

    # Adam() dung learning_rate mac dinh = 0.001
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss="mse",
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
    )

    print("\nLSTM CO SO - CHAY RIENG")

    print(
        "Keras backend:",
        keras.backend.backend(),
    )

    print(
        f"Train: {len(selected)} mau | "
        f"So cua so Train: {len(x_train_win)}"
    )

    print(
        f"Validation: {len(val)} mau | "
        f"Test giu rieng: {ntest}"
    )

    print(
        f"So dac trung: {len(features)} | "
        f"LOOKBACK: {LOOKBACK}"
    )

    print(
        "Kien truc: "
        "LSTM(32) -> Dense(16, ReLU) -> Dense(1)"
    )

    print(
        f"Batch size: {batch_size} | "
        f"Epochs toi da: {epochs} | "
        f"Patience: {PATIENCE}"
    )

    # --------------------------------------
    # HUAN LUYEN MO HINH
    # --------------------------------------

    bat_dau = time.monotonic()

    history = model.fit(
        x_train_win,
        y_train_win,

        validation_data=(
            x_val_win,
            y_val_scaled,
        ),

        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,

        callbacks=[
            early_stop
        ],

        verbose=2,
    )

    # --------------------------------------
    # DU BAO TAP VALIDATION
    # --------------------------------------

    pred_scaled = model.predict(
        x_val_win,
        batch_size=batch_size,
        verbose=0,
    )

    pred = scaler_y.inverse_transform(
        pred_scaled.reshape(-1, 1)
    ).ravel()

    chi_so = evaluate(
        val["MW"].to_numpy(),
        pred,
    )

    elapsed = round(
        time.monotonic() - bat_dau,
        2,
    )

    # --------------------------------------
    # LUU LEARNING CURVE
    # --------------------------------------

    lich_su = pd.DataFrame(
        history.history
    )

    lich_su.insert(
        0,
        "epoch",
        np.arange(
            1,
            len(lich_su) + 1,
        ),
    )

    best_epoch = int(
        lich_su.loc[
            lich_su["val_loss"].idxmin(),
            "epoch",
        ]
    )

    lich_su.to_csv(
        path_lich_su,
        index=False,
        float_format="%.8f",
    )

    # --------------------------------------
    # LUU DU BAO THEO TUNG GIO
    # --------------------------------------

    du_bao = pd.DataFrame(
        {
            "ThucTe_MW": val["MW"].to_numpy(),
            "DuBao_MW": pred,
        },
        index=val.index,
    )

    du_bao["SaiSo_MW"] = (
        du_bao["ThucTe_MW"]
        - du_bao["DuBao_MW"]
    )

    du_bao["SaiSoTuyetDoi_MW"] = (
        du_bao["SaiSo_MW"].abs()
    )

    du_bao.to_csv(
        path_du_bao,
        index_label="Datetime",
        float_format="%.6f",
    )

    # --------------------------------------
    # LUU BANG CHI SO
    # --------------------------------------

    ket_qua = {
        "model": "LSTM co so",

        "status": "ok",

        "train_rows": len(selected),

        "train_windows": len(x_train_win),

        "val_rows": len(val),

        "feature_count": len(features),

        "lookback": LOOKBACK,

        "lstm_units": LSTM_UNITS,

        "dense_units": DENSE_UNITS,

        "optimizer": "Adam",

        "learning_rate": 0.001,

        "batch_size": batch_size,

        "max_epochs": epochs,

        "epochs_ran": len(lich_su),

        "best_epoch": best_epoch,

        **chi_so,

        "seconds": elapsed,
    }

    pd.DataFrame([
        ket_qua
    ]).to_csv(
        path_ket_qua,
        index=False,
        float_format="%.6f",
    )

    # --------------------------------------
    # LUU CAU HINH JSON
    # --------------------------------------

    cau_hinh = {
        "keras_version": keras.__version__,

        "keras_backend": (
            keras.backend.backend()
        ),

        "seed": SEED,

        "model_architecture_chosen_by_group": [
            "Input(24, features)",
            "LSTM(32)",
            "Dense(16, activation='relu')",
            "Dense(1)",
        ],

        "lstm_default_configuration": (
            model.layers[0].get_config()
        ),

        "optimizer_default_configuration": (
            model.optimizer.get_config()
        ),

        "batch_size_keras_fit_default": 32,

        "batch_size_used": batch_size,

        "epochs_max_experiment": epochs,

        "early_stopping_patience": PATIENCE,

        "restore_best_weights": True,

        "data_scaling": (
            "StandardScaler fit on training only"
        ),

        "features": features,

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

        "test_not_used": True,
    }

    path_cau_hinh.write_text(
        json.dumps(
            cau_hinh,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------
    # IN KET QUA
    # --------------------------------------

    print(
        "\nKET QUA LSTM CO SO TREN VALIDATION"
    )

    print(
        f"MAE  = {chi_so['MAE']:.2f} MW"
    )

    print(
        f"RMSE = {chi_so['RMSE']:.2f} MW"
    )

    print(
        f"MAPE = {chi_so['MAPE (%)']:.2f}%"
    )

    print(
        f"Epoch da chay: {len(lich_su)}"
    )

    print(
        f"Epoch tot nhat: {best_epoch}"
    )

    print(
        "Da luu CSV va JSON vao:",
        folder,
    )

    # --------------------------------------
    # VE BA HINH MINH CHUNG
    # --------------------------------------

    ve_hinh(
        du_bao,
        lich_su,
        ket_qua,
        folder,
    )

    keras.backend.clear_session()


# ==========================================
# 4. CHAY CHUONG TRINH
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="full",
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
        default=EPOCHS,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--plot-only",
        action="store_true",
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    chay(**vars(parser.parse_args()))
