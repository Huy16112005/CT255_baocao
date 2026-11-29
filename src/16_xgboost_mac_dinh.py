
"""Chay XGBoost mac dinh - CT255.

Chay:
    python3 src/16_xgboost_mac_dinh.py --mode full

Ve lai hinh, khong huan luyen:
    python3 src/16_xgboost_mac_dinh.py --mode full --plot-only
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost

from xgboost import XGBRegressor

from _tuning_shared import (
    get_sets,
    evaluate,
    output_dir,
)


# ==========================================
# 1. VE HAI BIEU DO MINH CHUNG
# ==========================================

def ve_hinh(du_bao, chi_so, folder):

    mae = float(chi_so["MAE"])
    rmse = float(chi_so["RMSE"])
    mape = float(chi_so["MAPE (%)"])

    # --------------------------------------
    # HINH 1: DU BAO 7 NGAY CUOI
    # --------------------------------------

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
        label="XGBoost mặc định",
        linewidth=1.5,
    )

    ax.set_title(
        "XGBoost mặc định – "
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
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={
            "facecolor": "white",
            "edgecolor": "#aaaaaa",
            "alpha": 0.9,
        },
    )

    fig.autofmt_xdate()
    fig.tight_layout()

    hinh1 = (
        folder
        / "hinh_du_bao_xgboost_mac_dinh_7_ngay.png"
    )

    fig.savefig(
        hinh1,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------
    # HINH 2: CAC CHI SO DANH GIA
    # --------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 5.5)
    )

    bars = ax.bar(
        ["MAE", "RMSE"],
        [mae, rmse],
        width=0.5,
    )

    for bar, value in zip(
        bars,
        [mae, rmse],
    ):

        ax.annotate(
            f"{value:.2f} MW",
            (
                bar.get_x()
                + bar.get_width() / 2,
                bar.get_height(),
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            weight="bold",
        )

    ax.set_ylim(
        0,
        max(mae, rmse) * 1.25,
    )

    ax.set_ylabel(
        "Sai số trên tập xác thực (MW)"
    )

    ax.set_title(
        "Kết quả đánh giá XGBoost mặc định"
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
            "edgecolor": "#aaaaaa",
        },
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    hinh2 = (
        folder
        / "hinh_chi_so_xgboost_mac_dinh.png"
    )

    fig.savefig(
        hinh2,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nDa xuat hai hinh minh chung:")
    print(hinh1)
    print(hinh2)


# ==========================================
# 2. HUAN LUYEN XGBOOST MAC DINH
# ==========================================

def chay(
    mode="full",
    val_hours=None,
    train_hours=None,
    plot_only=False,
):

    # Luu rieng, khong ghi de Optuna
    folder = output_dir(
        "xgboost/mac_dinh",
        mode,
    )

    path_du_bao = (
        folder
        / "du_bao_validation_xgboost_mac_dinh.csv"
    )

    path_ket_qua = (
        folder
        / "ket_qua_xgboost_mac_dinh.csv"
    )

    path_cau_hinh = (
        folder
        / "cau_hinh_xgboost_mac_dinh.json"
    )

    # --------------------------------------
    # CHI VE LAI HINH
    # --------------------------------------

    if plot_only:

        if (
            not path_du_bao.exists()
            or not path_ket_qua.exists()
        ):
            raise FileNotFoundError(
                "Chua co ket qua CSV."
            )

        du_bao = pd.read_csv(
            path_du_bao,
            index_col="Datetime",
            parse_dates=True,
        )

        chi_so = (
            pd.read_csv(path_ket_qua)
            .iloc[0]
            .to_dict()
        )

        ve_hinh(
            du_bao,
            chi_so,
            folder,
        )

        return

    # --------------------------------------
    # CHIA TRAIN / VALIDATION
    # --------------------------------------

    train, val, ntest = get_sets(
        mode,
        val_hours,
    )

    so_dong_train = train_hours or (
        12000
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

    x_train = selected[
        features
    ].to_numpy(dtype=np.float32)

    y_train = selected[
        "MW"
    ].to_numpy(dtype=np.float32)

    x_val = val[
        features
    ].to_numpy(dtype=np.float32)

    y_val = val[
        "MW"
    ].to_numpy(dtype=np.float32)

    print("\nXGBOOST MAC DINH - CHAY RIENG")

    print(
        f"Train: {len(selected)} dong | "
        f"Validation: {len(val)} dong"
    )

    print(
        f"So dac trung: {len(features)} | "
        f"Test giu rieng: {ntest} dong"
    )

    # --------------------------------------
    # SU DUNG MAC DINH CUA XGBREGRESSOR
    # --------------------------------------

    # Khong truyen n_estimators, max_depth,
    # learning_rate, subsample hay random_state.
    # Tat ca do thu vien quyet dinh.

    model = XGBRegressor()

    bat_dau = time.monotonic()

    model.fit(
        x_train,
        y_train,
    )

    y_pred = model.predict(
        x_val
    )

    elapsed = (
        time.monotonic() - bat_dau
    )

    # --------------------------------------
    # TINH CAC CHI SO
    # --------------------------------------

    chi_so = evaluate(
        y_val,
        y_pred,
    )

    so_cay = (
        model.get_booster()
        .num_boosted_rounds()
    )

    # Lay cau hinh thuc te sau huan luyen
    booster_config = json.loads(
        model.get_booster().save_config()
    )

    tree_params = (
        booster_config
        .get("learner", {})
        .get("gradient_booster", {})
        .get("tree_train_param", {})
    )

    actual = {
        "n_estimators": so_cay,
        "max_depth": tree_params.get(
            "max_depth"
        ),
        "learning_rate": tree_params.get(
            "learning_rate"
        ),
        "subsample": tree_params.get(
            "subsample"
        ),
    }

    # --------------------------------------
    # LUU DU BAO VALIDATION
    # --------------------------------------

    du_bao = pd.DataFrame(
        {
            "ThucTe_MW": y_val,
            "DuBao_MW": y_pred,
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
    # LUU CHI SO CSV
    # --------------------------------------

    ket_qua = {
        "model": "XGBRegressor mac dinh",
        "train_rows": len(selected),
        "val_rows": len(val),
        "features": len(features),
        "status": "ok",
        **chi_so,
        "seconds": round(elapsed, 2),
    }

    pd.DataFrame(
        [ket_qua]
    ).to_csv(
        path_ket_qua,
        index=False,
        float_format="%.6f",
    )

    # --------------------------------------
    # LUU CAU HINH JSON
    # --------------------------------------

    params = model.get_params()

    cau_hinh = {
        "model": "XGBRegressor()",
        "xgboost_version": (
            xgboost.__version__
        ),
        "wrapper_default_parameters": {
            k: params[k]
            for k in [
                "n_estimators",
                "max_depth",
                "learning_rate",
                "subsample",
                "random_state",
                "n_jobs",
                "objective",
                "tree_method",
            ]
        },
        "effective_parameters": actual,
        "num_boosted_rounds": so_cay,
        "booster_configuration": (
            booster_config
        ),
        "features": features,
        "train_rows": len(selected),
        "val_rows": len(val),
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

    print("\nKET QUA XGBOOST MAC DINH")

    print(
        "XGBoost version:",
        xgboost.__version__,
    )

    print(
        "So cay:",
        so_cay,
    )

    print(
        "Cac tham so thuc te:",
        actual,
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
        "Da luu CSV va JSON vao:",
        folder,
    )

    # --------------------------------------
    # TAO HAI HINH MINH CHUNG
    # --------------------------------------

    ve_hinh(
        du_bao,
        chi_so,
        folder,
    )


# ==========================================
# 3. CHAY CHUONG TRINH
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
        "--plot-only",
        action="store_true",
    )

    chay(**vars(parser.parse_args()))
