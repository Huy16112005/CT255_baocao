
"""CT255 - Chay SARIMAX MAC DINH o file rieng, khong sua Grid Search.

Dat file tai: src/15_sarima_mac_dinh.py
Chay:         python3 src/15_sarima_mac_dinh.py --mode full
Chi ve lai:   python3 src/15_sarima_mac_dinh.py --mode full --plot-only

Ket qua: reports/tuning/sarima/mac_dinh/full/
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels

from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from _tuning_shared import evaluate, get_sets, output_dir


# ==========================================
# 1. CAU HINH THUC NGHIEM
# ==========================================

MAXITER = 200


# ==========================================
# 2. TAO HAI HINH MINH CHUNG
# ==========================================

def tao_hinh(du_bao: pd.DataFrame, chi_so: dict, folder):

    mae = float(chi_so["MAE"])
    rmse = float(chi_so["RMSE"])
    mape = float(chi_so["MAPE (%)"])

    # --------------------------------------
    # HINH 1: DU BAO VA THUC TE
    # --------------------------------------

    # Chi hien thi 7 ngay cuoi de de quan sat.
    # Cac chi so duoc tinh tren TOAN BO Validation.

    nhin = du_bao.tail(min(168, len(du_bao)))

    fig, ax = plt.subplots(figsize=(13, 5.5))

    ax.plot(
        nhin.index,
        nhin["ThucTe_MW"],
        label="Phụ tải thực tế",
        linewidth=1.8,
    )

    ax.plot(
        nhin.index,
        nhin["DuBao_MW"],
        label="SARIMAX mặc định",
        linewidth=1.5,
    )

    ax.set_title(
        "SARIMAX mặc định – "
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
        folder / "hinh_du_bao_mac_dinh_7_ngay.png"
    )

    fig.savefig(
        hinh1,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------
    # HINH 2: MAE, RMSE, MAPE
    # --------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5.5))

    cot = ax.bar(
        ["MAE", "RMSE"],
        [mae, rmse],
        width=0.5,
    )

    for thanh, gia_tri in zip(
        cot, [mae, rmse]
    ):

        ax.text(
            thanh.get_x()
            + thanh.get_width() / 2,
            thanh.get_height()
            + max(mae, rmse) * 0.02,
            f"{gia_tri:.2f} MW",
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
        "Kết quả đánh giá SARIMAX mặc định"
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

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    hinh2 = (
        folder / "hinh_chi_so_sarima_mac_dinh.png"
    )

    fig.savefig(
        hinh2,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nĐã xuất hai hình minh chứng:")
    print(hinh1)
    print(hinh2)


# ==========================================
# 3. CHAY SARIMAX MAC DINH
# ==========================================

def chay(
    mode="full",
    val_hours=None,
    fit_hours=None,
    maxiter=MAXITER,
    plot_only=False,
):

    # Thu muc rieng, khong dung chung voi Grid Search

    folder = output_dir(
        "sarima/mac_dinh",
        mode,
    )

    path_du_bao = (
        folder / "du_bao_validation_mac_dinh.csv"
    )

    path_ket_qua = (
        folder / "ket_qua_mac_dinh.csv"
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
                "Chua co CSV. Hay chay "
                "script binh thuong truoc."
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

        tao_hinh(
            du_bao,
            chi_so,
            folder,
        )

        return

    # --------------------------------------
    # DOC VA CHIA DU LIEU
    # --------------------------------------

    train, val, so_dong_test = get_sets(
        mode,
        val_hours,
    )

    so_gio_fit = min(
        fit_hours or (
            720 if mode == "quick" else 8760
        ),
        len(train),
    )

    if so_gio_fit < 200 or maxiter < 1:
        raise ValueError(
            "fit_hours >= 200 va maxiter >= 1"
        )

    y_train = (
        train["MW"]
        .iloc[-so_gio_fit:]
        .asfreq("h")
    )

    y_val = (
        val["MW"]
        .asfreq("h")
    )

    if (
        y_train.isna().any()
        or y_val.isna().any()
    ):
        raise ValueError(
            "Train hoac Validation co gio bi thieu."
        )

    chuoi_lien_tuc = pd.concat(
        [y_train, y_val]
    ).asfreq("h")

    if chuoi_lien_tuc.isna().any():
        raise ValueError(
            "Co khoang trong giua Train "
            "va Validation."
        )

    print("\nSARIMAX MAC DINH - CHAY RIENG")

    print(
        f"Train: {len(y_train)} gio | "
        f"Validation: {len(y_val)} gio"
    )

    print(
        f"Test giu rieng: {so_dong_test} dong | "
        f"maxiter={maxiter}"
    )

    print(
        "Dang uoc luong SARIMAX "
        "voi gia tri mac dinh cua statsmodels..."
    )

    # --------------------------------------
    # HUAN LUYEN MO HINH MAC DINH
    # --------------------------------------

    bat_dau = time.monotonic()

    with warnings.catch_warnings(
        record=True
    ) as ds_canh_bao:

        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        # KHONG chi dinh order, seasonal_order,
        # trend, enforce_stationarity,
        # enforce_invertibility.
        #
        # SARIMAX tu su dung gia tri mac dinh
        # cua thu vien statsmodels.

        mo_hinh = SARIMAX(y_train)

        ket_qua_fit = mo_hinh.fit(
            disp=False,
            maxiter=maxiter,
        )

    # --------------------------------------
    # LUU CAU HINH MAC DINH THUC TE
    # --------------------------------------

    cau_hinh = {
        "order": list(mo_hinh.order),
        "seasonal_order": list(
            mo_hinh.seasonal_order
        ),
        "trend": None,
        "enforce_stationarity": bool(
            mo_hinh.enforce_stationarity
        ),
        "enforce_invertibility": bool(
            mo_hinh.enforce_invertibility
        ),
        "maxiter_limit_thuc_nghiem": maxiter,
        "so_vong_lap_thuc_te": (
            ket_qua_fit.mle_retvals.get(
                "iterations"
            )
        ),
        "da_hoi_tu": bool(
            ket_qua_fit.mle_retvals.get(
                "converged",
                False,
            )
        ),
        "thu_vien_statsmodels": (
            statsmodels.__version__
        ),
        "so_gio_train": len(y_train),
        "so_gio_validation": len(y_val),
        "bat_dau_train": str(
            y_train.index.min()
        ),
        "ket_thuc_train": str(
            y_train.index.max()
        ),
        "bat_dau_validation": str(
            y_val.index.min()
        ),
        "ket_thuc_validation": str(
            y_val.index.max()
        ),
        "phuong_phap_du_bao": (
            "Du bao mot buoc, cap nhat "
            "tu gia tri da quan sat"
        ),
        "test_khong_dung_de_chon_mo_hinh": True,
    }

    # --------------------------------------
    # DU BAO TREN TAP VALIDATION
    # --------------------------------------

    # Cach du bao giong Grid Search:
    # du bao mot buoc, cap nhat gia tri da
    # quan sat, khong su dung tap Test.

    du_doan = (
        ket_qua_fit
        .apply(
            chuoi_lien_tuc,
            refit=False,
        )
        .get_prediction(
            start=len(y_train),
            end=len(chuoi_lien_tuc) - 1,
            dynamic=False,
        )
        .predicted_mean
    )

    gia_tri_du_doan = (
        du_doan.to_numpy()
    )

    # --------------------------------------
    # TINH CHI SO
    # --------------------------------------

    chi_so = evaluate(
        y_val.to_numpy(),
        gia_tri_du_doan,
    )

    # --------------------------------------
    # LUU DU BAO THEO TUNG GIO
    # --------------------------------------

    du_bao = pd.DataFrame(
        {
            "ThucTe_MW": y_val.to_numpy(),
            "DuBao_MW": gia_tri_du_doan,
        },
        index=y_val.index,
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

    trang_thai = (
        "ok"
        if cau_hinh["da_hoi_tu"]
        else "not_converged"
    )

    dong_ket_qua = {
        "model": "SARIMAX mac dinh statsmodels",
        "order": str(
            tuple(cau_hinh["order"])
        ),
        "seasonal_order": str(
            tuple(cau_hinh["seasonal_order"])
        ),
        "trend": "None",
        "enforce_stationarity": (
            cau_hinh["enforce_stationarity"]
        ),
        "enforce_invertibility": (
            cau_hinh["enforce_invertibility"]
        ),
        "maxiter": maxiter,
        "actual_iterations": (
            cau_hinh["so_vong_lap_thuc_te"]
        ),
        "fit_hours": len(y_train),
        "val_hours": len(y_val),
        "status": trang_thai,
        **chi_so,
        "seconds": round(
            time.monotonic() - bat_dau,
            2,
        ),
    }

    pd.DataFrame(
        [dong_ket_qua]
    ).to_csv(
        path_ket_qua,
        index=False,
        float_format="%.6f",
    )

    # --------------------------------------
    # LUU JSON CAU HINH
    # --------------------------------------

    (
        folder / "cau_hinh_mac_dinh.json"
    ).write_text(
        json.dumps(
            cau_hinh,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------
    # IN KET QUA TERMINAL
    # --------------------------------------

    print("\nKET QUA SARIMAX MAC DINH")

    print(
        "Cau hinh:",
        tuple(cau_hinh["order"]),
        tuple(cau_hinh["seasonal_order"]),
    )

    print(
        "Hoi tu:",
        cau_hinh["da_hoi_tu"],
        "| Vong lap:",
        cau_hinh["so_vong_lap_thuc_te"],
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

    for canh_bao in ds_canh_bao:

        if issubclass(
            canh_bao.category,
            ConvergenceWarning,
        ):
            print(
                "Canh bao hoi tu:",
                canh_bao.message,
            )

    # --------------------------------------
    # TAO HAI BIEU DO MINH CHUNG
    # --------------------------------------

    tao_hinh(
        du_bao,
        chi_so,
        folder,
    )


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
        "--fit-hours",
        type=int,
    )

    parser.add_argument(
        "--maxiter",
        type=int,
        default=MAXITER,
    )

    parser.add_argument(
        "--plot-only",
        action="store_true",
    )

    chay(
        **vars(parser.parse_args())
    )
