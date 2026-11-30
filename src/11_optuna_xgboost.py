
"""Tối ưu siêu tham số XGBoost bằng Optuna (TPE).

Vẽ lại biểu đồ từ 30 thử nghiệm đã chạy:
python3 src/11_optuna_xgboost.py --mode full --plot-only

Chạy mới 30 thử nghiệm khi cần:
python3 src/11_optuna_xgboost.py --mode full --trials 30
"""

from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from xgboost import XGBRegressor

from _tuning_shared import eligible_mask
from _tuning_shared import (
    get_sets,
    evaluate,
    output_dir,
    record_csv,
    finish,
)


# Cấu hình siêu tham số ban đầu
INITIAL = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
}

# Phạm vi tìm kiếm: 108 tổ hợp có thể có
GRID = {
    "n_estimators": [150, 300, 500],
    "max_depth": [3, 5, 6, 8],
    "learning_rate": [0.02, 0.05, 0.1],
    "subsample": [0.7, 0.8, 1.0],
}

SEED = 42


def ve_bieu_do(rows, folder):
    """Vẽ biểu đồ từ kết quả các thử nghiệm."""

    df = pd.DataFrame(rows).copy()

    required = {"trial", "MAE", "status"}

    if df.empty or not required.issubset(df.columns):
        raise ValueError(
            "Kết quả thiếu các cột cần thiết."
        )

    # Chỉ lấy các thử nghiệm thành công
    df = df[
        df["status"].astype(str).str.lower() == "ok"
    ].copy()

    df["trial"] = pd.to_numeric(
        df["trial"], errors="coerce"
    )

    df["MAE"] = pd.to_numeric(
        df["MAE"], errors="coerce"
    )

    df = (
        df.dropna(subset=["trial", "MAE"])
        .sort_values("trial")
    )

    df = df[np.isfinite(df["MAE"])].copy()

    if df.empty:
        raise ValueError(
            "Không có thử nghiệm thành công."
        )

    numbers = df["trial"].astype(int).to_numpy()
    maes = df["MAE"].astype(float).to_numpy()

    labels = [
        f"Thử nghiệm {n}" for n in numbers
    ]

    # Xác định thử nghiệm tốt nhất
    best_pos = int(np.argmin(maes))
    best_number = int(numbers[best_pos])
    best_mae = float(maes[best_pos])

    df["best_so_far"] = df["MAE"].cummin()

    # ====================================
    # BIỂU ĐỒ 1: TIẾN TRÌNH 30 THỬ NGHIỆM
    # ====================================

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        numbers,
        maes,
        marker="o",
        markersize=4,
        linewidth=1.5,
        label="MAE từng thử nghiệm",
    )

    ax.plot(
        numbers,
        df["best_so_far"].to_numpy(),
        linewidth=2.4,
        label="MAE tốt nhất tích lũy",
    )

    ax.scatter(
        [best_number],
        [best_mae],
        color="#25825b",
        s=95,
        zorder=5,
        label=(
            f"Tốt nhất: Thử nghiệm {best_number} "
            f"({best_mae:.2f} MW)"
        ),
    )

    ax.set_title(
        "Tiến trình tối ưu XGBoost bằng Optuna (TPE)"
    )

    ax.set_xlabel("Số thứ tự thử nghiệm")
    ax.set_ylabel("MAE trên tập xác thực (MW)")

    ax.set_xticks(numbers)

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    filename1 = (
        folder / "tien_trinh_optuna_xgboost.png"
    )

    fig.savefig(
        filename1,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ====================================
    # BIỂU ĐỒ 2: SO SÁNH ĐỦ 30 THỬ NGHIỆM
    # ====================================

    fig, ax = plt.subplots(figsize=(20, 8))

    # Màu mặc định
    colors = ["#267db0"] * len(numbers)

    # Màu xám cho cấu hình ban đầu
    baseline_pos = np.where(numbers == 1)[0]

    if len(baseline_pos):
        colors[int(baseline_pos[0])] = "#8b949e"

    # Màu xanh lá cho thử nghiệm tốt nhất
    colors[best_pos] = "#25825b"

    positions = np.arange(len(numbers))

    bars = ax.bar(
        positions,
        maes,
        color=colors,
        width=0.78,
    )

    # Hiển thị tên đầy đủ từng thử nghiệm
    ax.set_xticks(positions)

    ax.set_xticklabels(
        labels,
        rotation=65,
        ha="right",
        fontsize=9,
    )

    ax.set_title(
        f"So sánh MAE giữa {len(numbers)} "
        "thử nghiệm XGBoost bằng Optuna"
    )

    ax.set_xlabel("Các thử nghiệm")
    ax.set_ylabel("MAE trên tập xác thực (MW)")

    ax.set_ylim(
        0,
        float(maes.max()) * 1.22,
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    # Ghi MAE trên từng cột
    for bar, value in zip(bars, maes):
        ax.annotate(
            f"{value:.2f}",
            (
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
            ),
            xytext=(0, 4),
            textcoords="offset points",
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=7,
        )

    # Ghi chú kết quả tốt nhất
    ax.text(
        0.99,
        0.95,
        (
            f"Tốt nhất: Thử nghiệm {best_number} "
            f"| MAE = {best_mae:.2f} MW"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        bbox=dict(
            facecolor="white",
            edgecolor="0.8",
            alpha=0.9,
        ),
    )

    fig.tight_layout()

    filename2 = (
        folder / "so_sanh_mae_xgboost_optuna30.png"
    )

    fig.savefig(
        filename2,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Đã vẽ đủ {len(numbers)} thử nghiệm thành công."
    )

    if len(numbers) != 30:
        print(
            "Lưu ý: CSV không có đúng 30 "
            "thử nghiệm thành công."
        )

    print("\nĐã lưu hai biểu đồ:")
    print(filename1)
    print(filename2)


    # ============================================
    # BIEU DO 3: SO SANH TRUOC VA SAU TOI UU
    # ============================================
    if folder.name == "full":
        mae_mac_dinh = 294.58
        mae_toi_uu = best_mae

        labels = [
            "XGBoost mặc định",
            "XGBoost sau Optuna",
        ]
        values = [mae_mac_dinh, mae_toi_uu]

        muc_giam = (
            (mae_mac_dinh - mae_toi_uu)
            / mae_mac_dinh * 100
        )

        fig, ax = plt.subplots(figsize=(9, 5.5))

        bars = ax.bar(
            labels,
            values,
            color=["#8f9cab", "#258765"],
            width=0.55,
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.025,
                f"{value:.2f} MW",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )

        ax.set_title(
            "So sánh XGBoost mặc định và XGBoost sau Optuna"
        )
        ax.set_ylabel("MAE trên tập xác thực (MW)")
        ax.set_ylim(0, max(values) * 1.24)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        ax.text(
            0.97,
            0.95,
            f"Giảm MAE: {muc_giam:.2f}%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            bbox=dict(
                facecolor="white",
                edgecolor="lightgray",
            ),
        )

        fig.tight_layout()

        filename3 = (
            folder / "so_sanh_mac_dinh_toi_uu_xgboost.png"
        )

        fig.savefig(
            filename3,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(fig)
        print("Đã lưu biểu đồ so sánh:", filename3)


def run(
    mode="quick",
    trials=None,
    val_hours=None,
    train_hours=None,
    plot_only=False,
    representative=False,
):

    folder = output_dir(
        "xgboost_representative"
        if representative else "xgboost",
        mode
    )

    # ====================================
    # CHỈ VẼ HÌNH, KHÔNG HUẤN LUYỆN LẠI
    # ====================================

    if plot_only:

        csv_path = folder / "cac_lan_thu.csv"

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy: {csv_path}"
            )

        df = pd.read_csv(csv_path)

        print(
            f"Đọc {len(df)} thử nghiệm từ: {csv_path}"
        )

        ve_bieu_do(df, folder)

        return

    # ====================================
    # CHUẨN BỊ DỮ LIỆU
    # ====================================

    train, val, ntest = get_sets(
        mode, val_hours
    )

    train_size = train_hours or (
        12000 if mode == "quick" else len(train)
    )

    selected = train.iloc[
        -min(train_size, len(train)):
    ]

    features = [
        c for c in train.columns
        if c != "MW"
    ]

    train_valid = eligible_mask(selected.index)

    val_valid = eligible_mask(
        val.index, evaluation=True
    )

    x_train = selected[features].to_numpy(
        dtype=np.float32
    )[train_valid]

    y_train = selected["MW"].to_numpy(
        dtype=np.float32
    )[train_valid]

    print("Eligible Train targets:", train_valid.sum())
    print("Eligible Validation targets:", val_valid.sum())

    x_val = val[features].to_numpy(
        dtype=np.float32
    )

    y_val = val["MW"].to_numpy(
        dtype=np.float32
    )

    rows = []

    total = (
        trials if trials is not None
        else (8 if mode == "quick" else 30)
    )

    if representative:
        total = 2

    if total < 1:
        raise ValueError(
            "Số thử nghiệm phải lớn hơn 0."
        )

    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    # ====================================
    # ĐÁNH GIÁ MỖI THỬ NGHIỆM
    # ====================================

    def objective(trial):

        config = {
            name: trial.suggest_categorical(
                name, values
            )
            for name, values in GRID.items()
        }

        row = {
            "trial": trial.number + 1,
            **config,
            "is_baseline": int(config == INITIAL),
            "train_rows": len(selected),
            "val_rows": len(val),
        }

        started = time.monotonic()

        try:

            model = XGBRegressor(
                **config,
                random_state=SEED,
                n_jobs=2,
                objective="reg:squarederror",
                tree_method="hist",
            )

            model.fit(x_train, y_train)

            prediction = model.predict(x_val)

            row.update(
                evaluate(y_val, prediction, eligible=val_valid)
            )

            row["status"] = "ok"

        except Exception as exc:

            row.update(
                status="error",
                error=str(exc)[:300],
            )

        row["seconds"] = round(
            time.monotonic() - started,
            2,
        )

        rows.append(row)

        # Lưu kết quả mỗi thử nghiệm
        record_csv(rows, folder)

        print(
            f"XGBoost - Thử nghiệm "
            f"{trial.number + 1}/{total}: "
            f"{row['status']} | "
            f"MAE={row.get('MAE')}",
            flush=True,
        )

        return row.get(
            "MAE", float("inf")
        )

    # ====================================
    # TỐI ƯU BẰNG OPTUNA TPE
    # ====================================

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=SEED,
            n_startup_trials=min(5, total),
        ),
    )

    # Thử nghiệm 1 sử dụng cấu hình ban đầu
    study.enqueue_trial(INITIAL)

    if representative:
        study.enqueue_trial({
            "n_estimators": 500,
            "max_depth": 8,
            "learning_rate": 0.1,
            "subsample": 0.8
        })

    study.optimize(
        objective,
        n_trials=total,
        show_progress_bar=False,
    )

    # ====================================
    # LƯU KẾT QUẢ TỐI ƯU
    # ====================================

    meta = {
        "method": "Optuna TPE",
        "mode": mode,
        "trials": total,
        "train_rows": len(selected),
        "val_rows": len(val),
        "held_out_test_rows": ntest,
        "comparison_metric": (
            "MAE trên tập xác thực (MW)"
        ),
        "note": (
            "Thử nghiệm 1 là cấu hình ban đầu. "
            "Không dùng Test để chọn."
        ),
    }

    finish(rows, folder, meta)

    # Vẽ hai biểu đồ sau khi chạy xong
    if not representative:
        ve_bieu_do(rows, folder)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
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
        "--plot-only",
        action="store_true",
        help=(
            "Chỉ vẽ biểu đồ từ CSV, "
            "không chạy lại Optuna"
        ),
    )

    parser.add_argument(
        "--representative",
        action="store_true"
    )

    run(**vars(parser.parse_args()))
