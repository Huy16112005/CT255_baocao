"""Grid Search SARIMA (CT255): 16 thu nghiem, maxiter mac dinh = 200.

Chay:             python3 src/10_gridsearch_sarima.py --mode full
Ve lai bieu do:   python3 src/10_gridsearch_sarima.py --mode full --plot-only
Kiem tra cau hinh: python3 src/10_gridsearch_sarima.py --check-only

Tu dong tiep tuc tu cac thu nghiem da hoi tu va luu lai ket qua goc
trong CSV (ke ca gioi han vong lap thuc te cua tung lan uoc luong).
Tap Test duoc giu rieng, khong dung de chon sieu tham so.
"""

from __future__ import annotations

import argparse
import itertools
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from _tuning_shared import eligible_mask
from _tuning_shared import get_sets, evaluate, output_dir, record_csv, finish

MAXITER = 200
BASE_ORDER = (2, 0, 1)
BASE_SEASONAL = (1, 0, 1, 24)
TREND = "c"
SEARCH_SPACE = {
    "p": [1, 2], "d": [0], "q": [0, 1],
    "P": [0, 1], "D": [0], "Q": [0, 1], "s": [24],
}


def make_grid():
    configs = [
        {"order": (p, 0, q), "seasonal_order": (P, 0, Q, 24)}
        for p, q, P, Q in itertools.product(
            SEARCH_SPACE["p"], SEARCH_SPACE["q"],
            SEARCH_SPACE["P"], SEARCH_SPACE["Q"],
        )
    ]
    configs.sort(key=lambda item: (
        0 if item["order"] == BASE_ORDER
        and item["seasonal_order"] == BASE_SEASONAL else 1,
        item["order"], item["seasonal_order"],
    ))
    assert len(configs) == 16
    return configs


def plot_results(rows, folder):
    df = pd.DataFrame(rows).copy()
    if df.empty or not {"trial", "status", "MAE"}.issubset(df.columns):
        raise ValueError("Khong co ket qua hop le de ve bieu do.")

    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df["MAE"] = pd.to_numeric(df["MAE"], errors="coerce")
    df = (df.dropna(subset=["trial"]).sort_values("trial")
          .drop_duplicates("trial", keep="last"))
    valid = df["status"].eq("ok") & np.isfinite(df["MAE"])
    if not valid.any():
        print("Chua co thu nghiem hoi tu de ve bieu do.")
        return

    best = df.loc[valid].sort_values(["MAE", "trial"]).iloc[0]
    best_trial, best_mae = int(best["trial"]), float(best["MAE"])
    trials = df["trial"].astype(int).to_numpy()
    values = df["MAE"].to_numpy(dtype=float)
    statuses = df["status"].astype(str).tolist()
    positions = np.arange(len(trials))

    # Hinh 1 - Cot MAE cua moi thu nghiem.
    fig, ax = plt.subplots(figsize=(15, 6.5))
    for pos, (trial, mae, status) in enumerate(zip(trials, values, statuses)):
        color = ("#a6aab3" if status != "ok" else
                 "#25825b" if trial == best_trial else
                 "#8b949e" if trial == 1 else "#2785b8")
        bar = ax.bar(
            pos, float(mae) if np.isfinite(mae) else 0,
            width=0.75, color=color,
            hatch="//" if status != "ok" else None,
        )[0]
        label = f"{mae:.2f}" if np.isfinite(mae) else "Lỗi"
        if status == "not_converged":
            label += "*"
        ax.annotate(
            label, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", rotation=90, fontsize=8,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        [f"Thử nghiệm {n}" for n in trials], rotation=55, ha="right", fontsize=9
    )
    ax.set_title("So sánh MAE giữa các thử nghiệm SARIMA bằng Grid Search")
    ax.set_xlabel("Các thử nghiệm")
    ax.set_ylabel("MAE trên tập xác thực (MW)")
    finite_mae = values[np.isfinite(values)]
    ax.set_ylim(0, float(finite_mae.max()) * 1.22)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.text(
        0.99, 0.96,
        f"Tốt nhất: Thử nghiệm {best_trial} | MAE = {best_mae:.2f} MW",
        transform=ax.transAxes, ha="right", va="top",
        bbox={"facecolor": "white", "edgecolor": "#dddddd", "alpha": 0.9},
    )
    if any(s != "ok" for s in statuses):
        fig.text(
            0.5, 0.005,
            "* Cột gạch chéo: chưa hội tụ hoặc bị lỗi; không xét để chọn tốt nhất.",
            ha="center", fontsize=9,
        )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    path1 = folder / "so_sanh_mae_sarima_gridsearch.png"
    fig.savefig(path1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Hinh 2 - MAE tung thu nghiem va MAE tot nhat tich luy.
    valid_mae = np.where(valid.to_numpy(), values, np.nan)
    best_so_far = []
    running_best = float("inf")
    for mae in valid_mae:
        if np.isfinite(mae):
            running_best = min(running_best, float(mae))
        best_so_far.append(running_best if np.isfinite(running_best) else np.nan)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(trials, valid_mae, "-o", linewidth=1.5,
            label="MAE từng thử nghiệm đã hội tụ")
    ax.plot(trials, best_so_far, linewidth=2.5, label="MAE tốt nhất tích lũy")
    ax.scatter(
        [best_trial], [best_mae], color="#25825b", s=100, zorder=5,
        label=f"Tốt nhất: Thử nghiệm {best_trial} ({best_mae:.2f} MW)",
    )
    ax.set_title("Tiến trình lựa chọn siêu tham số SARIMA bằng Grid Search")
    ax.set_xlabel("Số thứ tự thử nghiệm")
    ax.set_ylabel("MAE trên tập xác thực (MW)")
    ax.set_xticks(trials)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path2 = folder / "tien_trinh_gridsearch_sarima.png"
    fig.savefig(path2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Hinh 3: So sanh MAE truoc va sau toi uu
    if folder.name == "full":
        mae_mac_dinh = 1033.55
        labels = ["SARIMA mặc định", "SARIMA sau Grid Search"]
        maes = [mae_mac_dinh, best_mae]
        giam = (mae_mac_dinh - best_mae) / mae_mac_dinh * 100

        fig, ax = plt.subplots(figsize=(9, 5.5))
        bars = ax.bar(
            labels,
            maes,
            color=["#8f9cab", "#258765"],
            width=0.55,
        )

        for bar, mae in zip(bars, maes):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(maes) * 0.025,
                f"{mae:.2f} MW",
                ha="center",
                fontsize=11,
                fontweight="bold",
            )

        ax.set_title(
            "So sánh SARIMA mặc định và SARIMA sau Grid Search"
        )
        ax.set_ylabel("MAE trên tập xác thực (MW)")
        ax.set_ylim(0, max(maes) * 1.24)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        ax.text(
            0.97, 0.95,
            f"Giảm MAE: {giam:.2f}%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            bbox={
                "facecolor": "white",
                "edgecolor": "lightgray",
            },
        )

        fig.tight_layout()
        path3 = folder / "so_sanh_mac_dinh_toi_uu_sarima.png"
        fig.savefig(path3, dpi=180, bbox_inches="tight")
        plt.close(fig)

    print("\nĐã tạo/cập nhật biểu đồ:")
    print(path1)
    print(path2)
    if folder.name == "full":
        print(path3)



def run(mode="quick", val_hours=None, fit_hours=None, maxiter=None,
        plot_only=False, check_only=False, representative=False):
    configs = make_grid()

    if representative:
        configs = [
            {
                "order": BASE_ORDER,
                "seasonal_order": BASE_SEASONAL
            }
        ]
    n_iter = MAXITER if maxiter is None else int(maxiter)
    print(f"Grid Search SARIMA: {len(configs)} thử nghiệm | maxiter = {n_iter}")
    print("Thử nghiệm 1:", configs[0])
    if check_only:
        return

    folder = output_dir(
        "sarima_representative" if representative else "sarima",
        mode
    )
    csv_path = folder / "cac_lan_thu.csv"
    if plot_only:
        if not csv_path.exists():
            raise FileNotFoundError(f"Chưa có file: {csv_path}")
        plot_results(pd.read_csv(csv_path), folder)
        return

    train, val, ntest = get_sets(mode, val_hours)
    n_fit = min(fit_hours or (720 if mode == "quick" else 8760), len(train))
    if n_fit < 200 or n_iter < 1:
        raise ValueError("fit_hours phải >= 200 và maxiter phải >= 1")
    y_train = train["MW"].iloc[-n_fit:].asfreq("h")
    y_val = val["MW"].asfreq("h")
    if y_train.isna().any() or y_val.isna().any():
        raise ValueError("Dữ liệu Train/Validation thiếu giờ")
    series = pd.concat([y_train, y_val]).asfreq("h")
    if series.isna().any():
        raise ValueError("Có khoảng trống giữa Train và Validation")

    # Preserve the original hourly index.
    train_valid = eligible_mask(y_train.index)
    val_valid = eligible_mask(
        y_val.index, evaluation=True
    )

    # Invalid targets are missing observations
    # for SARIMA estimation and state updates.
    y_train = y_train.where(train_valid)

    series = pd.concat([
        y_train,
        y_val.where(val_valid)
    ]).asfreq("h")

    print("Eligible SARIMA fit targets:", train_valid.sum())
    print("Eligible Validation targets:", val_valid.sum())

    # Doc CSV de tiep tuc ma khong tinh lai cau hinh da hoi tu.
    # Giu nguyen maxiter goc cua tung dong, khong thay doi lich su tinh toan.
    by_trial = {}
    if csv_path.exists():
        for old in pd.read_csv(csv_path).to_dict("records"):
            trial_raw = pd.to_numeric(old.get("trial"), errors="coerce")
            if not np.isfinite(trial_raw):
                continue
            j = int(trial_raw)
            if not 1 <= j <= len(configs):
                raise ValueError(f"Số thử nghiệm {j} không hợp lệ")
            expected = configs[j - 1]
            if (str(old.get("order")) != str(expected["order"]) or
                    str(old.get("seasonal_order")) != str(expected["seasonal_order"])):
                raise ValueError("CSV không khớp với bộ 16 cấu hình hiện tại")
            if (int(old.get("fit_hours", -1)) != len(y_train) or
                    int(old.get("val_hours", -1)) != len(y_val)):
                raise ValueError("Train/Validation khác so với dữ liệu CSV")
            if str(old.get("trend", TREND)) != TREND:
                raise ValueError("Trend khác kết quả đã lưu")
            if int(old.get("maxiter", -1)) < 1:
                raise ValueError("Thiếu maxiter hợp lệ trong CSV")
            by_trial[j] = old

    print(f"Train: {len(y_train)} giờ | Validation: {len(y_val)} giờ | "
          f"Test giữ riêng: {ntest} dòng")
    print(f"Đã có dữ liệu: {len(by_trial)}/{len(configs)} thử nghiệm")

    try:
        for j, config in enumerate(configs, 1):
            if j in by_trial:
                saved = by_trial[j]
                saved_maxiter = int(saved["maxiter"])
                saved_mae = pd.to_numeric(saved.get("MAE"), errors="coerce")
                converged = saved.get("status") == "ok" and np.isfinite(saved_mae)
                # Chi tai su dung ket qua da hoi tu voi gioi han <= n_iter.
                # Lan chay truoc da dat den n_iter ma chua hoi tu thi khong tu dong lap.
                if ((converged and saved_maxiter <= n_iter) or
                        saved_maxiter == n_iter):
                    print(f"Thử nghiệm {j}/{len(configs)}: đã có kết quả, bỏ qua")
                    continue
                if saved_maxiter > n_iter:
                    raise ValueError(
                        f"Thử nghiệm {j} đã dùng giới hạn cao hơn {n_iter}; "
                        "không thể trộn kết quả khi giảm maxiter."
                    )

            order, seasonal = config["order"], config["seasonal_order"]
            row = {
                "trial": j, "order": str(order),
                "seasonal_order": str(seasonal), "trend": TREND,
                "maxiter": n_iter, "fit_hours": len(y_train),
                "val_hours": len(y_val), "is_baseline": int(j == 1),
            }
            start_time = time.monotonic()
            print(f"Thử nghiệm {j}/{len(configs)}: {order} {seasonal}", flush=True)
            try:
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always", ConvergenceWarning)
                    fitted = SARIMAX(
                        y_train, order=order, seasonal_order=seasonal,
                        trend=TREND, enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(disp=False, maxiter=n_iter)

                prediction = fitted.apply(series, refit=False).get_prediction(
                    start=len(y_train), end=len(series) - 1, dynamic=False
                ).predicted_mean
                row.update(evaluate(y_val.to_numpy(), prediction.to_numpy(), eligible=val_valid))
                row["converged"] = bool(fitted.mle_retvals.get("converged", False))
                iterations = fitted.mle_retvals.get("iterations")
                row["actual_iterations"] = (
                    int(iterations) if iterations is not None else None
                )
                row["status"] = "ok" if row["converged"] else "not_converged"
                row["warnings"] = " | ".join(
                    str(w.message)[:100] for w in captured
                    if issubclass(w.category, ConvergenceWarning)
                )
            except Exception as exc:
                row["status"] = "error"
                row["error"] = str(exc)[:300]
            row["seconds"] = round(time.monotonic() - start_time, 2)
            by_trial[j] = row
            record_csv([by_trial[k] for k in sorted(by_trial)], folder)
            print(f"  -> {row['status']} | MAE={row.get('MAE')} | "
                  f"Số vòng={row.get('actual_iterations')}", flush=True)
    except KeyboardInterrupt:
        print("\nĐã lưu kết quả. Chạy lại cùng lệnh để tiếp tục.")
        return

    rows = [by_trial[k] for k in sorted(by_trial)]
    meta = {
        "method": "Grid Search",
        "search_space": SEARCH_SPACE,
        "total_combinations": len(configs),
        "completed": len(rows),
        "fit_hours": len(y_train),
        "val_hours": len(y_val),
        "held_out_test_rows": ntest,
        "maxiter_for_new_fits": n_iter,
        "fit_limits_in_saved_results": sorted({int(r["maxiter"]) for r in rows}),
        "resume_policy": "Tái sử dụng kết quả đã hội tụ với cùng dữ liệu và cấu hình",
        "selection_rule": "Chọn MAE Validation thấp nhất trong các cấu hình hội tụ",
    }
    best = finish(rows, folder, meta)
    if best is not None:
        print("\nBỘ SIÊU THAM SỐ ĐƯỢC CHỌN:")
        print("order:", best["order"])
        print("seasonal_order:", best["seasonal_order"])
        print(f"MAE: {best['MAE']:.2f} MW")
        print(f"RMSE: {best['RMSE']:.2f} MW")
        print(f"MAPE: {best['MAPE (%)']:.2f}%")
    if not representative:
        plot_results(rows, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--val-hours", type=int)
    parser.add_argument("--fit-hours", type=int)
    parser.add_argument("--maxiter", type=int)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--representative", action="store_true")
    run(**vars(parser.parse_args()))
