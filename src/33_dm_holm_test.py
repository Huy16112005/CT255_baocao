"""TN08: Diebold-Mariano tests with hourly HAC and Holm-Bonferroni."""

import importlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import log_ndtr

from _tuning_shared import TEST_START, eligible_mask, evaluate, load_data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/TN08/TN08_R01"
KT01 = ROOT / "reports/KT01/KT01_R03"
ALPHA = 0.05
MAIN_LAG = 168
LAGS = [24, 48, 168]
SEEDS = list(range(1, 11))
METRICS = ["MAE", "RMSE", "MAPE (%)"]
GROUPS = [
    ("4.2", "SARIMA", "Base", "SARIMA"),
    ("4.2", "XGBoost", "Base", "XGBoost"),
    ("4.2", "LSTM", "Base", "LSTM"),
    ("4.3", "XGBoost", "Base", "XGBoost Base"),
    ("4.3", "XGBoost", "Weather", "XGBoost Weather"),
    ("4.3", "LSTM", "Base", "LSTM Base"),
    ("4.3", "LSTM", "Weather", "LSTM Weather"),
]
PAIRS = [
    ("DM01", "SARIMA", "XGBoost", "4.2"),
    ("DM02", "SARIMA", "LSTM", "4.2"),
    ("DM03", "XGBoost", "LSTM", "4.2"),
    ("DM04", "XGBoost Base", "XGBoost Weather", "4.3"),
    ("DM05", "LSTM Base", "LSTM Weather", "4.3"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.unicode_minus": False, "savefig.dpi": 300,
})


def dm_test(d, mask, lag):
    """Bartlett HAC on the original hourly grid, not compressed timestamps.

    Missing/excluded target slots have zero centered score; they do not
    contribute to the mean, sample size, or cross-products. This retains
    the true hourly separation of all included pairs.
    """
    valid = np.asarray(d[mask], dtype=float)
    n = len(valid)
    assert n > lag and np.isfinite(valid).all()
    mean = float(valid.mean())
    z = np.zeros(len(mask), dtype=float)
    z[mask] = valid - mean
    lrv = float(np.sum(z * z) / n)
    for k in range(1, lag + 1):
        weight = 1 - k / (lag + 1)
        gamma = float(np.sum(z[k:] * z[:-k]) / n)
        lrv += 2 * weight * gamma
    if not np.isfinite(lrv) or lrv <= 0:
        raise ValueError(f"Invalid HAC long-run variance: {lrv}")
    se = float(np.sqrt(lrv / n))
    dm = mean / se
    log_p = float(np.log(2.0) + log_ndtr(-abs(dm)))
    return {
        "n": n, "hac_lag": lag, "mean_loss_difference": mean,
        "long_run_variance": lrv, "standard_error": se,
        "dm_statistic": dm, "p_value": float(np.exp(log_p)),
        "log_p_value": log_p, "minus_log10_p": -log_p / np.log(10),
        "ci95_lower": mean - 1.959963984540054 * se,
        "ci95_upper": mean + 1.959963984540054 * se,
    }


def holm_adjust(frame):
    """Holm adjustment across exactly five tests at a fixed HAC lag."""
    frame = frame.copy()
    logs = frame["log_p_value"].to_numpy(dtype=float)
    m = len(logs)
    assert m == len(PAIRS)
    order = np.argsort(logs, kind="stable")
    ranked = logs[order] + np.log(np.arange(m, 0, -1))
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(0.0, np.maximum.accumulate(ranked))
    frame["adjusted_p_value"] = np.exp(adjusted)
    frame["log_adjusted_p_value"] = adjusted
    frame["minus_log10_adjusted_p"] = -adjusted / np.log(10)
    frame["reject_h0_raw"] = logs < np.log(ALPHA)
    frame["reject_h0_holm"] = adjusted < np.log(ALPHA)
    frame["conclusion"] = np.where(
        frame["reject_h0_holm"], "Reject H0", "Fail to reject H0"
    )
    frame["significant_direction"] = np.where(
        frame["reject_h0_holm"], frame["lower_loss_model"], "Not established"
    )
    return frame


def main():
    print("=" * 72)
    print("TN08 - DIEBOLD-MARIANO VA HOLM-BONFERRONI")
    print("=" * 72)

    audit = json.loads((KT01 / "summary.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS" and audit["total_runs"] == 61
    assert audit["failed"] == 0
    agg = json.loads((KT01 / "aggregate_summary.json").read_text(encoding="utf-8"))
    if agg["failed"]:
        resolution = json.loads((KT01 / "aggregate_resolution.json").read_text(encoding="utf-8"))
        assert agg["failed"] == 1 and resolution["status"] == "PASS"
        assert resolution["outlier_classification_unchanged"]

    data = load_data()
    test = data.loc[data.index >= TEST_START]
    mask = eligible_mask(test.index, evaluation=True)
    actual = test["MW"].to_numpy(dtype=float)
    assert len(test) == 29045 and int(mask.sum()) == 29039
    assert audit["eligible_test_rows"] == int(mask.sum())
    assert test.index.equals(pd.date_range(test.index[0], test.index[-1], freq="h"))
    assert np.isfinite(actual).all()

    # Reuse the previously verified file loaders only, not their old
    # unmasked metric/scenario logic.
    kt = importlib.import_module("28_verify_existing_results")
    kt.runs.clear()
    kt.verification.clear()
    kt.load_sarima()
    kt.load_tuned("XGBoost")
    kt.load_tuned("LSTM")
    kt.load_weather("XGBoost")
    kt.load_weather("LSTM")
    assert len(kt.runs) == 61
    assert len({r["run_id"] for r in kt.runs}) == 61

    checked = pd.read_csv(KT01 / "metrics_recalculated.csv")
    checked["experiment"] = checked["experiment"].astype(str)
    assert len(checked) == 61
    validation = []
    losses = {}
    for experiment, model, condition, label in GROUPS:
        group = [
            r for r in kt.runs
            if r["experiment"] == experiment
            and r["model"] == model and r["condition"] == condition
        ]
        expected = [0] if model == "SARIMA" else SEEDS
        assert sorted(r["seed"] for r in group) == expected
        individual_losses = []
        for r in sorted(group, key=lambda item: item["seed"]):
            frame = r["data"]
            assert len(frame) == len(test)
            assert not frame["Datetime"].duplicated().any()
            assert pd.DatetimeIndex(frame["Datetime"]).equals(test.index)
            y = frame["actual_MW"].to_numpy(dtype=float)
            pred = frame["predicted_MW"].to_numpy(dtype=float)
            assert np.isfinite(y).all() and np.isfinite(pred).all()
            assert np.allclose(y, actual, rtol=0, atol=1e-8)
            original = checked.loc[
                (checked["experiment"] == experiment)
                & (checked["model"] == model)
                & (checked["condition"] == condition)
                & (checked["seed"] == r["seed"])
            ]
            assert len(original) == 1
            scores = evaluate(actual, pred, eligible=mask)
            for metric in METRICS:
                assert np.isclose(scores[metric], original.iloc[0][metric],
                                  rtol=1e-8, atol=1e-5)
                assert np.isclose(scores[metric], r["original"][metric],
                                  rtol=1e-8, atol=1e-5)
            individual_losses.append(np.abs(actual - pred))
            validation.append({
                "run_id": r["run_id"], "experiment": experiment,
                "model": model, "condition": condition, "seed": r["seed"],
                "test_rows": len(test), "eligible_test_rows": int(mask.sum()),
                "timestamps_match": True, "actual_match": True,
                "unique_timestamps": True, "finite_values": True,
                "metrics_match_kt01": True, "status": "PASS",
            })
        # Mean of absolute losses, NOT absolute loss of an ensemble forecast.
        losses[label] = np.mean(np.stack(individual_losses), axis=0)
        mean_mae = checked.loc[
            (checked["experiment"] == experiment)
            & (checked["model"] == model)
            & (checked["condition"] == condition), "MAE"
        ].mean()
        assert np.isclose(losses[label][mask].mean(), mean_mae, rtol=1e-8, atol=1e-5)

    print("Kiem tra dau vao: PASS 61/61")
    print("So timestamp Test:", len(test))
    print("So muc tieu hop le:", int(mask.sum()))
    print("HAC lag chinh:", MAIN_LAG, "| Do nhay:", LAGS)
    print("Ham mat mat: MAE theo timestamp; trung binh sai so tuyet doi 10 seed")

    loss_df = pd.DataFrame(
        {"actual_MW": actual, "eligible_evaluation": mask}, index=test.index
    )
    loss_df.index.name = "Datetime"
    for label, values in losses.items():
        loss_df[f"loss_{label}"] = np.where(mask, values, np.nan)

    rows = []
    for code, a, b, experiment in PAIRS:
        d = losses[a] - losses[b]
        loss_df[code] = np.where(mask, d, np.nan)
        mae_a = float(losses[a][mask].mean())
        mae_b = float(losses[b][mask].mean())
        for lag in LAGS:
            result = dm_test(d, mask, lag)
            mean_diff = result["mean_loss_difference"]
            lower_model = a if mean_diff < 0 else b if mean_diff > 0 else "Tie"
            rows.append({
                "test_id": code, "experiment": experiment,
                "model_a": a, "model_b": b, "mae_a": mae_a, "mae_b": mae_b,
                "reduction_a_to_b_percent": 100 * (mae_a - mae_b) / mae_a,
                "lower_loss_model": lower_model, **result,
            })

    raw = pd.DataFrame(rows)
    sensitivity = pd.concat(
        [holm_adjust(raw.loc[raw["hac_lag"] == lag]) for lag in LAGS],
        ignore_index=True,
    ).sort_values(["test_id", "hac_lag"])
    assert len(sensitivity) == 15
    main_result = sensitivity.loc[sensitivity["hac_lag"] == MAIN_LAG].copy()
    assert len(main_result) == 5
    main_result["robust_holm_decision"] = main_result["test_id"].map(
        sensitivity.groupby("test_id")["reject_h0_holm"].nunique().eq(1)
    )

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(validation).to_csv(OUT / "dm_input_validation.csv", index=False)
    main_result[[
        "test_id", "experiment", "model_a", "model_b", "n", "hac_lag",
        "mae_a", "mae_b", "mean_loss_difference", "reduction_a_to_b_percent",
        "long_run_variance", "standard_error", "dm_statistic", "p_value",
        "log_p_value", "minus_log10_p", "reject_h0_raw", "lower_loss_model",
        "ci95_lower", "ci95_upper"
    ]].to_csv(OUT / "dm_results.csv", index=False)
    main_result.to_csv(OUT / "holm_results.csv", index=False)
    sensitivity.to_csv(OUT / "sensitivity_results.csv", index=False)
    loss_df.to_csv(OUT / "loss_differential.csv")

    # Figure 1: signed differences with pointwise HAC intervals and
    # adjusted significance. Intervals are not simultaneous Holm intervals.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Kiểm định Diebold–Mariano và Holm–Bonferroni (HAC 168 giờ)", fontsize=15)
    y = np.arange(len(main_result))
    means = main_result["mean_loss_difference"].to_numpy()
    ci = 1.959963984540054 * main_result["standard_error"].to_numpy()
    axes[0].errorbar(means, y, xerr=ci, fmt="o", color="#4C78A8",
                     ecolor="#4C78A8", capsize=4)
    axes[0].axvline(0, color="gray", linestyle="--")
    axes[0].set_yticks(y, main_result["test_id"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Chênh lệch sai số tuyệt đối trung bình A − B (MW)")
    axes[0].set_title("Chênh lệch sai số và khoảng tin cậy 95% riêng lẻ")
    axes[0].grid(axis="x", alpha=.2)
    colors = np.where(main_result["reject_h0_holm"], "#4C78A8", "#A0A0A0")
    bars = axes[1].barh(y, main_result["minus_log10_adjusted_p"], color=colors)
    axes[1].axvline(-np.log10(ALPHA), color="#C44E52", linestyle="--", label="Mức ý nghĩa 0,05")
    axes[1].set_yticks(y, main_result["test_id"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("−log10(p đã hiệu chỉnh)")
    axes[1].set_title("Kết quả sau hiệu chỉnh Holm–Bonferroni")
    axes[1].legend()
    axes[1].grid(axis="x", alpha=.2)
    fig.tight_layout(rect=[0, 0, 1, .92])
    fig.savefig(OUT / "dm_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Phân tích độ nhạy theo độ trễ HAC", fontsize=15)
    x = np.arange(len(PAIRS))
    width = .24
    for j, lag in enumerate(LAGS):
        subset = sensitivity.loc[sensitivity["hac_lag"] == lag].set_index("test_id")
        subset = subset.loc[[p[0] for p in PAIRS]]
        offset = (j - 1) * width
        axes[0].bar(x + offset, subset["dm_statistic"], width, label=f"{lag} giờ")
        axes[1].bar(x + offset, subset["minus_log10_adjusted_p"], width, label=f"{lag} giờ")
    axes[0].axhline(0, color="gray", linewidth=.8)
    axes[0].set_ylabel("DM statistic")
    axes[0].set_title("Thống kê kiểm định")
    axes[1].axhline(-np.log10(ALPHA), color="#C44E52", linestyle="--", label="Mức ý nghĩa 0,05")
    axes[1].set_ylabel("−log10(p đã hiệu chỉnh)")
    axes[1].set_title("Ý nghĩa thống kê sau hiệu chỉnh")
    for ax in axes:
        ax.set_xticks(x, [p[0] for p in PAIRS])
        ax.legend()
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.tight_layout(rect=[0, 0, 1, .92])
    fig.savefig(OUT / "dm_sensitivity.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    cols = [
        "test_id", "model_a", "model_b", "mae_a", "mae_b",
        "mean_loss_difference", "dm_statistic", "p_value",
        "adjusted_p_value", "minus_log10_adjusted_p", "conclusion",
        "significant_direction", "reduction_a_to_b_percent",
    ]
    print("\n===== 1. KET QUA DM VA HOLM - HAC 168 =====")
    print(main_result[cols].to_string(index=False, float_format=lambda v: f"{v:.10g}"))
    print("\n===== 2. PHAN TICH DO NHAY =====")
    print(sensitivity[[
        "test_id", "hac_lag", "dm_statistic", "p_value",
        "adjusted_p_value", "minus_log10_adjusted_p", "reject_h0_holm"
    ]].to_string(index=False, float_format=lambda v: f"{v:.10g}"))

    summary = {
        "experiment": "TN08", "run_id": "TN08_R01", "status": "PASS",
        "validated_runs": len(validation), "test_rows": len(test),
        "eligible_test_rows": int(mask.sum()), "excluded_test_rows": int((~mask).sum()),
        "test_start": str(test.index[0]), "test_end": str(test.index[-1]),
        "loss": "absolute error averaged across seeds at each timestamp",
        "difference": "loss_A - loss_B", "alternative": "two-sided",
        "reference_distribution": "asymptotic standard normal",
        "alpha": ALPHA, "hac": "Newey-West Bartlett",
        "main_hac_lag_hours": MAIN_LAG, "sensitivity_lags_hours": LAGS,
        "hac_missing_handling": "Centered scores at excluded timestamps set to zero for hourly HAC cross-products; valid sample size used throughout.",
        "multiple_testing": "Holm-Bonferroni separately for five tests at each lag",
        "main_tests": len(main_result), "sensitivity_tests": len(sensitivity),
        "rejected_after_holm": int(main_result["reject_h0_holm"].sum()),
        "robust_decisions": int(main_result["robust_holm_decision"].sum()),
        "p_value_underflow_count": int((sensitivity["adjusted_p_value"] == 0).sum()),
        "p_value_note": "Zero floating-point p-values indicate underflow, not exact zero; log p-values retained.",
        "retrained_models": 0, "verified_results_source": "KT01_R03",
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    print("\n===== 3. TONG HOP TN08 =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nThu muc ket qua:", OUT)
    for file in sorted(OUT.iterdir()):
        if file.is_file():
            print("-", file.name)
    print("\nHOAN THANH TN08")


if __name__ == "__main__":
    main()
