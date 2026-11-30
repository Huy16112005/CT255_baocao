"""TN03: one-hour-ahead persistence and seasonal naive benchmarks."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _tuning_shared import TEST_START, eligible_mask, evaluate, load_data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/TN03/TN03_R01"
KT01 = ROOT / "reports/KT01/KT01_R03"
TUNED = ROOT / "reports/test_tuned"
METRICS = ["MAE", "RMSE", "MAPE (%)"]
UNITS = ["MW", "MW", "%"]
BASELINES = {"Naive 1h": 1, "Naive 24h": 24, "Naive 168h": 168}
MODELS = ["SARIMA", "XGBoost", "LSTM"]
ORDER = list(BASELINES) + MODELS
COLORS = ["#888888", "#A6A6A6", "#C5C5C5", "#59A14F", "#4C78A8", "#F28E2B"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.unicode_minus": False,
    "savefig.dpi": 300,
})


def main():
    print("=" * 70)
    print("TN03 - THUC NGHIEM NAIVE BASELINE")
    print("=" * 70)

    # Use the official causal data and exactly the same evaluation mask.
    df = load_data()
    test = df.loc[df.index >= TEST_START]
    mask = eligible_mask(test.index, evaluation=True)
    actual = test["MW"].to_numpy(dtype=float)
    assert len(test) == 29045 and int(mask.sum()) == 29039
    assert np.isfinite(actual).all()

    audit = json.loads((KT01 / "summary.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS"
    assert audit["total_runs"] == 61 and audit["failed"] == 0
    assert audit["test_rows_per_run"] == len(test)
    assert audit["eligible_test_rows"] == int(mask.sum())
    agg = json.loads((KT01 / "aggregate_summary.json").read_text(encoding="utf-8"))
    if agg["failed"]:
        resolution = json.loads((KT01 / "aggregate_resolution.json").read_text(encoding="utf-8"))
        assert agg["failed"] == 1
        assert resolution["status"] == "PASS"
        assert resolution["outlier_classification_unchanged"]

    sarima = pd.read_csv(TUNED / "sarima/pred_sarima.csv", parse_dates=["Datetime"])
    sarima = sarima.sort_values("Datetime")
    assert pd.DatetimeIndex(sarima["Datetime"]).equals(test.index)
    assert np.allclose(sarima["actual_MW"], actual, rtol=0, atol=1e-8)
    if "eligible_evaluation" in sarima:
        flags = sarima["eligible_evaluation"].astype(str).str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        )
        assert flags.notna().all()
        assert np.array_equal(flags.to_numpy(dtype=bool), mask)

    print("KT01 va tap Test: PASS")
    print("So quan sat Test:", len(test))
    print("So muc tieu hop le:", int(mask.sum()))
    print("Bat dau Test:", test.index.min())
    print("Ket thuc Test:", test.index.max())

    predictions = pd.DataFrame(
        {"actual_MW": actual, "eligible_evaluation": mask}, index=test.index
    )
    predictions.index.name = "Datetime"
    naive_rows = []
    source_audit = {}

    for name, lag in BASELINES.items():
        # Shift the full historical series, including the pre-Test history.
        # Do not shift only the Test set or use future observations.
        pred = df["MW"].shift(lag).reindex(test.index).to_numpy(dtype=float)
        assert np.isfinite(pred).all()
        assert np.allclose(pred, test[f"lag_{lag}"], rtol=0, atol=1e-8)
        predictions[name] = pred

        # Record how often the historical source timestamp is flagged.
        # Keep the common target mask unchanged for fair comparison.
        source_ok = eligible_mask(test.index - pd.Timedelta(hours=lag))
        source_audit[name] = {
            "flagged_source_rows": int((~source_ok).sum()),
            "flagged_source_rows_on_eligible_targets": int((mask & ~source_ok).sum()),
        }
        naive_rows.append({
            "model": name, "lag_hours": lag, "runs": 1,
            "test_rows": len(test), "eligible_test_rows": int(mask.sum()),
            **evaluate(actual, pred, eligible=mask),
        })

    naive = pd.DataFrame(naive_rows)

    # Compare with the official 21 existing runs, not default configurations
    # or the best Test seed. Check the stored metrics against KT01.
    verified = pd.read_csv(KT01 / "metrics_recalculated.csv")
    verified = verified.loc[verified["experiment"].astype(str) == "4.2"]
    stored = pd.read_csv(TUNED / "comparison/metrics_all_models.csv")
    assert len(verified) == len(stored) == 21
    model_rows = []

    for model in MODELS:
        a = stored.loc[stored["model"] == model].sort_values("seed")
        b = verified.loc[verified["model"] == model].sort_values("seed")
        n = 1 if model == "SARIMA" else 10
        assert len(a) == len(b) == n
        assert (a["eligible_test_rows"] == mask.sum()).all()
        if model != "SARIMA":
            assert a["seed"].tolist() == b["seed"].tolist() == list(range(1, 11))
        for metric in METRICS:
            assert np.allclose(a[metric], b[metric], rtol=1e-8, atol=1e-5), (
                f"KT01 mismatch: {model} {metric}"
            )
        model_rows.append({
            "model": model, "runs": n,
            "test_rows": len(test), "eligible_test_rows": int(mask.sum()),
            **{metric: float(a[metric].mean()) for metric in METRICS},
        })

    comparison = pd.concat([
        naive.drop(columns="lag_hours"), pd.DataFrame(model_rows)
    ], ignore_index=True).set_index("model").loc[ORDER].reset_index()

    assert np.isfinite(comparison[METRICS].to_numpy()).all()
    assert (comparison[METRICS] >= 0).all().all()

    print("\n===== 1. SO SANH DO CHINH XAC =====")
    print(comparison[["model", "runs"] + METRICS].to_string(
        index=False, float_format=lambda x: f"{x:.6f}"
    ))

    # Use Naive 1h as the main one-step benchmark, and report all three.
    reductions = []
    for baseline in BASELINES:
        ref = comparison.loc[comparison["model"] == baseline].iloc[0]
        for metric in METRICS:
            assert ref[metric] > 0
            comparison[f"{metric}_reduction_vs_{baseline}_percent"] = (
                100 * (ref[metric] - comparison[metric]) / ref[metric]
            )
        for model in MODELS:
            row = comparison.loc[comparison["model"] == model].iloc[0]
            reductions.append({
                "baseline": baseline, "model": model,
                **{f"{m}_reduction_percent": float(
                    100 * (ref[m] - row[m]) / ref[m]
                ) for m in METRICS}
            })

    print("\n===== 2. TY LE GIAM SAI SO (%) =====")
    print(pd.DataFrame(reductions).to_string(
        index=False, float_format=lambda x: f"{x:.6f}"
    ))
    print("\n===== 3. NGUON PHU TAI QUA KHU CO CO BAT THUONG =====")
    print(json.dumps(source_audit, indent=2))

    OUT.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUT / "naive_predictions.csv")
    naive.to_csv(OUT / "naive_metrics.csv", index=False)
    comparison.to_csv(OUT / "baseline_comparison.csv", index=False)

    # One figure, three metric panels, six methods.
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("So sánh độ chính xác của các phương pháp dự báo", fontsize=16)
    for ax, metric, unit in zip(axes, METRICS, UNITS):
        values = comparison[metric]
        bars = ax.bar(comparison["model"], values, color=COLORS, width=0.65)
        ax.bar_label(bars, fmt="%.4f" if unit == "%" else "%.2f",
                     padding=3, fontsize=9)
        ax.set_title(metric)
        ax.set_ylabel(unit)
        ax.set_ylim(0, float(values.max()) * 1.18)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "baseline_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Same final seven days as the official comparison.
    last7 = predictions.tail(168)
    assert last7.index[0] == pd.Timestamp("2018-07-27 01:00:00")
    assert last7.index[-1] == pd.Timestamp("2018-08-03 00:00:00")
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True, sharey=True)
    fig.suptitle("Phụ tải thực tế và dự báo Naive trong 7 ngày cuối tập Test",
                 fontsize=16)
    for ax, name, color in zip(axes, BASELINES, ["#4C78A8", "#F28E2B", "#59A14F"]):
        ax.plot(last7.index, last7["actual_MW"], color="black",
                linewidth=1.6, label="Thực tế")
        ax.plot(last7.index, last7[name], color=color, linestyle="--",
                linewidth=1.4, label=name)
        ax.set_title(name)
        ax.set_ylabel("Phụ tải (MW)")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Thời gian")
    fig.autofmt_xdate()
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "naive_forecast.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary = {
        "experiment": "TN03", "run_id": "TN03_R01", "status": "PASS",
        "baseline_methods": BASELINES, "comparison_models": MODELS,
        "baseline_runs": 3, "existing_model_runs": 21,
        "test_rows": len(test), "eligible_test_rows": int(mask.sum()),
        "excluded_test_rows": int((~mask).sum()),
        "total_baseline_predictions": 3 * len(test),
        "eligible_baseline_predictions": 3 * int(mask.sum()),
        "test_start": str(test.index.min()), "test_end": str(test.index.max()),
        "forecast_plot_start": str(last7.index.min()),
        "forecast_plot_end": str(last7.index.max()),
        "forecast_horizon_hours": 1,
        "retrained_models": 0, "verified_results_source": "KT01_R03",
        "comparison_rule": "Mean of run-level metrics; no best-seed selection",
        "main_baseline": "Naive 1h",
        "historical_load_source": "Causally processed PJME load series",
        "historical_source_quality": source_audit,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    print("\n===== 4. TONG HOP TN03 =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nThu muc ket qua:", OUT)
    for file in sorted(OUT.iterdir()):
        if file.is_file():
            print("-", file.name)
    print("\nHOAN THANH TN03 - NAIVE BASELINE")


if __name__ == "__main__":
    main()
