"""TN09: supplementary Test evaluation of the locked Validation-selected feature set."""
import importlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from _tuning_shared import load_data, eligible_mask, evaluate, TEST_START

validation = importlib.import_module("34_literature_experiment")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/TN09/TN09_R01"
METRICS = validation.METRICS
SEEDS = validation.SEEDS


def main():
    # Lock the candidate using the recorded Validation decision, not Test.
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    definition = json.loads((OUT / "inherited_features.json").read_text(encoding="utf-8"))
    if not (summary["status"] == "PASS"
            and summary["validation_decision"] == "SELECT_FOR_SUPPLEMENTARY_TEST"
            and summary["seeds_completed"] == SEEDS
            and summary["config"] == validation.CONFIG
            and definition["features"] == validation.EXTRA
            and not summary["test_used_for_selection"]):
        raise ValueError("Missing or inconsistent locked Validation decision.")
    data = load_data()
    base_features = [c for c in data.columns if c != "MW"]
    assert base_features == definition["base_features"]
    extended = validation.make_features(data)
    train = extended.loc[extended.index < TEST_START].iloc[max(validation.WINDOWS):].copy()
    test = extended.loc[extended.index >= TEST_START].copy()
    assert len(train) == 116167 and len(test) == 29045
    assert train.index.max() < test.index.min() == TEST_START
    train_mask = eligible_mask(train.index)
    test_mask = eligible_mask(test.index, evaluation=True)
    assert int(test_mask.sum()) == 29039
    assert np.isfinite(train.to_numpy(dtype=float)).all()
    assert np.isfinite(test.to_numpy(dtype=float)).all()
    features = {"Base": base_features, "Inherited": base_features + validation.EXTRA}
    y_train = train["MW"].to_numpy(dtype=np.float32)[train_mask]
    actual = test["MW"].to_numpy(dtype=float)
    preds = pd.DataFrame({"Datetime": test.index, "actual_MW": actual,
                          "eligible_evaluation": test_mask})
    rows = []
    print("TN09 - DANH GIA BO SUNG TREN TEST")
    print("Train:", len(train), "| eligible:", int(train_mask.sum()), "|", train.index.min(), "->", train.index.max())
    print("Test:", len(test), "| eligible:", int(test_mask.sum()), "|", test.index.min(), "->", test.index.max())
    print("Validation selection locked; no Test-based feature selection or tuning.")
    for seed in SEEDS:
        for condition, cols in features.items():
            x_train = train[cols].to_numpy(dtype=np.float32)[train_mask]
            x_test = test[cols].to_numpy(dtype=np.float32)
            model = XGBRegressor(**validation.CONFIG, random_state=seed)
            started = time.monotonic()
            model.fit(x_train, y_train)
            fit_seconds = time.monotonic() - started
            started = time.monotonic()
            pred = model.predict(x_test)
            predict_seconds = time.monotonic() - started
            m = evaluate(actual, pred, eligible=test_mask)
            rows.append({"condition": condition, "seed": seed, "n_features": len(cols),
                         "train_rows": len(train), "eligible_train_rows": int(train_mask.sum()),
                         "test_rows": len(test), "eligible_test_rows": int(test_mask.sum()),
                         "fit_seconds": fit_seconds, "predict_seconds": predict_seconds, **m})
            preds[f"{condition.lower()}_seed_{seed}"] = pred
            print(f"Seed {seed:2d} | {condition:9s} | MAE={m['MAE']:.6f} | RMSE={m['RMSE']:.6f} | MAPE={m['MAPE (%)']:.6f}% | fit={fit_seconds:.3f}s", flush=True)
    result = pd.DataFrame(rows)
    base = result.loc[result.condition == "Base"].set_index("seed").sort_index()
    inherited = result.loc[result.condition == "Inherited"].set_index("seed").sort_index()
    assert base.index.tolist() == inherited.index.tolist() == SEEDS
    records = []
    for metric in METRICS + ["fit_seconds", "predict_seconds"]:
        a, b = base[metric], inherited[metric]
        delta = a - b
        records.append({"metric": metric, "n_pairs": len(a), "base_mean": float(a.mean()),
                        "inherited_mean": float(b.mean()), "base_std": float(a.std()),
                        "inherited_std": float(b.std()), "mean_reduction": float(delta.mean()),
                        "reduction_percent": float(100 * delta.mean() / a.mean()) if a.mean() else None,
                        "improved_pairs": int((delta > 0).sum())})
    improvements = pd.DataFrame(records)
    result.to_csv(OUT / "test_metrics.csv", index=False)
    preds.to_csv(OUT / "test_predictions.csv", index=False)
    improvements.to_csv(OUT / "test_improvement_summary.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    for ax, metric in zip(axes, METRICS):
        means = [base[metric].mean(), inherited[metric].mean()]
        bars = ax.bar(["Cơ sở", "Kế thừa"], means, color=["#4C78A8", "#F28E2B"])
        ax.bar_label(bars, fmt="%.4f", padding=3)
        ax.set_ylim(0, max(means) * 1.2)
        ax.set_title(metric)
        ax.set_ylabel("%" if metric == "MAPE (%)" else "MW")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Đánh giá bổ sung XGBoost trên tập Test (10 seed mỗi phương án)")
    fig.tight_layout()
    fig.savefig(OUT / "test_comparison_chart.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    mae = records[0]
    info = {"experiment": "TN09", "run_id": "TN09_R01", "status": "PASS",
            "evaluation": "supplementary Test; previously used in earlier experiments",
            "validation_decision": summary["validation_decision"], "test_used_for_selection": False,
            "official_model_changed": False, "seeds": SEEDS, "config": validation.CONFIG,
            "base_features": base_features, "inherited_features": features["Inherited"],
            "train_rows_before_warmup": 116179, "warmup_rows_removed_both_arms": 12,
            "train_rows": len(train), "eligible_train_rows": int(train_mask.sum()),
            "test_rows": len(test), "eligible_test_rows": int(test_mask.sum()),
            "train_start": str(train.index.min()), "train_end": str(train.index.max()),
            "test_start": str(test.index.min()), "test_end": str(test.index.max()),
            "total_training_runs": len(result), "base_mae": mae["base_mean"],
            "inherited_mae": mae["inherited_mean"], "mae_reduction_percent": mae["reduction_percent"],
            "mae_improved_pairs": mae["improved_pairs"],
            "note": "Both arms refitted with the same 12-row warmup exclusion; compare these paired results, not section 4.2 metrics. No retuning, no candidate search, no automatic replacement of the official model."}
    (OUT / "test_summary.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nKET QUA DANH GIA BO SUNG")
    print(improvements.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print("\nThu muc:", OUT)
    print("HOAN THANH TN09 TEST BO SUNG")


if __name__ == "__main__":
    main()
