
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# TN01 - DATA QUALITY AUDIT
# Chi kiem tra, khong thay doi du lieu goc
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "Raw Load": ROOT / "data/raw/PJME_hourly.csv",
    "Raw Weather": ROOT / "data/raw/pjme_weather_hourly.csv",
    "Base": ROOT / "data/processed/pjme_features.csv",
    "Weather": ROOT / "data/processed/pjme_features_weather.csv",
}

TEST_START = pd.Timestamp("2015-04-10 20:00:00")

issues = []
missing_details = []
statistics = []
quality = []
frames = {}


def add_issue(dataset, timestamp, issue, detail=""):
    issues.append({
        "dataset": dataset,
        "timestamp": str(timestamp),
        "issue": issue,
        "detail": detail,
    })


def find_datetime_column(df):
    candidates = [
        "datetime", "timestamp", "time", "date",
        "date_time", "unnamed: 0"
    ]

    for candidate in candidates:
        for col in df.columns:
            if col.strip().lower() == candidate:
                return col

    raise ValueError(
        f"Khong tim thay cot thoi gian: {list(df.columns)}"
    )


def audit_dataset(name, path):

    print(f"\n{'=' * 65}")
    print(f"DATASET: {name}")
    print(f"FILE: {path.relative_to(ROOT)}")
    print("=" * 65)

    df = pd.read_csv(path)
    n_rows = len(df)
    n_cols = len(df.columns)

    time_col = find_datetime_column(df)

    dt = pd.to_datetime(
        df[time_col],
        errors="coerce"
    )

    invalid_count = int(dt.isna().sum())

    for idx in df.index[dt.isna()]:
        add_issue(
            name,
            df.loc[idx, time_col],
            "invalid_timestamp",
            f"row={idx}"
        )

    valid_dt = dt.dropna()

    if valid_dt.empty:
        raise ValueError(f"{name}: Khong co timestamp hop le")

    duplicate_mask = (
        dt.notna() & dt.duplicated(keep="first")
    )

    duplicate_count = int(duplicate_mask.sum())

    for idx in df.index[duplicate_mask]:
        add_issue(
            name,
            dt.loc[idx],
            "duplicate_timestamp",
            f"row={idx}"
        )

    unique_dt = pd.DatetimeIndex(
        valid_dt.unique()
    ).sort_values()

    start = unique_dt.min()
    end = unique_dt.max()

    expected = pd.date_range(
        start=start,
        end=end,
        freq="h"
    )

    missing_ts = expected.difference(unique_dt)
    off_grid = unique_dt.difference(expected)

    for ts in missing_ts:
        add_issue(
            name,
            ts,
            "missing_hour"
        )

    for ts in off_grid:
        add_issue(
            name,
            ts,
            "off_hour_grid"
        )

    missing_cells = int(df.isna().sum().sum())
    missing_rows = int(df.isna().any(axis=1).sum())

    for col in df.columns:
        count = int(df[col].isna().sum())

        missing_details.append({
            "dataset": name,
            "column": col,
            "missing_count": count,
            "missing_percent": (
                count / n_rows * 100 if n_rows else 0
            ),
        })

        if count > 0:
            for idx in df.index[df[col].isna()]:
                add_issue(
                    name,
                    dt.loc[idx],
                    "missing_value",
                    f"column={col}; row={idx}"
                )

    numeric = df.drop(
        columns=[time_col]
    ).select_dtypes(include=[np.number])

    infinite_count = 0

    for col in numeric.columns:

        values = numeric[col]
        inf_mask = np.isinf(values.to_numpy())

        infinite_count += int(inf_mask.sum())

        for idx in values.index[inf_mask]:
            add_issue(
                name,
                dt.loc[idx],
                "infinite_value",
                f"column={col}"
            )

        finite = values.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if finite.empty:
            continue

        statistics.append({
            "dataset": name,
            "column": col,
            "count": int(finite.count()),
            "mean": float(finite.mean()),
            "std": float(finite.std()),
            "min": float(finite.min()),
            "q1": float(finite.quantile(0.25)),
            "median": float(finite.median()),
            "q3": float(finite.quantile(0.75)),
            "max": float(finite.max()),
        })

    # --------------------------------------------------------
    # Kiem tra gia tri phu tai
    # --------------------------------------------------------

    target_col = next(
        (
            col for col in df.columns
            if col.strip().lower() in ["mw", "pjme_mw"]
        ),
        None
    )

    nonpositive_count = None
    iqr_outlier_count = None

    if target_col is not None:

        y = pd.to_numeric(
            df[target_col],
            errors="coerce"
        )

        nonpositive_mask = y.notna() & (y <= 0)
        nonpositive_count = int(nonpositive_mask.sum())

        for idx in df.index[nonpositive_mask]:
            add_issue(
                name,
                dt.loc[idx],
                "nonpositive_load",
                f"MW={y.loc[idx]}"
            )

        finite_y = y.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if not finite_y.empty:

            q1 = finite_y.quantile(0.25)
            q3 = finite_y.quantile(0.75)
            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            outlier_mask = (
                (y < lower) | (y > upper)
            ) & np.isfinite(y)

            iqr_outlier_count = int(
                outlier_mask.sum()
            )

            for idx in df.index[outlier_mask]:
                add_issue(
                    name,
                    dt.loc[idx],
                    "potential_iqr_outlier",
                    f"MW={y.loc[idx]}"
                )

    # --------------------------------------------------------
    # Kiem tra Train/Test theo moc thoi gian co dinh
    # --------------------------------------------------------

    train_rows = None
    test_rows = None
    train_end = None
    test_begin = None

    if name in ["Base", "Weather"]:

        train_mask = dt < TEST_START
        test_mask = dt >= TEST_START

        train_rows = int(train_mask.sum())
        test_rows = int(test_mask.sum())

        if train_rows:
            train_end = str(dt[train_mask].max())

        if test_rows:
            test_begin = str(dt[test_mask].min())

    result = {
        "dataset": name,
        "file": str(path.relative_to(ROOT)),
        "rows": n_rows,
        "columns_excluding_datetime": n_cols - 1,
        "start": str(start),
        "end": str(end),
        "invalid_timestamps": invalid_count,
        "duplicate_timestamps": duplicate_count,
        "expected_hourly_timestamps": len(expected),
        "missing_hourly_timestamps": len(missing_ts),
        "off_grid_timestamps": len(off_grid),
        "chronological_order": bool(
            valid_dt.is_monotonic_increasing
        ),
        "missing_cells": missing_cells,
        "rows_with_missing_values": missing_rows,
        "infinite_values": infinite_count,
        "nonpositive_load": nonpositive_count,
        "potential_iqr_outliers": iqr_outlier_count,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "train_end": train_end,
        "test_start": test_begin,
    }

    quality.append(result)

    # Giu ban sao trong bo nho de doi chieu.
    df[time_col] = dt

    frames[name] = df.dropna(
        subset=[time_col]
    ).set_index(time_col).sort_index()

    for key, value in result.items():
        print(f"{key}: {value}")


def compare_base_weather():

    base = frames["Base"]
    weather = frames["Weather"]

    base_idx = base.index.unique()
    weather_idx = weather.index.unique()

    only_base = base_idx.difference(weather_idx)
    only_weather = weather_idx.difference(base_idx)

    common = base_idx.intersection(
        weather_idx
    ).sort_values()

    for ts in only_base:
        add_issue(
            "Base vs Weather",
            ts,
            "only_in_base"
        )

    for ts in only_weather:
        add_issue(
            "Base vs Weather",
            ts,
            "only_in_weather"
        )

    base_unique = base[
        ~base.index.duplicated(keep="first")
    ]

    weather_unique = weather[
        ~weather.index.duplicated(keep="first")
    ]

    common_columns = sorted(
        set(base.columns).intersection(weather.columns)
    )

    column_checks = []

    for col in common_columns:

        a = base_unique.loc[common, col]
        b = weather_unique.loc[common, col]

        if (
            pd.api.types.is_numeric_dtype(a)
            and pd.api.types.is_numeric_dtype(b)
        ):
            equal = np.isclose(
                a.to_numpy(dtype=float),
                b.to_numpy(dtype=float),
                rtol=1e-9,
                atol=1e-8,
                equal_nan=True
            )
        else:
            equal = (
                a.eq(b) | (a.isna() & b.isna())
            ).fillna(False).to_numpy()

        mismatch = int((~equal).sum())

        column_checks.append({
            "column": col,
            "compared_rows": len(common),
            "mismatch_rows": mismatch,
        })

        for ts in common[~equal]:
            add_issue(
                "Base vs Weather",
                ts,
                "common_column_mismatch",
                f"column={col}"
            )

    result = {
        "base_rows": len(base),
        "weather_rows": len(weather),
        "common_timestamps": len(common),
        "only_in_base": len(only_base),
        "only_in_weather": len(only_weather),
        "only_in_base_train": int(
            (only_base < TEST_START).sum()
        ),
        "only_in_base_test": int(
            (only_base >= TEST_START).sum()
        ),
        "aligned_train_rows": int(
            (common < TEST_START).sum()
        ),
        "aligned_test_rows": int(
            (common >= TEST_START).sum()
        ),
        "common_columns": common_columns,
        "weather_added_columns": sorted(
            set(weather.columns) - set(base.columns)
        ),
        "column_checks": column_checks,
    }

    print("\n===== BASE VS WEATHER =====")

    for key, value in result.items():
        print(f"{key}: {value}")

    return result


def create_observation_chart(output_dir):

    df = pd.DataFrame(quality)

    names = df["dataset"]
    counts = df["rows"]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars = ax.bar(
        names,
        counts,
        color=[
            "#64748B",
            "#94A3B8",
            "#2563EB",
            "#16A34A",
        ],
        width=0.6
    )

    ax.bar_label(
        bars,
        labels=[f"{n:,}" for n in counts],
        padding=5,
        fontsize=10
    )

    ax.set_title(
        "Number of Observations by Dataset",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_ylabel("Number of observations")
    ax.set_ylim(0, max(counts) * 1.15)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        output_dir / "observation_counts.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def create_split_chart(output_dir):

    df = pd.DataFrame(quality)
    df = df[df["dataset"].isin(["Base", "Weather"])]

    fig, ax = plt.subplots(figsize=(8, 5))

    train = df["train_rows"].astype(int)
    test = df["test_rows"].astype(int)

    b1 = ax.bar(
        df["dataset"],
        train,
        label="Train",
        color="#2563EB",
        width=0.5
    )

    b2 = ax.bar(
        df["dataset"],
        test,
        bottom=train,
        label="Test",
        color="#F59E0B",
        width=0.5
    )

    ax.bar_label(
        b1,
        labels=[f"{n:,}" for n in train],
        label_type="center",
        color="white"
    )

    ax.bar_label(
        b2,
        labels=[f"{n:,}" for n in test],
        label_type="center"
    )

    ax.set_title("Chronological Train/Test Split")
    ax.set_ylabel("Number of observations")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        output_dir / "train_test_counts.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        default="TN01_R01"
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    output_dir = (
        ROOT / "reports" / "TN01" / args.run_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("TN01 - KIEM TRA CHAT LUONG DU LIEU")
    print(f"RUN ID: {args.run_id}")
    print("=" * 65)

    for name, path in FILES.items():

        if not path.exists():
            raise FileNotFoundError(path)

        audit_dataset(name, path)

    alignment = compare_base_weather()

    # --------------------------------------------------------
    # Xuat ket qua
    # --------------------------------------------------------

    pd.DataFrame(quality).to_csv(
        output_dir / "data_quality.csv",
        index=False
    )

    pd.DataFrame(
        issues,
        columns=[
            "dataset",
            "timestamp",
            "issue",
            "detail"
        ]
    ).to_csv(
        output_dir / "timestamp_issues.csv",
        index=False
    )

    pd.DataFrame(missing_details).to_csv(
        output_dir / "missing_values.csv",
        index=False
    )

    pd.DataFrame(statistics).to_csv(
        output_dir / "descriptive_statistics.csv",
        index=False
    )

    pd.DataFrame(
        alignment["column_checks"]
    ).to_csv(
        output_dir / "alignment_checks.csv",
        index=False
    )

    create_observation_chart(output_dir)
    create_split_chart(output_dir)

    elapsed = time.perf_counter() - start_time

    summary = {
        "experiment": "TN01",
        "run_id": args.run_id,
        "test_start": str(TEST_START),
        "datasets": quality,
        "base_weather_alignment": alignment,
        "total_issue_records": len(issues),
        "runtime_seconds": round(elapsed, 4),
        "notes": [
            "Audit only; source files are unchanged.",
            "IQR outliers are candidates, not confirmed errors.",
            "Missing and duplicate hours may relate to DST.",
            "DST and timezone require separate verification.",
            "Train/test boundary follows existing experiments.",
            "Issue records may overlap.",
            "Leakage assessment is performed in TN02."
        ]
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 65)
    print("TONG HOP KET QUA TN01")
    print("=" * 65)

    display_columns = [
        "dataset",
        "rows",
        "duplicate_timestamps",
        "missing_hourly_timestamps",
        "missing_cells",
        "infinite_values",
        "train_rows",
        "test_rows",
    ]

    print(
        pd.DataFrame(quality)[display_columns]
        .to_string(index=False)
    )

    print(f"\nTong so ban ghi van de: {len(issues)}")
    print(f"Runtime: {elapsed:.4f} seconds")
    print(f"Output: {output_dir}")

    print("\n===== FILES CREATED =====")

    for file in sorted(output_dir.iterdir()):
        print(file.name)

    print("\nTN01 AUDIT COMPLETED")
    print("Khong thay doi du lieu goc.")


if __name__ == "__main__":
    main()
